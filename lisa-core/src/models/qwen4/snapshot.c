// lisa-core: a session's state copied, cleared, rolled back, saved and restored.
#include "model.h"
#include <dispatch/dispatch.h>

// Session snapshots. A part of a session's memory: whole for the fixed states, the tokens up to n (and those n touches
// past it: the MTP block's row); the KV pages and pending keys apart (kv_io).
static int snap_part(int i, int n, int layer, size_t *at, size_t *len) {
    const size_t F = 4, ctx = (size_t)q4_ctx, m = (size_t)n + 8 < ctx ? (size_t)n + 8 : ctx;
    if (layer >= 1 || (i >= 4 && i <= 7)) return 0;
    if (i == 0) { *at = lay[0]; *len = (m + 16) * 4; } // tokens, the pending pick and drafts included
    else if (i < 4) { *at = lay[i]; *len = lay[i + 1] - lay[i]; } // recurrent, conv and PLE states
    else { *at = lay[8]; *len = 4 * D * F; } // the MTP residual row
    return 1;
}
// A snapshot's KV: each layer's current pending indexer keys (cap: those the last prompt forward captured), then the
// pages of its first n tokens and the MTP block's row past them, each layer's four slices of a page then its index
// slice. A restored session holds pages of its own.
static int kv_io(int s, int n, FILE *f, int write, int cap) { // cap: a capture slot + 1
    for (uint32_t r = 0; r < kvR; r++) {
        uint8_t *p = host(cap ? G.capp + ((uint64_t)(cap - 1) * kvR + r) * KPEND : kv_pend(s, (int)r, write ? kpar[s][kv_grp((int)r)] : 0));
        if ((write ? fwrite(p, 1, KPEND, f) : fread(p, 1, KPEND, f)) != KPEND) return -1;
    }
    if (!write) kpar[s][0] = kpar[s][1] = 0;
    return 0;
}
int q4_kv_pages(int n) { const int m = n + 8 < q4_ctx ? n + 8 : q4_ctx; return (m + KPT - 1) / KPT; }
static int kv_page_io(uint32_t g, FILE *f, int write) {
    uint8_t *e = kv_ext(g); size_t o[5], l[5];
    for (uint32_t r = 0; r < kvR; r++) {
        kv_slices(g, (int)r, o, l);
        for (int k = 0; k < 5; k++) if ((write ? fwrite(e + o[k], 1, l[k], f) : fread(e + o[k], 1, l[k], f)) != l[k]) return -1;
    }
    return 0;
}
// A snapshot's last part, the session's pages for n tokens: their bytes (a file), or references (a cached state in
// memory, Splash's KvCache: the blocks shared, a full page of tokens a cached block already holds after the same
// parent taken from the cache, the session moving onto that page and releasing its own)
static int kv_pages_io(int s, int n, FILE *f, int write, int ref) {
    const int np = q4_kv_pages(n);
    if (write) kv_need(s, np * KPT, np * KPT);
    else kv_drop(s);
    if (!ref) {
        if (!write) kv_need(s, 0, np * KPT);
        for (int i = 0; i < np; i++) if (kv_page_io(kvPg[s][i], f, write)) return -1;
        return 0;
    }
    const int *tk = q4_tokens(s);
    uint64_t k = 0;
    for (int i = 0; i < np; i++) {
        uint32_t g;
        if (write) {
            g = kvPg[s][i];
            if ((i + 1) * KPT <= n) {
                k = kv_key(k, tk + i * KPT);
                const uint32_t h = kh_find(k);
                if (h != UINT32_MAX && h != g) { // a block the cache holds already: the session moves onto its page,
                    kvRef[h]++; kv_put(s, i, h); kv_unref(g); g = h; // its own released (KvCache::insert's writer)
                } else if (h == UINT32_MAX && !kvKey[g]) { kvKey[g] = k; kh_ins(k, g); }
            }
            if (fwrite(&g, 4, 1, f) != 1) return -1;
        } else {
            if (fread(&g, 4, 1, f) != 1 || g >= kvN || !kvRef[g]) { kvNp[s] = i; return -1; }
            kv_put(s, i, g); kvNp[s] = i + 1;
        }
        kvRef[g]++;
    }
    return 0;
}
void q4_pages_free(const uint32_t *ids, int np) { for (int i = 0; i < np; i++) if (ids[i] < kvN && kvRef[ids[i]]) kv_unref(ids[i]); }
int q4_pages_save(const uint32_t *ids, int np, FILE *f) { for (int i = 0; i < np; i++) if (kv_page_io(ids[i], f, 1)) return -1; return 0; }
void q4_cache_pages(size_t bytes, int (*reclaim)(void)) { kvCapP = kvN + (uint32_t)(bytes / kvX) * kvE; kv_reclaim = reclaim; }
const char *q4_identity(void) {
    static char id[128];
    snprintf(id, sizeof id, "qwen4exp %zu %zu paged int8 kv pages last%s int8 states last, gdn cells", fsz[0], dslot == 1 ? 0 : fsz[1], q4_dflash ? " dflash ring" : ""); // with Splash's GDN cells
    return id;
}
// A cached state's recurrent layers as Splash's cached states keep them (--cached-states int8, its default; its
// ops::StateCodec): each block of 32 consecutive values of a value row as int8 codes with one bf16 scale, the block's
// largest magnitude over 127 rounded to bf16; a code is the value over the scale rounded to nearest even, clamped to
// +-127. A block of zeros has a zero scale and zero codes; one that holds NaN or an infinity a NaN scale, so it
// restores as NaN. The bits order magnitudes, so no float comparison meets a NaN.
enum { SC_BLOCK = 32, SC_TASK = 16384 }; // values a block, values a task (one head's state)
typedef struct { float *v; int8_t *c; uint16_t *sc; } Codec;
static void sc_encode(void *ctx, size_t t) {
    const Codec *k = ctx;
    for (size_t b = t * (SC_TASK / SC_BLOCK); b < (t + 1) * (SC_TASK / SC_BLOCK); b++) {
        const float *v = k->v + b * SC_BLOCK;
        uint32_t amax = 0;
        for (int i = 0; i < SC_BLOCK; i++) { uint32_t u; memcpy(&u, &v[i], 4); u &= 0x7fffffffu; if (u > amax) amax = u; }
        uint32_t sb;
        if (amax < 0x7f800000u) { float m; memcpy(&m, &amax, 4); m *= 1.0f / 127.0f; memcpy(&sb, &m, 4); sb = (sb + 0x7fffu + (sb >> 16 & 1u)) >> 16; }
        else sb = 0x7fc0;
        k->sc[b] = (uint16_t)sb;
        uint32_t w = sb << 16; float scale; memcpy(&scale, &w, 4);
        for (int i = 0; i < SC_BLOCK; i++) {
            float q = scale > 0.0f ? rintf(v[i] / scale) : 0.0f;
            k->c[b * SC_BLOCK + i] = (int8_t)(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
        }
    }
}
static void sc_decode(void *ctx, size_t t) {
    const Codec *k = ctx;
    for (size_t b = t * (SC_TASK / SC_BLOCK); b < (t + 1) * (SC_TASK / SC_BLOCK); b++) {
        uint32_t w = (uint32_t)k->sc[b] << 16; float scale; memcpy(&scale, &w, 4);
        for (int i = 0; i < SC_BLOCK; i++) k->v[b * SC_BLOCK + i] = (float)k->c[b * SC_BLOCK + i] * scale;
    }
}
static int sc_io(float *v, size_t len, FILE *f, int write) {
    const size_t nv = len / 4, nb = nv / SC_BLOCK;
    static int8_t *c; static uint16_t *sc; static size_t cap; // one buffer, reused: snapshots run on one thread
    if (cap < nv) { free(c); free(sc); c = malloc(nv); sc = malloc(nb * 2); cap = nv; }
    Codec k = {v, c, sc};
    // as Splash's StateCodec lays a layer out: its codes, then its scales (state_codec_layer_bytes)
    const size_t lv = GR_LAYER / 4, lb = lv / SC_BLOCK, nl = nv / lv;
    if (write) {
        dispatch_apply_f(nv / SC_TASK, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &k, sc_encode);
        for (size_t l = 0; l < nl; l++) if (fwrite(c + l * lv, 1, lv, f) != lv || fwrite(sc + l * lb, 2, lb, f) != lb) return -1;
        return 0;
    }
    for (size_t l = 0; l < nl; l++) if (fread(c + l * lv, 1, lv, f) != lv || fread(sc + l * lb, 2, lb, f) != lb) return -1;
    dispatch_apply_f(nv / SC_TASK, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &k, sc_decode);
    return 0;
}
// Splash's StateCache: a cached state's recurrent layers kept in GPU memory as its StateCodec writes them (int8 codes,
// a bf16 scale a block), quantized from the running state and dequantized into it on the GPU (state_quantize,
// state_dequantize); a slot an extent of its own, reused once free
enum { ST_VALUES = GR_LAYER / 4, ST_LAYER = ST_VALUES + ST_VALUES / 32 * 2 };
static uint64_t stA[4096]; static uint8_t *stH[4096]; static int stN, stFree[4096], stNF;
static int st_take(void) {
    if (!stNF) {
        void *h = 0; const uint64_t a = stN < 4096 ? gpu_extent_reached((size_t)nrec * ST_LAYER, &h) : 0; // declared by its codec's encoders alone
        if (!a) die("no GPU memory for a cached state");
        stA[stN] = a; stH[stN] = h; stFree[stNF++] = stN++;
    }
    return stFree[--stNF];
}
void q4_state_free(int i) { if (i >= 0 && i < stN) stFree[stNF++] = i; }
size_t q4_state_bytes(void) { return (size_t)nrec * ST_LAYER; }
int q4_state_save(int i, FILE *f) { const size_t n = q4_state_bytes(); return i < 0 || i >= stN || fwrite(stH[i], 1, n, f) != n ? -1 : 0; }
typedef struct { uint64_t state_layer_bytes, codes_layer_bytes, scales_offset; uint32_t threads_per_layer, padding; } StateCodecParams;
static void st_codec(int quantize, uint64_t state, int slot) {
    const StateCodecParams p = {GR_LAYER, ST_LAYER, ST_VALUES, ST_VALUES / 16, 0};
    const uint64_t b[2] = {quantize ? state : stA[slot], quantize ? stA[slot] : state};
    gpu_begin(); gpu_reach(stA[slot]);
    gpu_sp(quantize ? "state_quantize" : "state_dequantize", 0, 0, b, 2, &p, sizeof p, 2, ST_VALUES / 16 / 256, nrec, 1, 256, 0);
    gpu_wait(gpu_submit());
}
// Session s's snapshot for its first n tokens; cap: its state the last prompt forward captured (q4_cap) in place of
// its recurrent, conv and PLE parts and its draft ring (written only).
static int snap_io(int s, int n, FILE *f, int write, int cap, int ref) {
    if (write && !cap) gdn_fold_now(s);
    if (!write) { gtree[s] = 0; gpend[s] = 0; }
    uint8_t *b = (uint8_t *)host(G.tok - lay[0]) + (size_t)s * sess_stride, *c = cap ? (uint8_t *)host(G.cap + (cap - 1) * capb) : NULL;
    const size_t pl = lay[4] - lay[3]; // the PLE history, after the cell in G.cap
    size_t at, len;
    for (int i = 0; i < 9; i++) {
        if (i == 1) { // the GDN state's convolution rows (its recurrent states last)
            uint8_t *p = cap ? c : b + lay[1] + (size_t)gph[s] * gcell;
            const size_t cb = (size_t)nrec * GC_LAYER;
            if ((write ? fwrite(p, 1, cb, f) : fread(p, 1, cb, f)) != cb) return -1;
            continue;
        }
        if (i == 2) continue; // the tape: nothing pends
        if (i == 4 && kv_io(s, n, f, write, cap)) return -1;
        for (int l = 0; snap_part(i, n, l, &at, &len); l++) {
            uint8_t *p = cap && i == 3 ? c + gcell : b + at;
            if ((write ? fwrite(p, 1, len, f) : fread(p, 1, len, f)) != len) return -1;
        }
    }
    if (q4_dflash) { // the draft's context ring, which a restored session drafts from
        const size_t dl = 2 * (lay[10] - lay[9]);
        uint8_t *p = cap ? c + gcell + pl : b + lay[9];
        if ((write ? fwrite(p, 1, dl, f) : fread(p, 1, dl, f)) != dl) return -1;
    }
    if (kv_pages_io(s, n, f, write, ref)) return -1;
    // the recurrent states as int8 codes: their bytes (a file), or a GPU slot (a cached state in memory)
    const size_t cb = (size_t)nrec * GC_LAYER;
    const uint64_t st = (cap ? G.cap + (cap - 1) * capb : G.tok - lay[0] + (uint64_t)s * sess_stride + lay[1] + (uint64_t)gph[s] * gcell) + cb;
    if (!ref) return sc_io((float *)host(st), (size_t)nrec * GR_LAYER, f, write);
    int slot;
    if (write) { slot = st_take(); st_codec(1, st, slot); return fwrite(&slot, 4, 1, f) != 1 ? -1 : 0; }
    if (fread(&slot, 4, 1, f) != 1 || slot < 0 || slot >= stN) return -1;
    st_codec(0, st, slot);
    return 0;
}
int q4_snapshot(int s, int n, FILE *f, int mode) { return snap_io(s, n, f, mode & 1, 0, mode >> 1); }
int q4_cap_snapshot(int s, int k, int n, FILE *f) { return snap_io(s, n, f, 1, k + 1, 1); }
// Session s's draft ring as it is now, the captured state's (between the commits of the rows before and after it).
void q4_cap_ring(int s, int k) {
    const uint64_t r = G.tok - lay[0] + (uint64_t)s * sess_stride + lay[9];
    RUN("wcopy", 0, (int)((2 * (lay[10] - lay[9]) / 16 + 255) / 256), 1, 256, .p = {r, G.cap + k * capb + gcell + lay[4] - lay[3]}, .i = {(int)(2 * (lay[10] - lay[9]) / 16)});
}
void q4_copy(int d, int s, int n) {
    gdn_fold_now(s);
    gtree[d] = 0; gpend[d] = 0;
    uint8_t *b = (uint8_t *)host(G.tok - lay[0]);
    memcpy(host(gcell_at(d, gph[d])), host(gcell_at(s, gph[s])), gcell); // the GDN state: the current cell
    size_t at, len;
    for (int i = 0; i < 9; i++)
        for (int l = 0; i != 1 && i != 2 && snap_part(i, n, l, &at, &len); l++) memcpy(b + (size_t)d * sess_stride + at, b + (size_t)s * sess_stride + at, len);
    // the KV: both copies of the pending keys; the pages wholly before n shared, the one of position n copied
    memcpy(b + (size_t)d * sess_stride + lay[4], b + (size_t)s * sess_stride + lay[4], lay[5] - lay[4]);
    kpar[d][0] = kpar[s][0]; kpar[d][1] = kpar[s][1];
    kv_drop(d);
    for (int i = 0; i < n / KPT && i < kvNp[s]; i++) { kvRef[kvPg[s][i]]++; kv_put(d, i, kvPg[s][i]); kvNp[d] = i + 1; }
    if (kvNp[d] == n / KPT && n / KPT < kvNp[s]) { const uint32_t g = kv_take(); kv_dup(g, kvPg[s][n / KPT]); kv_put(d, kvNp[d]++, g); }
    if (q4_dflash) memcpy(b + (size_t)d * sess_stride + lay[9], b + (size_t)s * sess_stride + lay[9], 2 * (lay[10] - lay[9]));
}
void q4_clear(int s) { gph[s] = gtp[s] = gtree[s] = 0; gpend[s] = 0; kpar[s][0] = kpar[s][1] = 0; kv_drop(s); memset(host(G.gst + (uint64_t)s * sess_stride), 0, G.kpt - G.gst); }
// The last forward's row `row` the last one session s keeps: its GDN rows to it pend (a chain), its PLE history rolls back.
void q4_restore(int s, int row) {
    uint64_t o = (uint64_t)s * sess_stride;
    for (int l = 0; l < kcv[0].n; l++) if (kcv[0].s[l] == s) kcv[0].keep[l] = (uint32_t)(row - kcv[0].f[l]); // its path, to commit
    gpend[s] = (2u << (row - glf[s])) - 1;
    RUN("wcopy", 0, 72, 1, 256, .p = {G.psnap + (uint64_t)row * 9 * 8192 * 4, G.ph + o}, .i = {9 * 2048});
}
