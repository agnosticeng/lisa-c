// lisa-text: a session's state copied, cleared, rolled back, saved and restored.
#include "model.h"

void copy(uint64_t from, uint64_t to, size_t bytes) { RUN("wcopy", (int)((bytes / 16 + 255) / 256), 1, 256, .p = {from, to}, .i = {(int)(bytes / 16)}); }

// Splash's StateCache: a cached state's recurrent layers in GPU memory as its StateCodec writes them (int8 codes, a bf16
// scale a block of 32, layer by layer), quantized from the running state and back on the GPU; a slot is an extent of its
// own, reused once free.
enum { VALUES = GR_LAYER / 4, CODED = VALUES + VALUES / 32 * 2, SLOTS = 4096 }; // a layer's values, its bytes coded
static struct { uint64_t at; void *host; } slot[SLOTS];
static int slots, unused[SLOTS], free_slots;
void state_reset(void) { memset(slot, 0, sizeof slot); slots = free_slots = 0; } // their extents went with the GPU's buffers
size_t q4_state_bytes(void) { return (size_t)nrec * CODED; }
void q4_state_free(int i) { if (i >= 0 && i < slots) unused[free_slots++] = i; }
int q4_state_save(int i, FILE *f) { return i < 0 || i >= slots ? -1 : part_io(slot[i].host, q4_state_bytes(), f, 1); }
static int slot_take(void) {
    if (!free_slots) {
        if (slots == SLOTS || !(slot[slots].at = gpu_extent(q4_state_bytes(), &slot[slots].host, 0))) fatal("no GPU memory for a cached state");
        return slots++;
    }
    return unused[--free_slots];
}
static void codec(const char *kernel, int i, uint64_t from, uint64_t to) {
    const struct { uint64_t state_layer_bytes, codes_layer_bytes, scales_offset; uint32_t threads_per_layer, padding; } p = {GR_LAYER, CODED, VALUES, VALUES / 16, 0};
    gpu_begin(); gpu_reach(slot[i].at);
    SP(kernel, GRID(VALUES / 16 / 256, nrec, 1, 256), p, from, to);
    gpu_wait(gpu_submit());
}
static int state_io(uint64_t state, FILE *f, int write, int ref) { // its coded bytes (a file), or its slot (a cached state in memory)
    int i = -1, bad;
    if (write || !ref) i = slot_take();
    if (write) codec("state_quantize", i, state, slot[i].at);
    bad = ref ? part_io(&i, 4, f, write) || i < 0 || i >= slots : part_io(slot[i].host, q4_state_bytes(), f, write);
    if (!write && !bad) codec("state_dequantize", i, slot[i].at, state);
    if (!ref) q4_state_free(i);
    return bad ? -1 : 0;
}

// A session's parts that a snapshot of n tokens or a copy takes whole: its tokens (the pending pick and drafts
// included), its PLE history, the MTP residual row of its pending draft, the draft's ring. The recurrent states, the
// pending keys and the pages go apart.
enum { TOKENS, HISTORY, RESIDUAL, RING, PARTS };
static uint64_t part(int s, int i, int n, size_t *bytes) {
    const uint64_t at[PARTS] = {G.tok, G.ph, G.hm, G.dK};
    const size_t len[PARTS] = {((size_t)(n + 8 < sess_ctx ? n + 8 : sess_ctx) + 16) * 4, PH_BYTES, 4 * D * 4, q4_dflash ? 2 * RING_BYTES : 0};
    *bytes = len[i];
    return at_session(at[i], s);
}
static void whole(int s) { gdn[s].tree = 0; gdn[s].pend = 0; images_clear(s); } // session s's state is about to be written: nothing pends
// cap: a capture slot + 1 (written only): the state the last prompt forward captured in it in place of the session's
static int snapshot(int s, int n, FILE *f, int write, int cap, int ref) {
    if (!write) whole(s); else if (!cap) gdn_fold_now(s);
    const uint64_t slot = G.cap + (uint64_t)(cap - 1) * capb, cell = cap ? slot : gdn_cell(s, 0);
    const size_t conv = (size_t)nrec * GC_LAYER;
    if (!write) gdn[s].par[0] = gdn[s].par[1] = 0;
    for (int i = 0; i < PARTS; i++) {
        size_t len; uint64_t at = part(s, i, n, &len);
        if (cap && i == HISTORY) at = slot + gcell;
        if (cap && i == RING) at = slot + gcell + PH_BYTES;
        if (part_io(host(at), len, f, write)) return -1;
        if (i == TOKENS && part_io(host(cell), conv, f, write)) return -1;
        for (int r = 0; i == HISTORY && r < natt; r++)
            if (part_io(host(cap ? G.capp + ((uint64_t)(cap - 1) * natt + r) * KPEND : kv_pend(s, r, 0)), KPEND, f, write)) return -1;
    }
    if (!write) images_scan(s, n);
    return pages_io(s, n, f, write, ref) || state_io(cell + conv, f, write, ref) ? -1 : 0;
}
int q4_stash(int s, int cap, int n, FILE *f) { return snapshot(s, n, f, 1, cap, 1); }
int q4_unstash(int s, int n, FILE *f, int ref) { return snapshot(s, n, f, 0, 0, ref); }
void q4_cap_ring(int s, int k) { copy(at_session(G.dK, s), G.cap + (uint64_t)k * capb + gcell + PH_BYTES, 2 * RING_BYTES); }
void q4_copy(int d, int s, int n) {
    size_t len;
    gdn_fold_now(s); whole(d);
    memcpy(host(gdn_cell(d, 0)), host(gdn_cell(s, 0)), gcell);
    for (int i = 0; i < PARTS; i++) { const uint64_t from = part(s, i, n, &len); memcpy(host(part(d, i, n, &len)), host(from), len); }
    memcpy(gdn[d].par, gdn[s].par, 2);
    memcpy(host(at_session(G.kpd, d)), host(at_session(G.kpd, s)), (size_t)2 * natt * KPEND);
    pages_copy(d, s, n);
    images_scan(d, n);
}
void q4_clear(int s) {
    gdn[s] = (struct Gdn){0}; images_clear(s);
    pages_drop(s);
    memset(host(at_session(G.gst, s)), 0, G.kpt - G.gst);
}
// The last forward's row `row` the last one session s keeps: its rows to it pend (a chain), its PLE history rolls back.
void q4_restore(int s, int row) {
    for (int l = 0; l < kcv[0].n; l++) if (kcv[0].lane[l].s == s) kcv[0].keep[l] = (uint32_t)(row - kcv[0].lane[l].first); // its path, to commit
    gdn[s].pend = (2u << (row - gdn[s].first)) - 1;
    copy(G.psnap + (uint64_t)row * PH_BYTES, at_session(G.ph, s), PH_BYTES);
}
const char *q4_identity(void) { // with Splash's GDN cells
    static char id[128];
    snprintf(id, sizeof id, "qwen4exp %zu %zu paged int8 kv pages last%s%s int8 states last, gdn cells", fsz[0], fmap[1] ? fsz[1] : 0, q4_dflash ? " dflash ring" : "", q4_block || q4_dflash ? "" : " no mtp");
    return id;
}
