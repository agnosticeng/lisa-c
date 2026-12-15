// lisa-core: attention and its paged key/value cache.
#include "model.h"

// Splash's paged KV cache (ops/PageStorage, engine/KvPool, ops/PagedAttention, ops/BlockIndexer; for Qwen4-35B-A3B's
// int8 pages): pages of 32 tokens in extents of kvE pages, each extent holding every attention layer's keys, key
// scales, values (token-major) and value scales, then the index plane of every layer's pooled indexer keys. A page
// entry is its extent's address | its index (low 14 bits). A session holds a list of pages and its tables of entries:
// the page table, the index table (entries into the index plane), and the MTP block's tables (its layer's region as
// region 0, for the commits). Full pages may be shared (q4_copy); a session writes only from its position on, and a
// shared page it would write is copied first (lisa rewrites positions, which Splash's requests never do).
typedef struct { uint32_t committed, bound, layout_row, stage_row, stride, entries, splits, first_tile, first_slot, block_stride, block_list; } KSeq;
typedef struct { uint32_t sequences, first_sequence, rows, tiles, trees, last_rows, kv_pages, kv_offset; KSeq q[8]; } KAtt;
typedef struct { uint32_t first_position, rows, blocks, row_offset, top_blocks, mask_words, score_stride, index_offset; float rope_scale; } KIxSeq;
typedef struct { uint32_t lanes, first_position[8], counts[8], lane_records, top_blocks, mask_words, score_stride, index_offset; float rope_scale; uint32_t select_shards; } KIxTree;
typedef struct { uint32_t tile_rows, mask_words, stride, sequences, rows; struct { uint32_t sequence, row_bound, first_position, list; } q[8]; } KLists;
typedef struct { uint32_t lanes, layer_rows, index_layer_bytes, fold_rows, first_position[8]; } KIxCommit;
typedef struct { uint32_t extent_pages, regions, committed[8]; } KPathCommit;
typedef struct { uint32_t target_rows, draft_rows; float target_scale; } KRope;
typedef struct { uint32_t lanes, rows; float target_scale; uint32_t anchors[8]; } KRopeTree;
typedef struct { uint32_t position, rope[3]; } KBlock;
_Static_assert(sizeof(KAtt) == 384 && sizeof(KIxTree) == 96 && sizeof(KLists) == 148 && sizeof(KIxCommit) == 48, "Splash's ABI");
uint32_t kvE, kvN, kvR, kvTpp, kvMW, kvSS, kvSR; // extent pages, pool pages, regions, table entries, mask words, score stride, prefill score rows
uint64_t kvX, kvXa[257]; uint8_t *kvXh[257]; // an extent's bytes; each extent's address and host view
uint32_t kvNX, kvCapP; // extents, the pages the pool may grow to (KvPool::growExtent within the budget)
int (*kv_reclaim)(void); // lets go of one cached state when the pool is at its budget
// Splash's KvCache block dedup: a cached state's full page keyed by its 32 tokens after its parent page's key; kvKey
// per page (0: none), kvH the open-addressed table of the keys
uint64_t *kvKey;
typedef struct { uint64_t k; uint32_t g; } KH;
static KH *kvH; static uint32_t kvHN;
uint16_t *kvRef; uint32_t *kvFree, kvNF, *kvPg[GSES]; int kvNp[GSES];
static int kring; // the host-written rings' slot (records, positions, paths): a submission in flight may read the last
static void sp3(const char *fn, const uint64_t *b, int nb, const void *p, int plen, int gx, int gy, int gz, int th) { gpu_sp(fn, 0, 0, b, nb, p, plen, nb, gx, gy, gz, th, 0); }
static uint64_t kv_pt(int s) { return G.kpt + (uint64_t)s * sess_stride; }
static uint64_t kv_it(int s) { return G.kit + (uint64_t)s * sess_stride; }
static uint64_t kv_mi(int s) { return G.kmi + (uint64_t)s * sess_stride; }
static uint64_t kv_mp(int s) { return G.kmp + (uint64_t)s * sess_stride; }
uint64_t kv_pend(int s, int r, int par) { return G.kpd + (uint64_t)s * sess_stride + ((uint64_t)par * kvR + r) * KPEND; }
int kv_grp(int r) { return r == (int)kvR - 1; } // the MTP block's layer: pending keys of its own
uint8_t *kv_ext(uint32_t g) { return kvXh[g / kvE]; }
static uint32_t kh_slot(uint64_t k) { return (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> 32) & (kvHN - 1); }
uint32_t kh_find(uint64_t k) {
    for (uint32_t i = kh_slot(k); kvH[i].k; i = (i + 1) & (kvHN - 1)) if (kvH[i].k == k) return kvH[i].g;
    return UINT32_MAX;
}
void kh_ins(uint64_t k, uint32_t g) { uint32_t i = kh_slot(k); while (kvH[i].k) i = (i + 1) & (kvHN - 1); kvH[i] = (KH){k, g}; }
static void kh_del(uint64_t k, uint32_t g) { // backward-shift deletion
    const uint32_t m = kvHN - 1;
    uint32_t i = kh_slot(k);
    while (kvH[i].k && !(kvH[i].k == k && kvH[i].g == g)) i = (i + 1) & m;
    if (!kvH[i].k) return;
    for (uint32_t j = i;;) {
        j = (j + 1) & m;
        if (!kvH[j].k) break;
        const uint32_t h = kh_slot(kvH[j].k);
        if (i <= j ? (h > i && h <= j) : (h > i || h <= j)) continue; // its home is between the hole and it
        kvH[i] = kvH[j]; i = j;
    }
    kvH[i].k = 0;
}
void kh_build(void) {
    free(kvH); kvHN = 1024; while (kvHN < 2 * kvN) kvHN *= 2;
    kvH = calloc(kvHN, sizeof *kvH);
    for (uint32_t g = 0; g < kvN; g++) if (kvKey[g]) kh_ins(kvKey[g], g);
}
static void kv_unkey(uint32_t g) { if (kvKey[g]) { kh_del(kvKey[g], g); kvKey[g] = 0; } }
uint64_t kv_key(uint64_t parent, const int *tok) { // FNV-1a over the parent's key and the page's tokens
    uint64_t h = 1469598103934665603ull ^ parent;
    for (int i = 0; i < 32; i++) h = (h ^ (uint32_t)tok[i]) * 1099511628211ull;
    return h ? h : 1;
}
// One more extent past the budget's pages, as Splash's pool grows (the scratch holds the first ones)
static int kv_grow(void) {
    if (kvN + kvE > kvCapP || kvNX == 256) return 0;
    void *h; const uint64_t a = gpu_extent(kvX + (64 << 10), &h);
    if (!a) return 0;
    const uint64_t al = (a + 0xffff) & ~(uint64_t)0xffff;
    kvXa[kvNX] = al; kvXh[kvNX++] = (uint8_t *)h + (al - a);
    kvRef = realloc(kvRef, (size_t)(kvN + kvE) * 2); memset(kvRef + kvN, 0, (size_t)kvE * 2);
    kvKey = realloc(kvKey, (size_t)(kvN + kvE) * 8); memset(kvKey + kvN, 0, (size_t)kvE * 8);
    kvFree = realloc(kvFree, (size_t)(kvN + kvE) * 4);
    for (uint32_t i = kvN + kvE; i-- > kvN;) kvFree[kvNF++] = i;
    kvN += kvE; kh_build();
    return 1;
}
// the four slices of page g in region r (keys, key scales, values, value scales), then its index slice: offset, bytes
void kv_slices(uint32_t g, int r, size_t *off, size_t *len) {
    const size_t E = kvE, x = g % kvE, b = (size_t)r * E * KPL;
    off[0] = b + x * 16384; len[0] = 16384;
    off[1] = b + E * 16384 + x * 256; len[1] = 256;
    off[2] = b + E * 16640 + x * 16384; len[2] = 16384;
    off[3] = b + E * 33024 + x * 256; len[3] = 256;
    off[4] = E * kvR * KPL + (size_t)r * E * KPI + x * KPI; len[4] = KPI;
}
static void kv_zero(uint32_t g) { // a new page reads zero (KvPool::clearPage)
    uint8_t *e = kv_ext(g); size_t o[5], n[5];
    for (uint32_t r = 0; r < kvR; r++) { kv_slices(g, r, o, n); for (int i = 0; i < 5; i++) memset(e + o[i], 0, n[i]); }
}
void kv_dup(uint32_t d, uint32_t g) {
    uint8_t *ed = kv_ext(d), *eg = kv_ext(g); size_t od[5], og[5], n[5];
    for (uint32_t r = 0; r < kvR; r++) { kv_slices(d, r, od, n); kv_slices(g, r, og, n); for (int i = 0; i < 5; i++) memcpy(ed + od[i], eg + og[i], n[i]); }
}
uint32_t kv_take(void) {
    while (!kvNF && !kv_grow()) // at the budget: the cache lets go of a state (Splash's reclaim)
        if (!kv_reclaim || !kv_reclaim()) die("the KV pool is full (%u pages)", kvN);
    const uint32_t g = kvFree[--kvNF]; kvRef[g] = 1; return g;
}
void kv_unref(uint32_t g) { if (!--kvRef[g]) { kv_unkey(g); kvFree[kvNF++] = g; } }
void kv_put(int s, int i, uint32_t g) {
    const uint64_t ext = kvXa[g / kvE], x = g % kvE, plane = ext + (uint64_t)kvE * kvR * KPL;
    kvPg[s][i] = g;
    ((uint64_t *)host(kv_pt(s)))[i] = ext | x;
    ((uint64_t *)host(kv_it(s)))[i] = plane | x;
    ((uint64_t *)host(kv_mp(s)))[i] = (ext + (uint64_t)(kvR - 1) * kvE * KPL) | x;
    ((uint64_t *)host(kv_mi(s)))[i] = (plane + (uint64_t)(kvR - 1) * kvE * KPI) | x;
}
// Session s writes positions from `first` and holds `end` tokens: its pages from first's on its own, end's covered
void kv_need(int s, int first, int end) {
    if (end > (int)kvTpp * KPT) end = kvTpp * KPT;
    for (int i = first / KPT; i < kvNp[s]; i++)
        if (kvRef[kvPg[s][i]] > 1) {
            const uint32_t g = kv_take();
            if (i * KPT < first) kv_dup(g, kvPg[s][i]); else kv_zero(g);
            kv_unref(kvPg[s][i]); kv_put(s, i, g);
        } else kv_unkey(kvPg[s][i]); // its own page, written: no cached block any more
    while (kvNp[s] * KPT < end) { const uint32_t g = kv_take(); kv_zero(g); kv_put(s, kvNp[s]++, g); }
}
void kv_drop(int s) { for (int i = 0; i < kvNp[s]; i++) kv_unref(kvPg[s][i]); kvNp[s] = 0; }
static uint64_t kv_lay(void) { return rows_addr() - ROWS_HDR + ROWS_LANE; }  // the row table's lanes (SplashLaneRows)
static uint64_t kv_tree(void) { return rows_addr() - ROWS_HDR + ROWS_TREE; } // and its tree rows (SplashTreeRow)
static uint64_t kv_ring(uint64_t base, size_t slot) { return base + (uint64_t)(kring & 63) * slot; }
// a history's splits (PagedAttention::plan of a layout that selects blocks, AttentionPlanning attentionSplits)
static uint32_t kv_splits(uint32_t rows, uint32_t hist) {
    const uint32_t tiles = (rows + 7) / 8;
    if (tiles > 1) { const uint32_t f = 32 / tiles; return f < 1 ? 1 : f; }
    const uint64_t visible = (uint64_t)hist + rows, pages = (visible + 31) / 32, hb = (visible + 3) / 4;
    uint64_t sp = (pages + 15) / 16; sp = sp < 32 ? 32 : sp > 128 ? 128 : sp;
    const uint64_t bl = hb < (uint64_t)rows * 513 ? hb : (uint64_t)rows * 513, a = (bl + 47) / 48, u = (bl + 7) / 8;
    uint64_t want = a > (u < 32 ? u : 32) ? a : (u < 32 ? u : 32); want = want < 1 ? 1 : want > 128 ? 128 : want;
    return (uint32_t)(sp < want ? sp : want);
}
// One attention layer (region r) of n sequences: their queries staged and keys and values stored, then the split and
// reduce dispatches of the groups of sequences the workspace holds (PagedAttention::addAttention, groupDispatches)
static void kv_attend(Layer *L, int r, int n, KSeq *q, const int *ses, int rows, int trees, int listed) {
    const uint64_t lay = kv_lay(), tree = trees ? kv_tree() : G.apw;
    KAtt a; memset(&a, 0, sizeof a);
    a.sequences = n; a.rows = rows; a.trees = trees; a.kv_pages = kvE; a.kv_offset = (uint32_t)r * kvE * KPL;
    uint32_t bound = 0;
    for (int i = 0; i < n; i++) { a.tiles += (q[i].bound + 7) / 8; if (q[i].bound > bound) bound = q[i].bound; }
    // a step of lanes of at most two tiles each runs its tiles in two parts, its splits filling four threadgroups a
    // core and no more (PagedAttention::plan's verify)
    const uint32_t parts = bound <= 16 ? 2 : 1;
    if (parts > 1) {
        const uint32_t fill = (uint32_t)(4 * (gpu_cores() ? gpu_cores() : 40)) / (2 * parts * a.tiles);
        for (int i = 0; i < n; i++) if (q[i].splits > fill) q[i].splits = fill ? fill : 1;
    }
    for (int i = 0; i < n; i++) a.q[i] = q[i];
    uint64_t b[17] = {G.qkvz, ga(L->qn), ga(L->kn), G.rcos, G.rsin, G.qh};
    for (int k = 0; k < 8; k++) b[6 + k] = kv_pt(ses[k < n ? k : 0]);
    b[14] = lay;
    sp3("attention_q8_qkv_kv2_g8_vt_f32", b, 15, &a, sizeof a, 18, (int)bound, n, 256);
    for (int d0 = 0, d1; d0 < n; d0 = d1) {
        uint32_t slots = 0, tile = 0, slot = 0, most = 0;
        for (d1 = d0; d1 < n; d1++) {
            const uint32_t t = (q[d1].bound + 7) / 8 * q[d1].splits;
            if (d1 > d0 && slots + t > KW) break;
            slots += t;
        }
        KAtt p = a; p.sequences = d1 - d0; p.first_sequence = d0;
        memset(p.q, 0, sizeof p.q);
        for (int i = 0; i < d1 - d0; i++) {
            const uint32_t t = (q[d0 + i].bound + 7) / 8;
            p.q[i] = q[d0 + i]; p.q[i].first_tile = tile; p.q[i].first_slot = slot;
            tile += t; slot += t * 2 * q[d0 + i].splits; if (q[d0 + i].splits > most) most = q[d0 + i].splits;
        }
        p.tiles = tile;
        uint64_t s[16] = {G.qh, G.apw, G.aps};
        for (int k = 0; k < 8; k++) s[3 + k] = kv_pt(ses[d0 + (k < d1 - d0 ? k : 0)]);
        s[11] = tree; s[12] = lay; s[13] = listed ? G.klist : G.apw; s[14] = listed ? G.kcnt : G.apw; s[15] = listed && trees ? G.krm : G.apw;
        sp3(parts > 1 ? "attention_q8_sparse_halves_kv2_g8_vt" : "attention_q8_sparse_kv2_g8_vt", s, 16, &p, sizeof p, (int)(2 * parts * most), (int)tile, 1, 256);
        const uint64_t rd[8] = {G.apw, G.aps, G.qkvz, G.goh, G.goh, G.goh, lay, listed ? G.kcnt : G.apw};
        sp3("attention_sparse_reduce_kv2_g8_vt", rd, 8, &p, sizeof p, 2, 64, (int)tile, 256);
    }
}
// The RoPE tables of a forward's rows (rope_build_tables of a prompt chunk's positions, rope_build_tree_tables of a
// decode step's lanes from their anchors)
static void kv_rope(int T, int tree, const uint32_t *anc, int lanes, int cap) {
    if (!tree) {
        const uint64_t pos = kv_ring(G.krpos, (size_t)TM * 12);
        uint32_t *p = host(pos); const int *r = host(rows_addr());
        for (int t = 0; t < T; t++) p[3 * t] = p[3 * t + 1] = p[3 * t + 2] = (uint32_t)r[2 * t + 1];
        const KRope k = {(uint32_t)T, 0, 1.0f};
        const uint64_t b[8] = {pos, pos, G.ropf, G.ropf, G.rcos, G.rsin, G.rcos, G.rsin};
        sp3("rope_build_tables", b, 8, &k, sizeof k, (T * 32 + 255) / 256, 1, 1, 256);
        return;
    }
    KRopeTree k = {(uint32_t)lanes, (uint32_t)T, 1.0f, {0}};
    for (int l = 0; l < lanes; l++) k.anchors[l] = anc[l];
    const uint64_t b[5] = {kv_lay(), kv_tree(), G.ropf, G.rcos, G.rsin};
    sp3("rope_build_tree_tables", b, 5, &k, sizeof k, cap, lanes, 1, 32);
}
// A prompt chunk's indexer (Qwen4ExpTarget addPrefillQsa), of its lanes' rows in region r: whether they attend
// through block lists (a lone lane's: lanes join only while every one is dense, q4_joins)
int kv_pqsa(Layer *L, int r, int T) {
    const int *rw = host(rows_addr()), sparse = nlane == 1 && (rw[1] + T) / 4 > 512;
    const uint64_t kp = G.qsk + (uint64_t)kvR * QS * 256, lay = kv_lay(), io = (uint64_t)r * kvE * KPI;
    const uint32_t pr[2] = {1, (uint32_t)T};
    // the indexer projections of the mix's bf16 rows (addIndexerProjections), or its keys alone in bf16 straight into
    // the keys where no row attends sparsely (addIndexerKeyProjection)
    if (sparse) {
        const uint64_t iw[2] = {ga(L->ixq), ga(L->ixk)}, iy[2] = {G.ixq, G.ixr}; const int in[2] = {512, 128};
        sp_float2(2, iw, L->ixq->ty == 0, in, iy, T, 1);
        const uint64_t b[8] = {G.ixq, G.ixr, ga(L->ixqn), G.rcos, G.rsin, G.qsq, kp, lay};
        sp3("block_indexer_project", b, 8, pr, 8, T, 5, 1, 128);
    } else sp_float(ga(L->ixk), L->ixk->ty == 0, D, 128, T, kp, 0);
    KIxSeq q;
    for (int l = 0, at = 0; l < nlane; l++) {
        const int s = lane_s[l], p0 = rw[2 * lane_f[l] + 1], n = lane_n[l], par = kpar[s][kv_grp(r)];
        const uint64_t kl = kp + (uint64_t)lane_f[l] * 256, pin = kv_pend(s, r, par);
        const int count = (p0 + n) / 4 - p0 / 4;
        q = (KIxSeq){(uint32_t)p0, (uint32_t)n, (uint32_t)count, 0, 512, kvMW, kvSS, (uint32_t)io, 1.0f};
        if (count) {
            const uint64_t rec = kv_ring(G.krec, (size_t)(TM / 4 + 2) * 16 * kvR) + ((uint64_t)r * (TM / 4 + 2) + at) * 16;
            KBlock *k = host(rec);
            for (int i = 0; i < count; i++) { const uint32_t at = (uint32_t)(p0 / 4 + i) * 4; k[i] = (KBlock){at, {at, at, at}}; }
            const uint64_t b[6] = {rec, kl, pin, ga(L->ixkn), G.ropf, kv_it(s)};
            sp3("block_indexer_pool", b, 6, &q, sizeof q, count, 1, 1, 128);
        }
        { const uint32_t pp[2] = {(uint32_t)p0, (uint32_t)n}; const uint64_t b[3] = {kl, pin, kv_pend(s, r, par ^ 1)}; sp3("block_indexer_pending", b, 3, pp, 8, 1, 1, 1, 128); }
        const int ret = kv_grp(r) ? q4_cap[l] - 1 : q4_cap[l]; // a state captured inside the chunk: its pending keys
        if (q4_cap[l] && ret > 0) { const uint32_t pp[2] = {(uint32_t)p0, (uint32_t)ret}; const uint64_t b[3] = {kl, pin, G.capp + ((uint64_t)l * kvR + r) * KPEND}; sp3("block_indexer_pending", b, 3, pp, 8, 1, 1, 1, 128); }
        at += count;
    }
    if (sparse) {
        const int s = lane_s[0], p0 = rw[1], blocks = (p0 + T) / 4;
        for (int o = 0; o < T; o += (int)kvSR) {
            KIxSeq w = q; w.row_offset = (uint32_t)o; w.rows = (uint32_t)(T - o < (int)kvSR ? T - o : (int)kvSR); w.blocks = 0;
            const uint64_t b[3] = {G.qsq, kv_it(s), G.score}, m[2] = {G.score, G.kmask};
            sp3("block_indexer_score", b, 3, &w, sizeof w, (blocks + 31) / 32, ((int)w.rows + 7) / 8, 1, 256);
            sp3("block_indexer_select", m, 2, &w, sizeof w, (int)w.rows, 1, 1, 1024);
        }
        KLists k = {8, kvMW, KSTRIDE, 1, (uint32_t)T, {{0, (uint32_t)T, (uint32_t)p0, 0}}};
        const uint64_t b[4] = {G.kmask, G.klist, G.kcnt, lay};
        sp3("attention_block_lists", b, 4, &k, sizeof k, (T + 7) / 8, 1, 1, 256);
    }
    return sparse;
}
// and its attention, the packed rows in G.qkvz
void kv_patt(Layer *L, int r, int T, int sparse) {
    const int *rw = host(rows_addr());
    KSeq a[8]; uint32_t stage = 0;
    for (int l = 0; l < nlane; l++) {
        const uint32_t p0 = (uint32_t)rw[2 * lane_f[l] + 1], n = (uint32_t)lane_n[l], cs = (n + 31) / 32 * 32;
        a[l] = (KSeq){p0, n, 0, stage, cs, (p0 + n + 31) / 32, kv_splits(n, p0), 0, 0, sparse ? KSTRIDE : 0, 0};
        stage += 2 * cs;
    }
    kv_attend(L, r, nlane, a, lane_s, T, 0, sparse);
}
struct KvCommit kcv[2];
static int kv_lanes(int grp, int T) { // the decode forward's lanes (gdn_lanes) and their anchors; their pages
    kcv[grp].n = nlane; kcv[grp].cap = 0; kcv[grp].rows = rows_addr();
    const int *r = host(rows_addr());
    for (int l = 0; l < nlane; l++) {
        const int s = lane_s[l], a = vn ? vla[l] : r[2 * lane_f[l] + 1];
        kcv[grp].s[l] = s; kcv[grp].f[l] = lane_f[l]; kcv[grp].anc[l] = (uint32_t)a; kcv[grp].keep[l] = (uint32_t)lane_n[l] - 1;
        if (lane_n[l] > kcv[grp].cap) kcv[grp].cap = lane_n[l];
    }
    for (int l = 0; l < nlane; l++) kv_need(kcv[grp].s[l], (int)kcv[grp].anc[l], (int)kcv[grp].anc[l] + kcv[grp].cap);
    (void)T; return kcv[grp].cap;
}
// A decode step's indexer (Qwen4ExpTarget addDecodeQsa), of the lanes kv_lanes took, in region r: whether its rows
// attend through block lists (every lane's, when one's history is past the indexer's top blocks)
int kv_dqsa(Layer *L, int r, int T) {
    const int g = kv_grp(r), n = kcv[g].n, cap = kcv[g].cap;
    const uint64_t lay = kv_lay(), tree = kv_tree(), keys = G.qsk + (uint64_t)r * QS * 256, bk = G.qsb + (uint64_t)r * QS * 256;
    int sparse = 0;
    KIxTree p; memset(&p, 0, sizeof p);
    p.lanes = (uint32_t)n; p.lane_records = 4; p.top_blocks = 512; p.mask_words = kvMW; p.score_stride = kvSS; p.index_offset = (uint32_t)r * kvE * KPI; p.rope_scale = 1.0f;
    uint32_t hist = 0;
    for (int l = 0; l < n; l++) {
        const uint32_t a = kcv[g].anc[l];
        p.first_position[l] = a; p.counts[l] = (a + (uint32_t)cap) / 4 - a / 4;
        if ((a + (uint32_t)cap) / 4 > 512) sparse = 1;
        if (a / 4 > hist) hist = a / 4;
    }
    if (sparse) {
        const uint64_t iw[2] = {ga(L->ixq), ga(L->ixk)}, iy[2] = {G.ixq, G.ixr}; const int in[2] = {512, 128};
        sp_float2(2, iw, L->ixq->ty == 0, in, iy, T, 1); // addIndexerProjections
        const uint32_t pr[2] = {(uint32_t)n, (uint32_t)T};
        const uint64_t b[8] = {G.ixq, G.ixr, ga(L->ixqn), G.rcos, G.rsin, G.qsq, keys, lay};
        sp3("block_indexer_project", b, 8, pr, 8, cap, 5, n, 128);
    } else sp_float(ga(L->ixk), L->ixk->ty == 0, D, 128, T, keys, 0); // bf16 keys straight from the float weights
    const uint64_t rec = kv_ring(G.krec, (size_t)(TM / 4 + 2) * 16 * kvR) + (uint64_t)r * (TM / 4 + 2) * 16;
    KBlock *k = host(rec);
    for (int l = 0; l < n; l++)
        for (uint32_t i = 0; i < p.counts[l]; i++) { const uint32_t at = (p.first_position[l] / 4 + i) * 4; k[l * 4 + i] = (KBlock){at, {at, at, at}}; }
    uint64_t b[16] = {rec, keys, tree, lay};
    for (int j = 0; j < 8; j++) { const int l = j < n ? j : 0; b[4 + j] = kv_pend(kcv[g].s[l], r, kpar[kcv[g].s[l]][g]); }
    b[12] = ga(L->ixkn); b[13] = G.ropf; b[14] = bk;
    sp3("block_indexer_pool_tree", b, 15, &p, sizeof p, cap, n, 1, 128);
    const int tiles = (cap + 7) / 8;
    if (sparse) {
        uint64_t s[13] = {G.qsq, bk, tree, lay};
        for (int j = 0; j < 8; j++) s[4 + j] = kv_it(kcv[g].s[j < n ? j : 0]);
        s[12] = G.score;
        sp3("block_indexer_score_tree", s, 13, &p, sizeof p, (int)(hist + 31) / 32 + 1, (cap + 7) / 8, n, 256);
        const uint64_t t[6] = {G.score, tree, lay, G.kmask, G.krm, G.score};
        sp3("block_indexer_select_tree", t, 6, &p, sizeof p, cap, n, 1, 1024);
        KLists q; memset(&q, 0, sizeof q);
        q.tile_rows = 8; q.mask_words = kvMW; q.stride = KSTRIDE; q.sequences = (uint32_t)n; q.rows = (uint32_t)T;
        for (int l = 0; l < n; l++) { q.q[l].sequence = (uint32_t)l; q.q[l].row_bound = (uint32_t)cap; q.q[l].first_position = p.first_position[l]; q.q[l].list = (uint32_t)(l * tiles); }
        const uint64_t c[4] = {G.kmask, G.klist, G.kcnt, lay};
        sp3("attention_block_lists", c, 4, &q, sizeof q, tiles, n, 1, 256);
    }
    return sparse;
}
// and its attention, the packed rows in G.qkvz
void kv_datt(Layer *L, int r, int T, int sparse) {
    const int g = kv_grp(r), n = kcv[g].n, cap = kcv[g].cap, tiles = (cap + 7) / 8;
    KSeq a[8];
    for (int l = 0; l < n; l++)
        a[l] = (KSeq){kcv[g].anc[l], (uint32_t)cap, 0, (uint32_t)(l * 2 * 32), 32, (kcv[g].anc[l] + (uint32_t)cap + 31) / 32, kv_splits((uint32_t)cap, kcv[g].anc[l]), 0, 0, sparse ? KSTRIDE : 0, sparse ? (uint32_t)(l * tiles) : 0};
    kv_attend(L, r, n, a, kcv[g].s, T, 1, sparse);
}
// The commit of the last decode forward's kept paths (Runtime encodeVerifyCommit): the K/V of each lane's path to
// its depths (attention_q8_commit_kv2_vt), then the blocks the path completes into the index and the pending keys
// after it (block_indexer_commit). paths: a device word a lane, or 0 for the paths kcv keeps.
void kv_commit(int g, uint64_t paths) {
    const int n = kcv[g].n;
    if (!n) return;
    if (!paths) {
        paths = G.kpath + ((uint64_t)(kring & 63) * 2 + (uint64_t)g) * 32;
        uint32_t *w = host(paths);
        for (int l = 0; l < n; l++) w[l] = (2u << kcv[g].keep[l]) - 1;
    }
    const int r0 = g ? (int)kvR - 1 : 0, regions = g ? 1 : (int)kvR - 1;
    KPathCommit c; memset(&c, 0, sizeof c); c.extent_pages = kvE; c.regions = (uint32_t)regions;
    KIxCommit x; memset(&x, 0, sizeof x); x.lanes = (uint32_t)n; x.layer_rows = QS; x.index_layer_bytes = kvE * KPI;
    for (int l = 0; l < n; l++) c.committed[l] = x.first_position[l] = kcv[g].anc[l];
    uint64_t b[9], i[28];
    for (int j = 0; j < 8; j++) {
        const int s = kcv[g].s[j < n ? j : 0];
        b[j] = g ? kv_mp(s) : kv_pt(s);
        i[4 + j] = kv_pend(s, r0, kpar[s][g]); i[12 + j] = kv_pend(s, r0, kpar[s][g] ^ 1); i[20 + j] = g ? kv_mi(s) : kv_it(s);
    }
    b[8] = paths;
    sp3("attention_q8_commit_kv2_vt", b, 9, &c, sizeof c, regions * 2, n, 1, 256);
    i[0] = G.qsk + (uint64_t)r0 * QS * 256; i[1] = G.qsb + (uint64_t)r0 * QS * 256; i[2] = paths; i[3] = kcv[g].rows - ROWS_HDR + ROWS_LANE;
    sp3("block_indexer_commit", i, 28, &x, sizeof x, regions, n, 1, 128);
    for (int l = 0; l < n; l++) kpar[kcv[g].s[l]][g] ^= 1;
    kcv[g].n = 0;
}
int q4_spec; // the MTP forwards of drafts: their rows are not the session's (no commit)
// A forward's pages, lanes and RoPE tables (g: the trunk's or the MTP block's), and after it its commit: a prompt
// chunk's pending keys are the next copy; a decode forward's final rows commit at once, a verify's once it is kept
void kv_start(int g, int T) {
    kring++;
    if (DSTEP(T)) {
        if (g) gdn_lanes(T, 0);
        const int cap = kv_lanes(g, T);
        kv_rope(T, 1, kcv[g].anc, nlane, cap);
        return;
    }
    const int *r = host(rows_addr());
    uint32_t *lr = (uint32_t *)((uint8_t *)host(rows_addr()) - ROWS_HDR + ROWS_LANE);
    for (int k = 0; k < nlane; k++) {
        lr[2 * k] = (uint32_t)lane_f[k]; lr[2 * k + 1] = (uint32_t)lane_n[k];
        const int p0 = r[2 * lane_f[k] + 1];
        kv_need(lane_s[k], p0, p0 + lane_n[k]);
    }
    kv_rope(T, 0, 0, 1, 0);
}
void kv_end(int g, int T) {
    if (!DSTEP(T)) { for (int k = 0; k < nlane; k++) kpar[lane_s[k]][g] ^= 1; return; }
    if (g ? !q4_spec : !q4_verifying && !q4_tree) kv_commit(g, 0);
}
void q4_kv_commit(void) { kv_commit(0, 0); }
