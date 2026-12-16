// lisa-text: attention and its paged key/value cache.
#include "model.h"

// Splash's paged KV cache (ops/PageStorage, engine/KvPool, ops/PagedAttention, ops/BlockIndexer; int8 pages): pages of
// KPT tokens in extents of extent_pages pages, each extent holding every attention layer's keys, key scales, values and
// value scales, then the index plane of every layer's pooled indexer keys. A page entry is its extent's address | its
// index (low 14 bits). A session holds a list of pages and its tables of entries: the page table, the index table, and
// the MTP block's (its layer as region 0, for the commits). Full pages may be shared; a session writes only from its
// position on, and a shared page it would write is copied first.
static uint32_t extent_pages, extents, pages, free_pages, most_pages;
static struct { uint64_t at; uint8_t *host; } extent[257];
static int (*reclaim)(void); // lets go of one cached state when the pool is at its budget
// A page: its users, and its key when a cached state's full page (0: none): its tokens' hash after its parent's key
// (Splash's KvCache block dedup). Pages of one bucket are chained: next is a page + 1, or 0.
static struct { uint64_t key; uint32_t next, ref; } *page;
static uint32_t *free_list, bucket[1 << 16];
static struct { uint32_t *page; int n; } held[GSES]; // each session's pages
static uint32_t table_pages, mask_words, score_rows; // a session's table entries; words of a block mask; rows of scores the scratch holds
static size_t extent_bytes(void) { return (size_t)extent_pages * natt * (KPL + KPI); }

static uint32_t *bucket_of(uint64_t k) { return &bucket[(k * 0x9E3779B97F4A7C15ull) >> 48]; }
static void unkey(uint32_t g) {
    if (!page[g].key) return;
    uint32_t *at = bucket_of(page[g].key);
    while (*at != g + 1) at = &page[*at - 1].next;
    *at = page[g].next; page[g].key = 0;
}
static void pool_add(uint64_t at, uint8_t *h) {
    const uint64_t aligned = (at + 0xffff) & ~0xffffull;
    extent[extents].at = aligned; extent[extents++].host = h + (aligned - at);
    page = realloc(page, (pages + extent_pages) * sizeof *page); memset(page + pages, 0, extent_pages * sizeof *page);
    free_list = realloc(free_list, (pages + extent_pages) * sizeof *free_list);
    for (uint32_t i = extent_pages; i-- > 0;) free_list[free_pages++] = pages + i;
    pages += extent_pages;
}
void kv_plan(int ctx, int nsess, size_t *unit) {
    const long n = lround((double)(128 << 20) / ((double)natt * (KPL + KPI)) / 256); // the multiple of 256 pages nearest 128 MiB
    extent_pages = (uint32_t)(n < 1 ? 1 : n) * 256;
    table_pages = (uint32_t)(ctx + 15 + KPT - 1) / KPT;
    // Splash's indexer geometry (Qwen4Steps): bitmap words of the window and its scratch slack, a prefill batch of
    // scores the native window's 256 rows' scratch holds
    mask_words = (uint32_t)((ctx + 15) / 4 + 3 + 31) / 32;
    const uint32_t native = (uint32_t)((kvi("qwen4exp.context_length") + 15) / 4 + 3 + 31) / 32, r = 256 * native / mask_words / 8 * 8;
    score_rows = r < 16 ? 16 : r;
    unit[PAGE] = table_pages; unit[MASK] = mask_words; unit[SCORE] = (size_t)score_rows * mask_words * 32;
    unit[POOL] = ((size_t)(nsess + 1) * table_pages + extent_pages - 1) / extent_pages * extent_bytes() + 0x10000; // every session's context and one more's
}
void kv_init(int nsess, size_t pool) {
    const uint64_t at = (G.pool + 0xffff) & ~0xffffull;
    for (size_t i = 0; (i + 1) * extent_bytes() < pool; i++) pool_add(at + i * extent_bytes(), host(at + i * extent_bytes()));
    most_pages = pages;
    for (int i = 0; i < nsess; i++) held[i].page = malloc(table_pages * sizeof(uint32_t));
    for (int i = 0; i < 32; i++) ((float *)host(G.ropf))[i] = powf(rbase, -(float)i / 32); // RopeScaling rotaryInverseFrequencies
}
void q4_cache_pages(size_t bytes, int (*fn)(void)) { most_pages = pages + (uint32_t)(bytes / extent_bytes()) * extent_pages; reclaim = fn; }

// A page's parts in host memory: for each region its keys, key scales, values and value scales, then its index slice
typedef struct { uint8_t *at; size_t n; } Part;
static Part page_part(uint32_t g, int i) {
    static const struct { int before, bytes; } part[] = {{0, 16384}, {16384, 256}, {16640, 16384}, {33024, 256}, {0, KPI}};
    const size_t E = extent_pages, x = g % E, r = (size_t)i / 5;
    const int k = i % 5;
    return (Part){extent[g / E].host + E * (k < 4 ? r * KPL + part[k].before : natt * (size_t)KPL + r * KPI) + x * part[k].bytes, part[k].bytes};
}
static uint32_t page_take(void) {
    while (!free_pages) { // a new extent within the budget, or the cache lets go of a state (Splash's reclaim)
        void *h; uint64_t a = 0;
        if (pages + extent_pages <= most_pages && extents < 256 && (a = gpu_extent(extent_bytes() + 0x10000, &h, 1))) pool_add(a, h);
        else if (!reclaim || !reclaim()) fatal("the KV pool is full (%u pages)", pages);
    }
    const uint32_t g = free_list[--free_pages];
    page[g].ref = 1;
    return g;
}
static uint32_t page_new(const uint32_t *from) { // a page of its own: from's bytes, or zeros (KvPool::clearPage)
    const uint32_t g = page_take();
    for (int i = 0; i < natt * 5; i++) { const Part d = page_part(g, i); if (from) memcpy(d.at, page_part(*from, i).at, d.n); else memset(d.at, 0, d.n); }
    return g;
}
static void page_drop(uint32_t g) { if (!--page[g].ref) { unkey(g); free_list[free_pages++] = g; } }
static void page_put(int s, int i, uint32_t g) {
    const uint64_t at = extent[g / extent_pages].at, index = at + (uint64_t)extent_pages * natt * KPL, mtp = (uint64_t)(natt - 1) * extent_pages;
    const uint64_t to[4] = {G.kpt, G.kit, G.kmp, G.kmi}, entry[4] = {at, index, at + mtp * KPL, index + mtp * KPI};
    for (int k = 0; k < 4; k++) ((uint64_t *)host(at_session(to[k], s)))[i] = entry[k] | g % extent_pages;
    held[s].page[i] = g;
}
// Session s writes positions from `first` and holds `end` tokens: its pages from first's on its own, end's covered
static void need(int s, int first, int end) {
    if (end > (int)table_pages * KPT) end = (int)table_pages * KPT;
    for (int i = first / KPT; i < held[s].n; i++) {
        const uint32_t old = held[s].page[i];
        if (page[old].ref == 1) { unkey(old); continue; } // its own page, written: no cached block any more
        page_put(s, i, page_new(i * KPT < first ? &old : NULL)); page_drop(old);
    }
    while (held[s].n * KPT < end) page_put(s, held[s].n++, page_new(NULL));
}
void kv_drop(int s) { while (held[s].n) page_drop(held[s].page[--held[s].n]); }
void kv_copy(int d, int s, int n) { // the pages wholly before n shared, the one of position n copied
    kv_drop(d);
    for (int i = 0; i <= n / KPT && i < held[s].n; i++) {
        uint32_t g = held[s].page[i];
        if (i < n / KPT) page[g].ref++; else g = page_new(&g);
        page_put(d, i, g); held[d].n = i + 1;
    }
}
static int page_io(uint32_t g, FILE *f, int write) {
    for (int i = 0; i < natt * 5; i++) { const Part p = page_part(g, i); if (part_io(p.at, p.n, f, write)) return -1; }
    return 0;
}
int q4_kv_pages(int n) { return ((n + 8 < q4_ctx ? n + 8 : q4_ctx) + KPT - 1) / KPT; }
void q4_pages_free(const uint32_t *ids, int np) { for (int i = 0; i < np; i++) if (ids[i] < pages && page[ids[i]].ref) page_drop(ids[i]); }
int q4_pages_save(const uint32_t *ids, int np, FILE *f) { for (int i = 0; i < np; i++) if (page_io(ids[i], f, 1)) return -1; return 0; }
// A full page the session holds, under its key k: a page the cache has under it already takes its place
// (KvCache::insert's writer), else it becomes the cache's.
static void page_share(int s, int i, uint64_t k) {
    const uint32_t g = held[s].page[i];
    uint32_t *b = bucket_of(k), h = *b;
    while (h && page[h - 1].key != k) h = page[h - 1].next;
    if (h && h - 1 != g) { page[h - 1].ref++; page_put(s, i, h - 1); page_drop(g); }
    else if (!h && !page[g].key) { page[g].key = k; page[g].next = *b; *b = g + 1; }
}
// A snapshot's pages for session s's first n tokens: their bytes (a file), or references (a cached state in memory,
// Splash's KvCache: the blocks shared)
int kv_pages_io(int s, int n, FILE *f, int write, int ref) {
    const int np = q4_kv_pages(n), *tok = q4_tokens(s);
    uint64_t k = 0;
    if (!write) kv_drop(s);
    if (write || !ref) need(s, write ? np * KPT : 0, np * KPT);
    for (int i = 0; i < np; i++) {
        if (!ref) { if (page_io(held[s].page[i], f, write)) return -1; continue; }
        if (write && (i + 1) * KPT <= n) {
            k ^= 1469598103934665603ull; // FNV-1a over the parent's key and the page's tokens
            for (int t = 0; t < KPT; t++) k = (k ^ (uint32_t)tok[i * KPT + t]) * 1099511628211ull;
            k += !k;
            page_share(s, i, k);
        }
        uint32_t g = write ? held[s].page[i] : 0;
        if (part_io(&g, 4, f, write) || g >= pages || !page[g].ref) return -1;
        if (!write) page_put(s, i, g), held[s].n = i + 1;
        page[g].ref++;
    }
    return 0;
}

// Splash's parameters
typedef struct { uint32_t committed, bound, layout_row, stage_row, stride, entries, splits, first_tile, first_slot, block_stride, block_list; } AttLane;
typedef struct { uint32_t sequences, first_sequence, rows, tiles, trees, last_rows, kv_pages, kv_offset; AttLane q[MAXL]; } AttParams;
typedef struct { uint32_t first_position, rows, blocks, row_offset, top_blocks, mask_words, score_stride, index_offset; float rope_scale; } IndexParams;
typedef struct { uint32_t lanes, first_position[MAXL], counts[MAXL], lane_records, top_blocks, mask_words, score_stride, index_offset; float rope_scale; uint32_t select_shards; } IndexTreeParams;
typedef struct { uint32_t tile_rows, mask_words, stride, sequences, rows; struct { uint32_t sequence, row_bound, first_position, list; } q[MAXL]; } ListParams;
typedef struct { uint32_t lanes, layer_rows, index_layer_bytes, fold_rows, first_position[MAXL]; } IndexCommitParams;
typedef struct { uint32_t extent_pages, regions, committed[MAXL]; } CommitParams;
typedef struct { uint32_t position, rope[3]; } Block;
_Static_assert(sizeof(AttParams) == 384 && sizeof(IndexTreeParams) == 96 && sizeof(ListParams) == 148 && sizeof(IndexCommitParams) == 48, "Splash's ABI");

struct KvCommit kcv[2];
static int ring; // the host-written rings' slot (records, positions, paths): a submission in flight may read the last
static uint64_t ring_at(uint64_t base, size_t slot) { return base + (uint64_t)(ring & 63) * slot; }
#define LANES (row_table - ROWS_HDR + ROWS_LANE) // the row table's lanes (SplashLaneRows)
#define TREE (row_table - ROWS_HDR + ROWS_TREE)  // and its tree rows (SplashTreeRow)
uint64_t kv_pend(int s, int r, int other) { // a session's pending keys of region r, the current copy or the other
    return at_session(G.kpd, s) + ((uint64_t)(gdn[s].par[r == natt - 1] ^ other) * natt + r) * KPEND;
}
// Eight buffers, one a lane of n: x of lane l, or of lane 0 in the free places
#define EACH_LANE(b, n, x) for (int k_ = 0; k_ < MAXL; k_++) { const int l = k_ < (n) ? k_ : 0; (b)[k_] = (x); }

// A history's splits (PagedAttention::plan of a layout that selects blocks, AttentionPlanning attentionSplits)
static uint32_t min_of(uint64_t a, uint64_t b) { return (uint32_t)(a < b ? a : b); }
static uint32_t splits(uint32_t rows, uint32_t hist) {
    const uint32_t tiles = (rows + 7) / 8;
    if (tiles > 1) return tiles > 32 ? 1 : 32 / tiles;
    const uint64_t visible = (uint64_t)hist + rows, by_page = ((visible + 31) / 32 + 15) / 16;
    const uint32_t blocks = min_of((visible + 3) / 4, (uint64_t)rows * 513), least = min_of((blocks + 7) / 8, 32);
    const uint32_t want = (blocks + 47) / 48 > least ? (blocks + 47) / 48 : least;
    return min_of(min_of(by_page < 32 ? 32 : by_page, 128), want < 1 ? 1 : want);
}
// The attention of region r: the lanes' queries staged and their keys and values stored, then the split and reduce
// dispatches of the groups of lanes the workspace holds (PagedAttention::addAttention, groupDispatches)
static void attend(Layer *L, int r, int T, int listed) {
    const struct KvCommit *c = &kcv[r == natt - 1];
    const int n = c->n;
    AttParams a = {.sequences = (uint32_t)n, .rows = (uint32_t)T, .trees = (uint32_t)decoding, .kv_pages = extent_pages, .kv_offset = (uint32_t)r * extent_pages * KPL};
    uint32_t stage = 0;
    for (int l = 0; l < n; l++) {
        const uint32_t p = c->anchor[l], m = c->bound[l], cells = (m + 31) / 32 * 32, tiles = (m + 7) / 8;
        a.q[l] = (AttLane){p, m, 0, stage, cells, (p + m + 31) / 32, splits(m, p), 0, 0, listed ? KSTRIDE : 0, listed ? (uint32_t)l * tiles : 0};
        stage += 2 * cells; a.tiles += tiles;
    }
    // a step of lanes of at most two tiles each runs its tiles in two parts, its splits filling four threadgroups a
    // core and no more (PagedAttention::plan's verify)
    const uint32_t parts = c->cap <= 16 ? 2 : 1, fill = (uint32_t)(4 * gpu_cores()) / (2 * parts * a.tiles);
    for (int l = 0; l < n && parts > 1; l++) if (a.q[l].splits > fill) a.q[l].splits = fill ? fill : 1;
    uint64_t b[15] = {G.qkvz, ga(L->qn), ga(L->kn), G.rcos, G.rsin, G.qh, [14] = LANES};
    EACH_LANE(b + 6, n, at_session(G.kpt, c->lane[l].s))
    gpu_run("attention_q8_qkv_kv2_g8_vt_f32", b, 15, &a, sizeof a, GRID(18, c->cap, n, 256));
    for (int from = 0, to; from < n; from = to) {
        uint32_t slot = 0, most = 0;
        AttParams p = a;
        memset(p.q, 0, sizeof p.q); p.first_sequence = (uint32_t)from; p.tiles = 0;
        for (to = from; to < n; to++) {
            AttLane q = a.q[to];
            const uint32_t t = (q.bound + 7) / 8;
            if (to > from && slot / 2 + t * q.splits > KW) break;
            q.first_tile = p.tiles; q.first_slot = slot; p.q[to - from] = q;
            p.tiles += t; slot += t * 2 * q.splits; if (q.splits > most) most = q.splits;
        }
        p.sequences = (uint32_t)(to - from);
        const uint64_t none = G.apw, counts = listed ? G.kcnt : none;
        uint64_t s[16] = {G.qh, G.apw, G.aps, [11] = decoding ? TREE : none, LANES, listed ? G.klist : none, counts, listed && decoding ? G.krm : none};
        EACH_LANE(s + 3, to - from, at_session(G.kpt, c->lane[from + l].s))
        gpu_run(parts > 1 ? "attention_q8_sparse_halves_kv2_g8_vt" : "attention_q8_sparse_kv2_g8_vt", s, 16, &p, sizeof p, GRID((int)(2 * parts * most), (int)p.tiles, 1, 256));
        SP("attention_sparse_reduce_kv2_g8_vt", GRID(2, 64, (int)p.tiles, 256), p, G.apw, G.aps, G.qkvz, G.goh, G.goh, G.goh, LANES, counts);
    }
}
// The indexer's queries and keys of the mix's rows (addIndexerProjections), or its keys alone in bf16 straight into
// `keys` where no row attends sparsely (addIndexerKeyProjection)
static void index_rows(Layer *L, uint64_t keys, int T, int sparse) {
    const uint64_t w[2] = {ga(L->ixq), ga(L->ixk)}, y[2] = {G.ixq, G.ixr}; const int N[2] = {512, 128}, f32 = L->ixk->ty == 0;
    if (!sparse) { float_proj(1, w + 1, f32, N + 1, &keys, T, 0); return; }
    float_proj(2, w, f32, N, y, T, 1);
    const int n = decoding ? nlane : 1;
    const uint32_t p[2] = {(uint32_t)n, (uint32_t)T};
    SP("block_indexer_project", GRID(decoding ? kcv[L->idx == natt - 1].cap : T, 5, n, 128), p, G.ixq, G.ixr, ga(L->ixqn), G.rcos, G.rsin, G.qsq, keys, LANES);
}
static void block_records(uint64_t to, int s, uint32_t first, uint32_t n) {
    Block *k = host(to);
    for (uint32_t i = 0; i < n; i++) { k[i].position = (first / 4 + i) * 4; position(s, (int)k[i].position, k[i].rope); }
}
static void block_lists(const struct KvCommit *c, int T) {
    const int n = c->n, rows = c->cap;
    ListParams p = {8, mask_words, KSTRIDE, (uint32_t)n, (uint32_t)T, {{0}}};
    const int tiles = (rows + 7) / 8;
    for (int l = 0; l < n; l++) p.q[l].sequence = (uint32_t)l, p.q[l].row_bound = (uint32_t)rows, p.q[l].first_position = c->anchor[l], p.q[l].list = (uint32_t)(l * tiles);
    SP("attention_block_lists", GRID(tiles, n, 1, 256), p, G.kmask, G.klist, G.kcnt, LANES);
}
// A forward's indexer in region r; whether its rows attend through block lists, as they do once a history is past the
// indexer's top blocks. A prompt chunk's (Qwen4ExpTarget addPrefillQsa; its lanes join only while every one is dense,
// q4_joins):
static int index_prompt(Layer *L, int r, int T) {
    const struct KvCommit *c = &kcv[r == natt - 1];
    const int sparse = c->n == 1 && (int)(c->anchor[0] + T) / 4 > 512;
    uint64_t rec = ring_at(G.krec, KRECS * 16 * (size_t)natt) + (uint64_t)r * KRECS * 16;
    IndexParams q = {0};
    index_rows(L, G.qsp, T, sparse);
    for (int l = 0; l < c->n; l++) {
        const int s = c->lane[l].s, n = c->lane[l].n, kept = q4_cap[l] - (q4_cap[l] && r == natt - 1);
        const uint32_t p0 = c->anchor[l], count = (p0 + n) / 4 - p0 / 4;
        const uint64_t keys = G.qsp + (uint64_t)c->lane[l].first * 256, pending = kv_pend(s, r, 0);
        q = (IndexParams){p0, (uint32_t)n, count, 0, 512, mask_words, mask_words * 32, (uint32_t)r * extent_pages * KPI, 1.0f};
        if (count) {
            block_records(rec, s, p0, count);
            SP("block_indexer_pool", GRID((int)count, 1, 1, 128), q, rec, keys, pending, ga(L->ixkn), G.ropf, at_session(G.kit, s));
            rec += count * sizeof(Block);
        }
        // the pending keys after the lane's rows, and after the row of a state captured inside the chunk
        const uint32_t after[2][2] = {{p0, (uint32_t)n}, {p0, (uint32_t)kept}};
        SP("block_indexer_pending", GRID(1, 1, 1, 128), after[0], keys, pending, kv_pend(s, r, 1));
        if (kept > 0) SP("block_indexer_pending", GRID(1, 1, 1, 128), after[1], keys, pending, G.capp + ((uint64_t)l * natt + r) * KPEND);
    }
    if (!sparse) return 0;
    q.blocks = 0;
    for (int at = 0; at < T; at += (int)score_rows) {
        q.row_offset = (uint32_t)at; q.rows = min_of((uint64_t)(T - at), score_rows);
        SP("block_indexer_score", GRID(((int)(c->anchor[0] + T) / 4 + 31) / 32, ((int)q.rows + 7) / 8, 1, 256), q, G.qsq, at_session(G.kit, c->lane[0].s), G.score);
        SP("block_indexer_select", GRID((int)q.rows, 1, 1, 1024), q, G.score, G.kmask);
    }
    return 1;
}
// a decode step's (addDecodeQsa):
static int index_decode(Layer *L, int r, int T) {
    const struct KvCommit *c = &kcv[r == natt - 1];
    const int n = c->n, cap = c->cap;
    const uint64_t keys = G.qsk + (uint64_t)r * QS * 256, pooled = G.qsb + (uint64_t)r * QS * 256, rec = ring_at(G.krec, KRECS * 16 * (size_t)natt) + (uint64_t)r * KRECS * 16;
    IndexTreeParams p = {.lanes = (uint32_t)n, .lane_records = 4, .top_blocks = 512, .mask_words = mask_words, .score_stride = mask_words * 32,
                         .index_offset = (uint32_t)r * extent_pages * KPI, .rope_scale = 1.0f};
    uint32_t sparse = 0, hist = 0;
    for (int l = 0; l < n; l++) {
        const uint32_t a = c->anchor[l], end = (a + (uint32_t)cap) / 4;
        p.first_position[l] = a; p.counts[l] = end - a / 4;
        block_records(rec + (uint64_t)l * 4 * sizeof(Block), c->lane[l].s, a, p.counts[l]);
        sparse |= end > 512; if (a / 4 > hist) hist = a / 4;
    }
    index_rows(L, keys, T, (int)sparse);
    uint64_t b[15] = {rec, keys, TREE, LANES, [12] = ga(L->ixkn), G.ropf, pooled};
    EACH_LANE(b + 4, n, kv_pend(c->lane[l].s, r, 0))
    gpu_run("block_indexer_pool_tree", b, 15, &p, sizeof p, GRID(cap, n, 1, 128));
    if (!sparse) return 0;
    uint64_t s[13] = {G.qsq, pooled, TREE, LANES, [12] = G.score};
    EACH_LANE(s + 4, n, at_session(G.kit, c->lane[l].s))
    gpu_run("block_indexer_score_tree", s, 13, &p, sizeof p, GRID((int)(hist + 31) / 32 + 1, (cap + 7) / 8, n, 256));
    SP("block_indexer_select_tree", GRID(cap, n, 1, 1024), p, G.score, TREE, LANES, G.kmask, G.krm, G.score);
    return 1;
}
// An attention layer on the mix G.mixb into G.brb: the indexer, then q|k|v as Splash's packed rows (bf16, 9216 a row),
// the attention and its output
void attention(Layer *L, int T) {
    static const int off[3] = {0, 8192, 8704};
    const int r = L->idx, listed = (decoding ? index_decode : index_prompt)(L, r, T);
    if (listed) block_lists(&kcv[r == natt - 1], T);
    proj_fused(3, (Ten *[]){L->q, L->k, L->v}, T, G.mixb, G.qkvz, 9216, off);
    attend(L, r, T, listed);
    proj('a', L->o, T, G.goh, G.brb, 0, D, 0);
}

// The commit of the last decode forward's kept paths (Runtime encodeVerifyCommit): the K/V of each lane's path to
// its depths (attention_q8_commit_kv2_vt), then the blocks the path completes into the index and the pending keys
// after it (block_indexer_commit). paths: a device word a lane, or 0 for the paths kcv keeps.
void kv_commit(int g, uint64_t paths) {
    struct KvCommit *c = &kcv[g];
    const int n = c->n, r0 = g ? natt - 1 : 0, regions = g ? 1 : natt - 1;
    if (!n) return;
    if (!paths) {
        paths = ring_at(G.kpath, 64) + (uint64_t)g * 32;
        for (int l = 0; l < n; l++) ((uint32_t *)host(paths))[l] = (2u << c->keep[l]) - 1;
    }
    CommitParams p = {extent_pages, (uint32_t)regions, {0}};
    IndexCommitParams x = {(uint32_t)n, QS, extent_pages * KPI, 0, {0}};
    for (int l = 0; l < n; l++) p.committed[l] = x.first_position[l] = c->anchor[l];
    uint64_t b[9] = {[8] = paths}, i[28] = {G.qsk + (uint64_t)r0 * QS * 256, G.qsb + (uint64_t)r0 * QS * 256, paths, c->rows - ROWS_HDR + ROWS_LANE};
    EACH_LANE(b, n, at_session(g ? G.kmp : G.kpt, c->lane[l].s))
    EACH_LANE(i + 4, n, kv_pend(c->lane[l].s, r0, 0))
    EACH_LANE(i + 12, n, kv_pend(c->lane[l].s, r0, 1))
    EACH_LANE(i + 20, n, at_session(g ? G.kmi : G.kit, c->lane[l].s))
    gpu_run("attention_q8_commit_kv2_vt", b, 9, &p, sizeof p, GRID(regions * 2, n, 1, 256));
    gpu_run("block_indexer_commit", i, 28, &x, sizeof x, GRID(regions, n, 1, 128));
    for (int l = 0; l < n; l++) gdn[c->lane[l].s].par[g] ^= 1;
    c->n = 0;
}
void q4_kv_commit(void) { kv_commit(0, 0); }

int q4_spec; // the MTP forwards of drafts: their rows are not the session's (no commit)
// A forward's pages and RoPE tables (g: the trunk's or the MTP block's), and after it its commit: a prompt chunk's
// pending keys are the next copy; a decode forward's final rows commit at once, a verify's once it is kept.
void kv_start(int g, int T) {
    struct KvCommit *c = &kcv[g];
    const int *r = host(row_table);
    ring++;
    *c = (struct KvCommit){.n = nlane, .rows = row_table};
    for (int l = 0; l < nlane; l++) { c->lane[l] = lane[l]; if (lane[l].n > c->cap) c->cap = lane[l].n; }
    for (int l = 0; l < nlane; l++) {
        const int at = ver.n ? ver.anchor[l] : r[2 * lane[l].first + 1];
        c->anchor[l] = (uint32_t)at; c->keep[l] = (uint32_t)lane[l].n - 1; c->bound[l] = (uint32_t)(decoding ? c->cap : lane[l].n);
        need(lane[l].s, at, at + (int)c->bound[l]);
    }
    if (decoding && !image_rows(T, 0)) { // each lane's rows from its anchor, text alone
        struct { uint32_t lanes, rows; float scale; uint32_t anchors[MAXL]; } p = {(uint32_t)nlane, (uint32_t)T, 1.0f, {0}};
        for (int l = 0; l < nlane; l++) { uint32_t at[3]; position(c->lane[l].s, (int)c->anchor[l], at); p.anchors[l] = at[0]; }
        SP("rope_build_tree_tables", GRID(c->cap, nlane, 1, 32), p, LANES, TREE, G.ropf, G.rcos, G.rsin);
        return;
    }
    const uint64_t pos = ring_at(G.krpos, TM * 12);
    uint32_t *at = host(pos);
    for (int t = 0; t < T; t++) position(r[2 * t], r[2 * t + 1], at + 3 * t);
    const struct { uint32_t target_rows, draft_rows; float scale; } p = {(uint32_t)T, 0, 1.0f};
    SP("rope_build_tables", GRID((T * 32 + 255) / 256, 1, 1, 256), p, pos, pos, G.ropf, G.ropf, G.rcos, G.rsin, G.rcos, G.rsin);
}
void kv_end(int g) {
    if (!decoding) { for (int l = 0; l < nlane; l++) gdn[lane[l].s].par[g] ^= 1; kcv[g].n = 0; }
    else if (g ? !q4_spec : !q4_verifying && !q4_tree) kv_commit(g, 0);
}
