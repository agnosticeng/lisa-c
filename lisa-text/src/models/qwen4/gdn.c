// lisa-text: the recurrent layers (GDN) and the forward's lanes.
#include "model.h"

// Splash's GDN state (ops::GDN, kernels/metal/abi/GDN.h). A session holds two cells, each every recurrent layer's convolution
// rows (bf16, 3 x 8192 a layer) and then every layer's recurrent state (F32, 32 x 128 x 128 a layer): a forward reads
// its current cell and writes the other. A decode step leaves its rows on the session's tape (two slots, the last step's
// current) and folds the path the last step kept (pend, a row mask, 0 none) into its state first; a prompt forward, a
// snapshot or a copy wants the whole state, which gdn_fold makes (verify_gdn_fold_exact). first: the session's first row
// in the last forward. tree: the last step was a verify tree's, whose walk left the kept path at its lane's place.
// par: which copy of its pending indexer keys is current, the trunk's layers' and the MTP block's (kv.c).
struct Gdn gdn[GSES];
static struct Gdn kept[GSES];
void q4_hold(void) { memcpy(kept, gdn, sizeof gdn); experts_hold(); }
void q4_unhold(void) { memcpy(gdn, kept, sizeof gdn); experts_unhold(); }
uint64_t gdn_cell(int s, int other) { return at_session(G.gst, s) + (gdn[s].cell ^ other) * gcell; }
static uint64_t tape(int s, int other) { return (uint64_t)s * sess_stride + (uint64_t)(gdn[s].tape ^ other) * nrec * GT_LAYER; } // from G.gtape

uint32_t gdn_pend(int s) { // a session's pending path (a tree's: its walk's submission has completed)
    struct Gdn *g = &gdn[s];
    if (g->tree) {
        const int *o = q4_dcycle_out(g->lane), *row = q4_dcycle_rows(g->lane);
        g->pend = 0; g->tree = 0;
        for (int d = 0; d < o[DW_KEPT]; d++) g->pend |= 1u << row[d];
    }
    return g->pend;
}
// The whole state of session s in its current cell: its pending path folded into the cell the last step wrote, into
// the other cell (Splash's GDN::addFold, exact).
void gdn_fold(int s) {
    static int slot;
    const uint32_t path = gdn_pend(s);
    if (!path) return;
    const uint64_t mask = G.gmask + (uint64_t)(slot++ & 63) * 4;
    *(uint32_t *)host(mask) = path;
    const struct { uint64_t conv_layer_bytes, recurrent_layer_bytes, convolution_state_bytes, codes_layer_bytes, step_tape; uint32_t rows, padding; } p =
        {GC_LAYER, GR_LAYER, (uint64_t)nrec * GC_LAYER, GR_LAYER, tape(s, 0), (uint32_t)__builtin_popcount(path), 0};
    SP("verify_gdn_fold_exact_vh32", GRID(32, nrec, 1, 256), p, gdn_cell(s, 0), gdn_cell(s, 1), G.gtape, mask);
    gdn[s].cell ^= 1; gdn[s].pend = 0;
}
void gdn_fold_now(int s) { if (gdn_pend(s)) { gpu_begin(); gdn_fold(s); gpu_wait(gpu_submit()); } }

// The lanes of a forward of T rows, each a session's rows in a run: a verify's (ver), else the row table's. They go to
// the table's header (SplashLaneRows), and a decode step's rows as chains (SplashTreeRow); dtree and dlay write a verify's.
Lane lane[MAXL]; int nlane;
void gdn_reset(void) { memset(gdn, 0, sizeof gdn); memset(kept, 0, sizeof kept); memset(lane, 0, sizeof lane); nlane = 0; }
void lanes_of(int T) {
    const int *r = host(row_table);
    uint32_t *lanes = (uint32_t *)((uint8_t *)r - ROWS_HDR + ROWS_LANE), *tree = (uint32_t *)((uint8_t *)r - ROWS_HDR + ROWS_TREE);
    decoding = DSTEP(T);
    nlane = ver.n; memcpy(lane, ver.lane, sizeof lane);
    for (int t = 0; t < T && !ver.n; t++) {
        const int s = r[2 * t];
        if (!t || s != lane[nlane - 1].s) {
            for (int k = 0; k < nlane; k++) if (lane[k].s == s) fatal("a forward holds session %d's rows apart", s);
            if (nlane == MAXL) fatal("a forward of more than %d sessions", MAXL);
            lane[nlane++] = (Lane){s, t, 0};
        }
        const uint32_t j = (uint32_t)lane[nlane - 1].n++;
        if (!decoding) continue;
        if (j >= QD) fatal("a decode lane of more than %d rows", QD);
        tree[2 * t] = (2u << j) - 1; tree[2 * t + 1] = (j ? j - 1 : 0xffffu) | j << 16;
    }
    for (int k = 0; k < nlane && !ver.cap; k++) lanes[2 * k] = (uint32_t)lane[k].first, lanes[2 * k + 1] = (uint32_t)lane[k].n;
}
// Before a trunk forward: a prompt wants its sessions' whole states, a decode step their pending paths. After it: the
// cells it wrote are current; a decode step's rows are on the tape, their path pending.
void gdn_start(void) { for (int k = 0; k < nlane; k++) if (decoding) gdn_pend(lane[k].s); else gdn_fold(lane[k].s); }
void gdn_end(void) {
    for (int k = 0; k < nlane; k++) {
        struct Gdn *g = &gdn[lane[k].s];
        g->cell ^= 1; g->first = lane[k].first; g->pend = 0;
        if (!decoding) continue;
        g->tape ^= 1;
        if (ver.n) g->tree = 1, g->lane = (uint8_t)k; else g->pend = (2u << (lane[k].n - 1)) - 1;
    }
}

// Splash's mixer weights (its GgufImage: alphaBeta, convolution, headVector) in its row order, where a key head's value
// heads sit adjacent (value head h at the GGUF's (h % 2) 16 + h / 2; the images of the q|k|v|z and beta|alpha rows take
// it by their perm): the convolution weights as bf16 [8192][4] (v channels by head), A as F32 and the dt bias as bf16.
static int source(int h) { return (h % 2) * 16 + h / 2; }
static uint16_t bf16_exact(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    if (u & 0xffff) fatal("a GDN weight is not bf16-exact"); // Splash loads them only when bf16 holds them
    return (uint16_t)(u >> 16);
}
#define CONV(idx) (G.gcw + (uint64_t)(idx) * 8192 * 4 * 2)
#define HEADA(idx) (G.gssa + (uint64_t)(idx) * 32 * 4)
#define HEADB(idx) (G.gdtb + (uint64_t)(idx) * 32 * 2)
void gdn_load(const Layer *L) {
    if (L->cw->ty || L->cw->ne[1] != 8192 || L->ssa->ty || L->dt->ty || L->sn->ty || L->qkvz->ne[1] != 12288 || L->ba->ne[1] != 64)
        fatal("%s: unexpected GDN tensors", L->cw->name);
    const float *cw = data(L->cw), *a = data(L->ssa), *dt = data(L->dt);
    uint16_t *c = host(CONV(L->idx)), *d = host(HEADB(L->idx));
    for (int ch = 0; ch < 8192; ch++) {
        const int m = ch - 4096, from = m < 0 ? ch : 4096 + source(m / 128) * 128 + m % 128;
        for (int k = 0; k < 4; k++) c[ch * 4 + k] = bf16_exact(cw[from * 4 + k]);
    }
    for (int h = 0; h < 32; h++) ((float *)host(HEADA(L->idx)))[h] = a[source(h)], d[h] = bf16_exact(dt[source(h)]);
}

enum { FLAGS = 3 }; // GDN_TILED_HEADS | GDN_SIGMOID_GATE
// A decode step's layer (Splash's GDN::addDecode): the packed rows G.qkvz into G.goh (bf16, the GGUF's tiled head
// order), each lane's pending path folded in first.
static void decode(const Layer *L) {
    const uint64_t idx = (uint64_t)L->idx;
    struct { uint32_t flags, layer; uint64_t conv_layer_bytes, recurrent_layer_bytes, convolution_state_bytes, pending_tape[MAXL], step_tape[MAXL]; uint32_t pending_path[MAXL]; } p =
        {FLAGS, (uint32_t)idx, GC_LAYER, GR_LAYER, (uint64_t)nrec * GC_LAYER, {0}, {0}, {0}};
    uint64_t b[25] = {G.qkvz, CONV(idx), [18] = G.gtape, HEADA(idx), HEADB(idx), ga(L->sn), G.goh, row_table - ROWS_HDR + ROWS_TREE, row_table - ROWS_HDR + ROWS_LANE};
    int most = 0;
    for (int k = 0; k < MAXL; k++) {
        const int l = k < nlane ? k : 0, s = lane[l].s, path = __builtin_popcount(gdn[s].pend);
        b[2 + k] = gdn_cell(s, 0); b[10 + k] = gdn_cell(s, 1);
        if (k >= nlane) continue;
        p.pending_tape[k] = tape(s, 0) + idx * GT_LAYER; p.step_tape[k] = tape(s, 1) + idx * GT_LAYER; p.pending_path[k] = gdn[s].pend;
        if (lane[l].n > most) most = lane[l].n;
        if (path > most) most = path;
    }
    // sixteen simdgroups a threadgroup where each of the 32 value heads' has a core of its own (GDN::decodeSimdgroups,
    // kApple10Gdn), else eight
    const int wide = 32 * nlane <= gpu_cores();
    gpu_run(key("verify_gdn_fused_vh32_f32%s%s", wide ? "_sg16" : "", most > 8 ? "_r16" : ""), b, 25, &p, sizeof p, GRID(32, nlane, 1, wide ? 512 : 256));
}
// A prompt's layer (Splash's GDN::addPrefill) of lane l: the packed rows into G.goh, in runs split at the captured row
// (cap_at; 0: none), whose convolution rows and recurrent state go to the capture slot's cell.
static void prompt(const Layer *L, int l) {
    const int s = lane[l].s, T = lane[l].n, at = cap_at[l], runs = 1 + (at > 0 && at < T);
    const uint64_t conv = (uint64_t)L->idx * GC_LAYER, rec = (uint64_t)nrec * GC_LAYER + (uint64_t)L->idx * GR_LAYER, rows = (uint64_t)lane[l].first;
    const uint64_t from = gdn_cell(s, 0), to = gdn_cell(s, 1), cap = G.cap + (uint64_t)l * capb, packed = G.qkvz + rows * 12544 * 2;
    // the prepared rows: q, k, v, the scan's output, the decay and beta (bf16 but the decay)
    static const int width[6] = {2048 * 2, 2048 * 2, 4096 * 2, 4096 * 2, 32 * 4, 32 * 2};
    uint64_t x[6] = {G.gdp};
    for (int i = 1; i < 6; i++) x[i] = x[i - 1] + (uint64_t)T * width[i - 1];
    const uint64_t out = x[3];
    for (int run = 0, r = 0; run < runs; run++) {
        const uint32_t n = (uint32_t)((run + 1 < runs ? at : T) - r);
        const uint64_t conv_out = (run + 1 < runs ? cap : to) + conv;
        SP("prefill_gdn_prepare_vh32", GRID((int)n * 16, 1, 1, 128), n, packed + (uint64_t)r * 12544 * 2, CONV(L->idx), (run ? cap : from) + conv, conv_out,
           x[0], x[1], x[2], HEADA(L->idx), HEADB(L->idx), x[4], x[5]);
        SP("prefill_gdn_scan_vh32", GRID(32 * 128 / 16, 1, 1, 128), n, x[0], x[1], x[2], x[4], x[5], (run ? to : from) + rec, to + rec, x[3]);
        if (run + 1 < runs) copy(to + rec, cap + rec, GR_LAYER);
        for (int i = 0; i < 6; i++) x[i] += (uint64_t)n * width[i];
        r += (int)n;
    }
    if (at == T) copy(to + rec, cap + rec, GR_LAYER), copy(to + conv, cap + conv, GC_LAYER); // the state after the last row
    const uint32_t flags = FLAGS;
    SP("prefill_gdn_gate_vh32_f32", GRID(T * 32, 1, 1, 128), flags, out, packed, ga(L->sn), G.goh + rows * 4096 * 2);
}
// A recurrent layer on the mix G.mixb into G.brb, through Splash's packed rows (bf16, 12544 a row)
void recurrent(Layer *L, int T) {
    static const int off[2] = {0, 12288};
    proj_fused(2, (Ten *[]){L->qkvz, L->ba}, T, G.mixb, G.qkvz, 12544, off);
    if (decoding) decode(L); else for (int l = 0; l < nlane; l++) prompt(L, l);
    proj('a', L->so, T, G.goh, G.brb, 0, D, 0);
}
