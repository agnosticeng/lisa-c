// lisa-core: the recurrent layers (GDN) and the forward's lanes.
#include "model.h"

// Splash's GDN state (ops::GDN, kernels/abi/GDN.h). A session holds two state cells, each every recurrent layer's
// convolution rows (bf16, 3 x 8192 a layer) and then every layer's recurrent state (F32, 32 x 128 x 128 a layer): a
// forward reads its current cell (gph) and writes the other. A decode step leaves its rows on the session's tape (two
// slots, gtp the last step's) and folds the path the last step kept (gpend, a row mask, 0 none) into its state first;
// a prompt forward, a snapshot or a copy wants the whole state, which gdn_fold makes (verify_gdn_fold_exact).
uint64_t gcell; // a cell's bytes
uint8_t gph[GSES], gtp[GSES], gtree[GSES]; uint32_t gpend[GSES]; int glf[GSES];
int nlane, lane_s[8], lane_f[8], lane_n[8]; // the decode forward's lanes: session, first row, rows
// A DFlash2 cycle's lanes (q4_dlane): each a session's verify tree, its first row of the forward, its rows and its
// anchor's position; dtree fills their rows of the row table and their tree rows. glane: the lane of a session's last
// tree, whose outcome its walk left (G.tres, G.tid by lane)
int vn, vls[8], vlf[8], vlr[8], vla[8]; uint64_t vrows_; int vmax, vT;
// vcap: the lanes' rows are the device's to lay (q4_dlay), at most vcap each; 0: the host's
int vcap;
uint8_t glane[GSES];
// A session's pending path; a verify tree's is the path its walk kept (dwalk's, read once its submission completed).
uint32_t pend_of(int s) {
    if (gtree[s]) {
        const int *o = (const int *)host(G.tres) + glane[s] * TRES_L, *id = (const int *)host(G.tid) + glane[s] * 16;
        uint32_t m = 0;
        for (int d = 0; d < o[DW_KEPT]; d++) m |= 1u << id[d];
        gpend[s] = m; gtree[s] = 0;
    }
    return gpend[s];
}
uint64_t gcell_at(int s, int which) { return G.gst + (uint64_t)s * sess_stride + (uint64_t)which * gcell; }
static uint64_t gtape_at(int s, int slot) { return (uint64_t)s * sess_stride + (uint64_t)slot * nrec * GT_LAYER; } // from G.gtape
static struct { uint8_t ph[GSES], tp[GSES], tree[GSES], kp[GSES][2]; uint32_t pend[GSES]; int lf[GSES]; } ghold;
uint8_t kpar[GSES][2]; // which copy of a session's pending indexer keys is current: the trunk's layers', the MTP block's (kv_*)
void q4_hold(void) { memcpy(ghold.kp, kpar, sizeof kpar); memcpy(ghold.ph, gph, GSES); memcpy(ghold.tp, gtp, GSES); memcpy(ghold.tree, gtree, GSES); memcpy(ghold.pend, gpend, sizeof gpend); memcpy(ghold.lf, glf, sizeof glf); }
void q4_unhold(void) { memcpy(kpar, ghold.kp, sizeof kpar); memcpy(gph, ghold.ph, GSES); memcpy(gtp, ghold.tp, GSES); memcpy(gtree, ghold.tree, GSES); memcpy(gpend, ghold.pend, sizeof gpend); memcpy(glf, ghold.lf, sizeof glf); }
// The whole state of session s in its current cell: its pending path folded into the cell the last step wrote, into
// the other cell (Splash's GDN::addFold, exact).
typedef struct { uint64_t conv_layer_bytes, recurrent_layer_bytes, convolution_state_bytes, codes_layer_bytes, step_tape; uint32_t rows, padding; } GdnFoldParams;
void gdn_fold(int s) {
    const uint32_t m = pend_of(s);
    if (!m) return;
    static int slot;
    const uint64_t mk = G.gmask + (uint64_t)(slot++ & 63) * 4;
    *(uint32_t *)host(mk) = m;
    const GdnFoldParams p = {GC_LAYER, GR_LAYER, (uint64_t)nrec * GC_LAYER, GR_LAYER, gtape_at(s, gtp[s]), (uint32_t)__builtin_popcount(m), 0};
    const uint64_t b[4] = {gcell_at(s, gph[s]), gcell_at(s, gph[s] ^ 1), G.gtape, mk};
    gpu_sp("verify_gdn_fold_exact_vh32", 0, 0, b, 4, &p, sizeof p, 4, 32, nrec, 1, 256, 0);
    gph[s] ^= 1; gpend[s] = 0;
}
void gdn_fold_now(int s) { if (pend_of(s)) { gpu_begin(); gdn_fold(s); gpu_wait(gpu_submit()); } }
// The lanes of a decode forward of T rows (at most 8, each a session's rows in a run) in the row table's header:
// SplashLaneRows at byte 288, and (but for a verify tree's, which dtree writes) each lane's rows as a chain of
// SplashTreeRow at byte 384.
void gdn_lanes(int T, int fold) {
    uint8_t *h = (uint8_t *)host(rows_addr()) - ROWS_HDR;
    nlane = 0;
    if (vn) { for (int k = 0; k < vn; k++) lane_s[k] = vls[k], lane_f[k] = vlf[k], lane_n[k] = vlr[k]; nlane = vn; }
    else {
        const int *r = host(rows_addr());
        for (int t = 0; t < T; t++) {
            if (!t || r[2 * t] != r[2 * t - 2]) {
                for (int k = 0; k < nlane; k++) if (lane_s[k] == r[2 * t]) die("a decode forward holds session %d's rows apart", r[2 * t]);
                if (nlane == 8) die("a decode forward of more than 8 sessions");
                lane_s[nlane] = r[2 * t]; lane_f[nlane] = t; lane_n[nlane++] = 0;
            }
            lane_n[nlane - 1]++;
        }
        uint32_t *tr = (uint32_t *)(h + ROWS_TREE);
        for (int k = 0; k < nlane; k++)
            for (int j = 0; j < lane_n[k]; j++) {
                const int t = lane_f[k] + j;
                tr[2 * t] = (2u << j) - 1; tr[2 * t + 1] = (j ? (uint32_t)(j - 1) : 0xffffu) | (uint32_t)j << 16;
            }
    }
    uint32_t *lr = (uint32_t *)(h + ROWS_LANE);
    for (int k = 0; k < nlane; k++) {
        if (lane_n[k] > 16) die("a decode lane of %d rows", lane_n[k]);
        if (!vn || !vcap) lr[2 * k] = (uint32_t)lane_f[k], lr[2 * k + 1] = (uint32_t)lane_n[k]; // else dlay writes them
        if (fold) pend_of(lane_s[k]);
    }
}
// A decode step's GDN layer (Splash's GDN::addDecode): the packed rows G.qkvz into G.goh (bf16, the GGUF's tiled head
// order), each lane's pending path folded in first.
typedef struct { uint32_t flags, layer; uint64_t conv_layer_bytes, recurrent_layer_bytes, convolution_state_bytes, pending_tape[8], step_tape[8]; uint32_t pending_path[8]; } GdnDecodeParams;
void gdn_decode(int idx, uint64_t norm) {
    GdnDecodeParams p = {3, (uint32_t)idx, GC_LAYER, GR_LAYER, (uint64_t)nrec * GC_LAYER, {0}, {0}, {0}}; // GDN_TILED_HEADS | GDN_SIGMOID_GATE
    uint64_t b[25] = {G.qkvz, G.gcw + (uint64_t)idx * 8192 * 4 * 2};
    int most = 0;
    for (int k = 0; k < 8; k++) {
        const int s = lane_s[k < nlane ? k : 0];
        b[2 + k] = gcell_at(s, gph[s]); b[10 + k] = gcell_at(s, gph[s] ^ 1);
        if (k >= nlane) continue;
        p.pending_tape[k] = gtape_at(s, gtp[s]) + (uint64_t)idx * GT_LAYER;
        p.step_tape[k] = gtape_at(s, gtp[s] ^ 1) + (uint64_t)idx * GT_LAYER;
        p.pending_path[k] = gpend[s];
        const int pc = __builtin_popcount(gpend[s]);
        if (lane_n[k] > most) most = lane_n[k];
        if (pc > most) most = pc;
    }
    b[18] = G.gtape; b[19] = G.gssa + (uint64_t)idx * 32 * 4; b[20] = G.gdtb + (uint64_t)idx * 32 * 2; b[21] = norm; b[22] = G.goh;
    b[23] = rows_addr() - ROWS_HDR + ROWS_TREE; b[24] = rows_addr() - ROWS_HDR + ROWS_LANE;
    // sixteen simdgroups a threadgroup where each of the 32 value heads' has a core of its own (GDN::decodeSimdgroups,
    // kApple10Gdn), else eight
    const int sg16 = 32 * nlane <= (gpu_cores() ? gpu_cores() : 40);
    char fn[48]; snprintf(fn, sizeof fn, "verify_gdn_fused_vh32_f32%s%s", sg16 ? "_sg16" : "", most > 8 ? "_r16" : "");
    gpu_sp(fn, 0, 0, b, 25, &p, sizeof p, 25, 32, nlane, 1, sg16 ? 512 : 256, 0);
}
// A prompt's GDN layer (Splash's GDN::addPrefill) of session s: the packed rows G.qkvz into G.goh, in runs split at
// the captured row (at; 0: none), whose convolution rows and recurrent state go to cap's cell. f: its first row in the forward.
void gdn_prefill(int s, int idx, uint64_t norm, int f, int T, int at, uint64_t cap) {
    const uint64_t qkvz = G.qkvz + (uint64_t)f * 12544 * 2, q = G.gdp, k = q + (uint64_t)T * 2048 * 2, v = k + (uint64_t)T * 2048 * 2, rr = v + (uint64_t)T * 4096 * 2;
    const uint64_t dec = rr + (uint64_t)T * 4096 * 2, beta = dec + (uint64_t)T * 32 * 4;
    const uint64_t cur = gcell_at(s, gph[s]), nxt = gcell_at(s, gph[s] ^ 1), cs = (uint64_t)nrec * GC_LAYER;
    const uint64_t ccap = cap + (uint64_t)idx * GC_LAYER, rcap = cap + cs + (uint64_t)idx * GR_LAYER;
    uint64_t conv = cur + (uint64_t)idx * GC_LAYER, rec = cur + cs + (uint64_t)idx * GR_LAYER;
    const uint64_t rec_out = nxt + cs + (uint64_t)idx * GR_LAYER;
    const int split = at > 0 && at < T;
    for (int run = 0, b0 = 0; run <= split; run++) {
        const int e = run < split ? at : T;
        const uint32_t n = (uint32_t)(e - b0);
        const uint64_t conv_out = run < split ? ccap : nxt + (uint64_t)idx * GC_LAYER;
        const uint64_t bq = q + (uint64_t)b0 * 2048 * 2, bk = k + (uint64_t)b0 * 2048 * 2, bv = v + (uint64_t)b0 * 4096 * 2;
        const uint64_t bd = dec + (uint64_t)b0 * 32 * 4, bb = beta + (uint64_t)b0 * 32 * 2;
        const uint64_t pb[11] = {qkvz + (uint64_t)b0 * 12544 * 2, G.gcw + (uint64_t)idx * 8192 * 4 * 2, conv, conv_out, bq, bk, bv,
                                 G.gssa + (uint64_t)idx * 32 * 4, G.gdtb + (uint64_t)idx * 32 * 2, bd, bb};
        gpu_sp("prefill_gdn_prepare_vh32", 0, 0, pb, 11, &n, 4, 11, (int)n * 16, 1, 1, 128, 0);
        const uint64_t sb[8] = {bq, bk, bv, bd, bb, rec, rec_out, rr + (uint64_t)b0 * 4096 * 2};
        gpu_sp("prefill_gdn_scan_vh32", 0, 0, sb, 8, &n, 4, 8, 32 * 128 / 16, 1, 1, 128, 0);
        if (run < split) RUN("wcopy", 0, (GR_LAYER / 16 + 255) / 256, 1, 256, .p = {rec_out, rcap}, .i = {GR_LAYER / 16});
        conv = conv_out; rec = rec_out; b0 = e;
    }
    if (at == T) { // the state after the last row: the next cell's
        RUN("wcopy", 0, (GR_LAYER / 16 + 255) / 256, 1, 256, .p = {rec_out, rcap}, .i = {GR_LAYER / 16});
        RUN("wcopy", 0, (GC_LAYER / 16 + 255) / 256, 1, 256, .p = {nxt + (uint64_t)idx * GC_LAYER, ccap}, .i = {GC_LAYER / 16});
    }
    const uint32_t flags = 3;
    const uint64_t gb[4] = {rr, qkvz, norm, G.goh + (uint64_t)f * 4096 * 2};
    gpu_sp("prefill_gdn_gate_vh32_f32", 0, 0, gb, 4, &flags, 4, 4, T * 32, 1, 1, 128, 0);
}
