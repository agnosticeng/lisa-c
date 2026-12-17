// lisa-text: the DFlash2 draft: its context, its blocks, the trees they grow and a cycle's walks.
#include "model.h"

// The context (Splash's DFlashDraft::addContextCommit): n captured hidden rows at x, at most 64, projected and normed,
// then each layer's keys and values, as bf16 rows of 512 from row `at` of its part of G.dckv.
#define CONTEXT_KV(l, at) (G.dckv + ((uint64_t)(l) * QS + (at)) * 512 * 2)
static void context(uint64_t x, int n, int at) {
    static const int off[2] = {0, 256};
    RUN("tobf", (n + 15) & ~15, 1, 256, .p = {x, G.dxh}, .i = {DCAP, DCAP, n});
    proj('f', Dw.fc, n, G.dxh, G.dcx, 0, D, 0);
    RUN("drms", n, 1, 128, .p = {G.dcx, G.dcn, ga(Dw.hidden_norm), [7] = G.dhh}, .f = {deps});
    for (int l = 0; l < DL; l++) proj_fused(2, (Ten *[]){Dl[l].k, Dl[l].v}, n, G.dhh, CONTEXT_KV(l, at), 512, off);
}
// Rows r0 to T - 1 of the current row table, captured at x, into their sessions' rings
static void commit(uint64_t x, int T, int r0) {
    for (int c = r0; c < T; c += 64) {
        const int n = T - c < 64 ? T - c : 64;
        context(x + (uint64_t)c * DCAP * 4, n, 0);
        for (int l = 0; l < DL; l++) RUN("dkv", n, 2, 128, .p = {CONTEXT_KV(l, 0), 0, ga(Dl[l].kn), G.dK, G.dV, 0, G.dinv}, .i = {l, c}, .f = {deps});
    }
}
void q4_commit(int T, int r0) { commit(G.dcap, T, r0); }
void q4_dkeep_rows(int n, const int *ids) {
    if (!q4_dflash || n <= 0) return;
    memcpy(host(G.mid), ids, (size_t)n * sizeof(int));
    RUN("rowcopy", n, 1, 256, .p = {G.dcap, G.xs, G.mid}, .i = {DCAP});
    commit(G.xs, n, 0);
}

// The blocks' inputs and layers (DFlashDraft::addLayers), the lanes' in one batch of T rows: they read the rows'
// sessions and positions, and the sessions' tokens and rings. Projections take bf16 rows.
static void layers(int T) {
    static const int off[3] = {0, 2048, 2304};
    RUN(key("dembed %d", W.temb->ty), T, 1, 64, .p = {ga(W.temb), G.tok, G.dh}, .i = {0, rowb(W.temb)});
    for (int l = 0; l < DL; l++) {
        const DLayer *L = &Dl[l];
        const uint64_t residual[3] = {G.dh, G.dr, G.dh}; // the block's rows, after the attention, after the MLP
        for (int mlp = 0; mlp < 2; mlp++) { // norm, dynamic weights, convolution; the layer's half; convolution with the residual
            const uint64_t base = ga(mlp ? L->mb : L->ab);
            RUN("drms", T, 1, 128, .p = {residual[mlp], G.dn, ga(mlp ? L->pn : L->in), [7] = G.dnh}, .f = {deps});
            proj('f', mlp ? L->mk : L->ak, T, G.dnh, G.ddy, 0, 512, 0);
            RUN("dconv", T * D / 256, 1, 256, .p = {G.dn, G.ddy, base, 0, G.dc, G.dch}, .i = {0});
            if (mlp) { // the gate, then up by its SiLU (gguf_matrix_a, then gguf_matrix_g)
                proj('a', L->g, T, G.dch, G.dmi, 0, dffn, 0);
                proj('g', L->u, T, G.dch, G.dmih, G.dmi, dffn, 0);
            } else {
                proj_fused(3, (Ten *[]){L->q, L->k, L->v}, T, G.dch, G.dqkv, 2560, off);
                RUN("dqk", T, 18, 128, .p = {G.dq, G.dk, 0, ga(L->qn), ga(L->kn), G.dinv, [7] = G.dqkv}, .f = {deps});
                RUN("dattn", T, 16, 256, .p = {G.dq, G.dk, 0, G.dK, G.dV, G.dat, G.dath, G.dqkv}, .i = {l});
            }
            proj('f', mlp ? L->d : L->o, T, mlp ? G.dmih : G.dath, G.dpo, 0, D, 0);
            RUN("dconv", T * D / 256, 1, 256, .p = {G.dpo, G.ddy, base, residual[mlp], residual[mlp + 1]}, .i = {1});
        }
    }
}
// The blocks' heads: rows 1 to DB - 1 propose from the tokens below lead and the special ones (Splash's subsets), by
// the target's head over them and the selector's rows; the rows' candidates and, between two rows', their edges.
static void proposals(int T, int wide) {
    const int lead = wide == 2 ? Q4_DSPECIAL : wide ? Q4_DWIDE : Q4_DNARROW, special = NV - Q4_DSPECIAL, n = T / DB, rows = n * (DB - 1);
    const uint64_t x = G.dnh + D * 2; // from row 1 on: the later lanes' anchor rows among them, which no one reads
    Ten first = *W.tout, last = *W.tout;
    first.ne[1] = lead; last.ne[1] = special; last.ir0 = Q4_DSPECIAL;
    RUN("drms", T, 1, 128, .p = {G.dh, G.dn, ga(Dw.norm), [7] = G.dnh}, .f = {deps});
    proj('f', &first, T - 1, x, G.lg, 0, NV, 0);
    proj('f', &last, T - 1, x, G.lg, 0, NV, lead);
    proj('f', Dw.sel, T - 1, x, G.dsel, 0, 256, 0);
    const A top = {.p = {G.lg, G.dci, G.dcv, G.dlse, G.dtop}, .i = {lead + special, NV, lead, Q4_DSPECIAL - lead}};
    run("dtop16", top, GRID(rows, 32, 1, 256));
    run("dtop16r", top, GRID(rows, 1, 1, 32));
    RUN("dedge", 16, rows, 256, .p = {G.dci, G.dcv, G.dsel, ga(Dw.pred), ga(Dw.succ), G.tok, G.dedg}, .i = {DB});
}
void q4_drafts(int n, const int *s, const int *p, int wide, int ahead) {
    int rs[DR], rp[DR];
    if (n < 1 || n > MAXL) fatal("a draft step of %d lanes", n);
    for (int r = 0; r < n * DB; r++) rs[r] = s[r / DB], rp[r] = p[r / DB] + r % DB;
    rows(n * DB, rs, rp);
    if (!ahead) layers(n * DB);
    proposals(n * DB, wide);
}

// A cycle, as Splash runs one on the GPU: up to MAXL lanes, each a session's draft block and the tree of its
// candidates, all verified in one target forward, which first folds each lane's last kept path into its recurrent
// states and otherwise leaves the sessions as they were (a tree's cells lie past its session's). Then each lane's walk
// and the commits of its kept path: the PLE history, the K/V and indexer keys, the draft's context; the path folds into
// the recurrent states later (gdn_pend).
struct Verify ver;
static int forced, longest; // q4_dforce's tokens; the longest lane's position, whose tokens dlook scans
void dflash_reset(void) { memset(&ver, 0, sizeof ver); forced = longest = 0; }
#define PARAMS(k) (G.tpar + (uint64_t)(k) * MAXL * 16) // the lanes' parameters: to verify, and to grow their trees whole before
#define POSITIONS (G.tres + DW_LEN * 4) // the lanes' positions, at their outcomes'
#define PATHS (G.tres + MAXL * TRES_L * 4) // their kept rows' masks
void q4_dbegin(void) {
    for (int s = 0; s < GSES; s++) gdn_pend(s); // the walks rewrite the outcomes a tree's path is read from
    ver = (struct Verify){.rows = rows_next()}; longest = 0; // dtree fills the rows
}
static void trees(int k, int n) { // the lanes' in one dispatch, a threadgroup a lane; their lookups first, but for trees grown before
    if (k || !ver.cap) RUN("dlook", (longest + 256) / 256, n, 256, .p = {G.tok, POSITIONS, G.tlk, PARAMS(k)}, .i = {TRES_L});
    RUN("dtree", n, 1, 128, .p = {G.dci, PARAMS(k), G.vlrows, G.dedg, G.tok, ver.rows, G.ttr, POSITIONS, G.tcal, G.tlk}, .i = {TCAL, TRES_L, 0, Q4_EOS, Q4_EOT, k});
}
static void tree_set(int k, int l, int s, int p, int n, int left, int first, const float *cal) {
    const int par[4] = {n, left, s, first};
    memcpy((int *)host(PARAMS(k)) + l * 4, par, sizeof par);
    ((int *)host(POSITIONS))[l * TRES_L] = p;
    memcpy((float *)host(G.tcal) + l * TCAL, cal, Q4_DCAL * sizeof(float));
    if (p > longest) longest = p;
}
void q4_dgrow(int l, int s, int p, int left, const float *cal) { tree_set(1, l, s, p, QD, left, l * QD, cal); }
void q4_dgrown(int n) { trees(1, n); }
void q4_dlane(int s, int p, int n, int left, const float *cal) {
    const int l = ver.n++;
    if (l == MAXL || n > QD || ver.T + n > QS) fatal("a DFlash2 cycle past %d lanes of %d rows, %d in all", MAXL, QD, QS);
    tree_set(0, l, s, p, n, left, ver.T, cal);
    ver.lane[l] = (Lane){s, ver.T, n}; ver.anchor[l] = p; ver.T += n;
}
void q4_dlay(int n, const int *s, const int *p, int T, int cap) {
    if (T > QS) fatal("a DFlash2 cycle of %d rows (%d at most)", T, QS);
    ver.n = n; ver.T = T; ver.cap = cap;
    for (int l = 0; l < n; l++) ver.lane[l] = (Lane){s[l], 0, cap}, ver.anchor[l] = p[l];
    RUN("dlay", 1, 1, 32, .p = {G.tpar, G.ttr, ver.rows, POSITIONS}, .i = {n, T, cap, TRES_L});
    trees(0, n);
}
int q4_drows(int *rows) {
    const int *par = host(G.tpar);
    int sum = 0;
    for (int l = 0; l < ver.n; l++, par += 4) sum += rows[l] = ver.lane[l].n = par[0], gdn[ver.lane[l].s].first = ver.lane[l].first = par[3];
    return sum;
}
void q4_dlaid(void) { trees(0, ver.n); }
void q4_dverify(int laid) {
    row_table = ver.rows;
    ple_after = laid; q4_tree = 1; q4_verify(ver.T); q4_tree = 0; ple_after = -1;
}
// The next cycle's blocks for the same lanes, from the pending picks and positions their walks leave (Splash's
// encodeDraftAhead, a decode cycle's tail): the GPU runs their layers while the host plans the cycle.
static struct { int n; uint64_t rows; } ahead;
void q4_dahead(void) { row_table = ahead.rows; layers(ahead.n * DB); }
void q4_dfinish(void) {
    const int n = ver.n, T = ver.T;
    int most = 0;
    for (int l = 0; l < n; l++) if (ver.lane[l].n > most) most = ver.lane[l].n;
    ver.n = ver.cap = 0; // the forwards after it write their lanes themselves
    ahead.n = n; ahead.rows = rows_next(); // the walks write them
    RUN("dwalk", n, 1, 32, .p = {G.ttr, G.vout, G.tok, G.tres, G.tmv, G.tid, ahead.rows, G.tpar, G.tlab, G.tforce}, .i = {0, 0, Q4_EOS, Q4_EOT, DB, 0, forced});
    RUN("ple_commit", 32, n, 256, .p = {G.pn, G.ph, G.tid, G.tpar, G.tres});
    kv_commit(0, PATHS);
    // the draft's context: the forward's rows projected whichever lane holds them, then one dispatch a layer takes each
    // lane's kept rows out of them
    for (int c = 0; c < T; c += 64) context(G.dcap + (uint64_t)c * DCAP * 4, T - c < 64 ? T - c : 64, c);
    row_table = ahead.rows;
    for (int l = 0; l < DL; l++)
        RUN("dkvp", most * 2, n, 128, .p = {CONTEXT_KV(l, 0), 0, ga(Dl[l].kn), G.dK, G.dV, PATHS, G.dinv, ver.rows - ROWS_HDR + ROWS_LANE}, .i = {l, DB}, .f = {deps});
}
const int *q4_dcycle_out(int lane) { return (const int *)host(G.tres) + lane * TRES_L; }
const int *q4_dcycle_rows(int lane) { return (const int *)host(G.tid) + lane * 16; }
const int *q4_dcycle_labels(int lane) { return (const int *)host(G.tlab) + lane * TLAB_L; }
void q4_dforce(const int *ids, int n) { forced = n < sess_ctx ? n : sess_ctx; memcpy(host(G.tforce), ids, sizeof(int) * forced); }
