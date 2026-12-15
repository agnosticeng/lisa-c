// lisa-core: the DFlash2 draft: its context, its blocks, the trees they grow and a cycle's walks.
#include "model.h"

// The draft's context: rows r0 .. T - 1 of the current row table, whose hidden rows the last target forward captured,
// projected and normed, then each layer's keys and values into the rows' session rings. The large buffers are those of
// the prompt path's streams (G.u), free between forwards.
void q4_commit(int T, int r0) {
    if (T - r0 > 64) { // a prompt's rows 64 at a time, as the decode tiles take them
        const int g = dgath;
        for (int c = r0; c < T; c += 64) { dgath = g; q4_commit(c + 64 < T ? c + 64 : T, c); }
        return;
    }
    const int n = T - r0;
    const uint64_t x = dgath ? G.xs + (uint64_t)r0 * DCAP * 4 : G.dcap + (uint64_t)r0 * DCAP * 4, h = G.u, hn = G.u + (uint64_t)TM * D * 4, kb = hn + (uint64_t)TM * D * 4, vb = kb + (uint64_t)TM * 256 * 4;
    dgath = 0;
    if (n <= 0) return;
    // up to 64 rows as Splash's draft context (DFlashDraft::addContextCommit, on the draft's decode plans): the captured
    // rows in bf16 on Splash's decode tiles, the normed rows in bf16, and each layer's k|v in one pass, bf16 rows of 512
    RUN("tobf", 0, (n + 15) & ~15, 1, 256, .p = {x, G.dxh}, .i = {DCAP, DCAP, n}); // bf16 rows, as Splash captures them
    sp_proj('f', dfc, n, G.dxh, h, 0, D, 0, 0);
    RUN("drms", 0, n, 1, 128, .p = {h, hn, dhn, [7] = G.dhh}, .f = {deps});
    (void)vb;
    for (int l = 0; l < DL; l++) {
        Ten *kv[2] = {Dl[l].k, Dl[l].v};
        const int ko[2] = {0, 256};
        sp_fused(2, kv, n, G.dhh, kb, 512, ko, 0);
        RUN("dkv", 0, n, 2, 128, .p = {kb, 0, ga(Dl[l].kn), G.dK, G.dV, 0, G.dinv}, .i = {l, r0}, .f = {deps});
    }
}
// The draft block of session s at position p (its anchor, the pending pick tokens[p]): the greedy chain of its DB - 1
// proposals into tokens[p + 1 ..]. The ring holds the context positions before p.
// q4_drafts: the blocks of n sessions (lanes) as one batch of n * DB rows, as Splash's draft step runs its lanes
// (DFlashDraft::addLayers: lanes * draftQueryRows rows), from one vocabulary (wide: the widest any lane needs); lane l's
// candidates, selector rows and scores at l's 7 rows of their buffers.
static int drows_; // the step's rows
static void draft_layers(int nl);
static void draft_head(int nl, int wide, int chain);
static void draft_body(int nl, int wide, int chain) { draft_layers(nl); draft_head(nl, wide, chain); }
void q4_draft(int s, int p, int wide) { rows_seq(DB, s, p); draft_body(1, wide, 1); }
void q4_drafts(int n, const int *s, const int *p, int wide, int ahead) {
    int rs[DR], rp[DR];
    if (n < 1 || n > 8) die("a draft step of %d lanes", n);
    for (int l = 0; l < n; l++) for (int r = 0; r < DB; r++) rs[l * DB + r] = s[l], rp[l * DB + r] = p[l] + r;
    rows(n * DB, rs, rp);
    if (!ahead) draft_layers(n); // else the last cycle's tail ran them (q4_dahead)
    draft_head(n, wide, 0);
}
// chain: the greedy chain too (its tokens and q4_dprob), which only a cycle of the chain path reads
static void dmx(Ten *w, uint64_t xh, int K, uint64_t y, int N) { // a draft projection of its block's bf16 rows (Splash's decode tiles)
    (void)K; sp_proj('f', w, drows_, xh, y, 0, N, 0, 0);
}
// The block's inputs and layers, which read the rows' sessions and positions and the sessions' tokens and rings alone
static void draft_layers(int nl) {
    const int T = nl * DB;
    drows_ = T;
    RUN("dembed", temb->ty, T, 1, 64, .p = {ga(temb), G.tok, G.dh}, .i = {0, rowb(temb)});
    const int I = (int)Dl[0].g->ne[1];
    for (int l = 0; l < DL; l++) {
        DLayer *L = &Dl[l];
        // attention: norm, dynamic weights, convolution, q|k|v, attention, output, convolution with the residual; the
        // projections read their rows in half (Splash's draft runs its block's projections on bf16 rows)
        RUN("drms", 0, T, 1, 128, .p = {G.dh, G.dn, L->in, [7] = G.dnh}, .f = {deps});
        dmx(L->ak, G.dnh, D, G.ddy, 512);
        RUN("dconv", 0, T * D / 256, 1, 256, .p = {G.dn, G.ddy, ga(L->ab), 0, G.dc, G.dch}, .i = {0});
        { Ten *qkv[3] = {L->q, L->k, L->v}; const int qo[3] = {0, 2048, 2304}; sp_fused(3, qkv, T, G.dch, G.dqkv, 2560, qo, 0); } // Splash's qkvProjection: bf16 rows of 2560
        RUN("dqk", 0, T, 18, 128, .p = {G.dq, G.dk, 0, ga(L->qn), ga(L->kn), G.dinv, [7] = G.dqkv}, .f = {deps});
        RUN("dattn", 0, T, 16, 256, .p = {G.dq, G.dk, 0, G.dK, G.dV, G.dat, G.dath, G.dqkv}, .i = {l});
        dmx(L->o, G.dath, D, G.dpo, D);
        RUN("dconv", 0, T * D / 256, 1, 256, .p = {G.dpo, G.ddy, ga(L->ab), G.dh, G.dr}, .i = {1});
        // MLP: norm, dynamic weights, convolution, gate and up, down, convolution with the residual
        RUN("drms", 0, T, 1, 128, .p = {G.dr, G.dn, L->pn, [7] = G.dnh}, .f = {deps});
        dmx(L->mk, G.dnh, D, G.ddy, 512);
        RUN("dconv", 0, T * D / 256, 1, 256, .p = {G.dn, G.ddy, ga(L->mb), 0, G.dc, G.dch}, .i = {0});
        // gate, then up with SiLU of the gate (Splash's draft MLP: gguf_matrix_a, then gguf_matrix_g)
        sp_proj('a', L->g, T, G.dch, G.dmi, 0, I, 0, 0); // the gate in bf16 (G.dmi as bf16 rows)
        sp_proj('g', L->u, T, G.dch, G.dmih, G.dmi, I, 0, 0); // bf16(up) silu(gate)
        dmx(L->d, G.dmih, I, G.dpo, D);
        RUN("dconv", 0, T * D / 256, 1, 256, .p = {G.dpo, G.ddy, ga(L->mb), G.dr, G.dh}, .i = {1});
    }
}
// The block's head and proposals
static void draft_head(int nl, int wide, int chain) {
    const int T = nl * DB;
    drows_ = T;
    // a block's rows 1 .. DB - 1 propose from the tokens below lead and the special ones from Q4_DSPECIAL on (Splash's subsets):
    // the target's head over them, the selector rows, the chain
    const int lead = wide == 2 ? Q4_DSPECIAL : wide ? Q4_DWIDE : Q4_DNARROW; // 2: the whole vocabulary
    RUN("drms", 0, T, 1, 128, .p = {G.dh, G.dn, dfn, [7] = G.dnh}, .f = {deps});
    Ten w = *tout, w2 = *tout; w.ne[1] = lead; w2.ne[1] = NV - Q4_DSPECIAL; w2.ir0 = Q4_DSPECIAL; // whole plane tiles
    // the target's head over the leading and the special rows on Splash's decode tiles (F32 logits), then the selector:
    // the batch's rows from row 1 on (the later lanes' anchor rows among them, which no one reads)
    sp_proj('f', &w, T - 1, G.dnh + D * 2, G.lg, 0, NV, 0, 0);
    sp_proj('f', &w2, T - 1, G.dnh + D * 2, G.lg, 0, NV, lead, 0);
    sp_proj('f', dsp, T - 1, G.dnh + D * 2, G.dsel, 0, 256, 0, 0);
    RUN("dtop16", 0, nl * (DB - 1), 32, 256, .p = {G.lg, G.dci, G.dcv, G.dlse, G.dtop}, .i = {lead + NV - Q4_DSPECIAL, NV, lead, Q4_DSPECIAL - lead});
    RUN("dtop16r", 0, nl * (DB - 1), 1, 32, .p = {G.lg, G.dci, G.dcv, G.dlse, G.dtop}, .i = {lead + NV - Q4_DSPECIAL, NV, lead, Q4_DSPECIAL - lead});
    if (chain) RUN("dchain", 0, 1, 1, 256, .p = {G.dci, G.dcv, G.dsel, ga(dpc), ga(dsc), G.tok, G.dlse, G.dprob});
    // every lane's edges: its selector rows are its block's rows 1 .. 7 of the batch's from row 1 on
    RUN("dedge", 0, 16, 7 * nl, 256, .p = {G.dci, G.dcv, G.dsel, ga(dpc), ga(dsc), G.tok, G.dedg}, .i = {DB});
}
// A DFlash2 cycle, as Splash runs one on the GPU: up to 8 lanes, each a session's draft block and the tree of its
// candidates, all verified in one target forward of at most Q4_VROWS rows. q4_dbegin opens it. q4_dlane, after the
// session's block (q4_draft), adds its lane: the tree of n rows (dtree) from its pending pick tokens[p]. q4_dverify
// runs the forward, which first folds each lane's last kept path into its recurrent states (verify_gdn_fused) and
// otherwise leaves the sessions as they were (a tree's cells lie past its session's). q4_dfinish: each lane's walk
// (dwalk) and the rollback of its PLE history to the kept row, the kept paths' K/V and indexer keys, then each lane's
// kept rows into its draft context; a kept path folds into the states later (gpend). A lane's outcome is
// q4_dcycle_out's once q4_dfinish's submission completes.
static int nforce; // q4_dforce's tokens
static int lkmax; // the longest lane's position, whose tokens dlook scans
void q4_dbegin(void) {
    for (int k = 0; k < GSES; k++) if (gtree[k]) pend_of(k); // the walks rewrite the outcomes they read
    vn = 0; vmax = 0; vT = 0; vcap = 0; lkmax = 0; vrows_ = rows_gpu(0); // filled by dtree
}
// The lanes' trees in one dispatch, a threadgroup a lane (dtree): lane l's n rows from row `first`, its parameters at
// tpar[k] (two sets: a cycle may grow its trees whole before it lays them).
static void dtrees(int k, int n) {
    // the lanes' lookups, for the grown trees or for trees laid with none grown (q4_dlay's keep the grow pass's)
    if (k || !vcap) RUN("dlook", 0, (lkmax + 256) / 256, n, 256, .p = {G.tok, G.tres + (uint64_t)DW_LEN * 4, G.tlk, G.tpar + (uint64_t)k * 32 * 4}, .i = {TRES_L});
    RUN("dtree", 0, n, 1, 128, .p = {G.dci, G.tpar + (uint64_t)k * 32 * 4, G.vlrows, G.dedg, G.tok, vrows_, G.ttr, G.tres + (uint64_t)DW_LEN * 4, G.tcal, G.tlk}, .i = {TCAL, TRES_L, 0, Q4_EOS, Q4_EOT, k});
}
static void dlane_set(int k, int l, int s, int p, int n, int left, int first, const float *cal) {
    int *tp = (int *)host(G.tpar) + (k * 8 + l) * 4;
    tp[0] = n; tp[1] = left; tp[2] = s; tp[3] = first;
    ((int *)host(G.tres))[l * TRES_L + DW_LEN] = p;
    memcpy((float *)host(G.tcal) + l * TCAL, cal, Q4_DCAL * sizeof(float));
    if (p > lkmax) lkmax = p;
}
// A lane's whole tree before its rows are chosen (Splash grows every lane's tree, then draft_verify_rows lays the
// step's rows over the lanes by the trees' estimates): q4_dgrow for each lane l, its tree of up to 16 rows laid at
// rows of its own, then q4_dgrown. q4_dlay then lays the rows each lane takes.
void q4_dgrow(int l, int s, int p, int left, const float *cal) { dlane_set(1, l, s, p, 16, left, l * 16, cal); }
void q4_dgrown(int n) { dtrees(1, n); }
void q4_dlane(int s, int p, int n, int left, const float *cal) {
    if (vn == 8) die("a DFlash2 cycle of more than 8 lanes");
    const int l = vn, first = l ? vlf[l - 1] + vlr[l - 1] : 0;
    if (n > QD) die("a DFlash2 lane of %d rows (%d at most)", n, QD);
    if (first + n > QS) die("a DFlash2 cycle of %d rows (%d at most)", first + n, QS);
    dlane_set(0, l, s, p, n, left, first, cal);
    vls[l] = s; vlf[l] = first; vlr[l] = n; vla[l] = p; vn++;
    if (p + n - 1 > vmax) vmax = p + n - 1;
    vT = first + n;
}
// After q4_dgrown, in its submission: the step's T rows over the lanes by their trees' estimates, at most cap each,
// and the trees laid there. The forward needs the cap alone; q4_drows then gives the host each lane's rows.
void q4_dlay(int n, const int *s, const int *p, int T, int cap) {
    if (T > QS) die("a DFlash2 cycle of %d rows (%d at most)", T, QS);
    vn = n; vT = T; vcap = cap;
    for (int l = 0; l < n; l++) { vls[l] = s[l]; vla[l] = p[l]; vlf[l] = 0; vlr[l] = cap; if (p[l] + cap - 1 > vmax) vmax = p[l] + cap - 1; }
    RUN("dlay", 0, 1, 1, 32, .p = {G.tpar, G.ttr, vrows_, G.tres + (uint64_t)DW_LEN * 4}, .i = {n, T, cap, TRES_L});
    dtrees(0, n);
}
// Each lane's rows, before q4_dfinish and once q4_dlay's submission completes; returns their sum
int q4_drows(int *rows) {
    const int *tp = host(G.tpar);
    int sum = 0;
    for (int l = 0; l < vn; l++) { rows[l] = vlr[l] = tp[l * 4]; vlf[l] = tp[l * 4 + 3]; glf[vls[l]] = vlf[l]; sum += rows[l]; }
    return sum;
}
// The lanes' trees, which fill the verify's row table: in a submission before the verify's, whose host work at its
// submission reads what they wrote.
void q4_dlaid(void) { dtrees(0, vn); }
void q4_dverify(int laid) {
    const int T = vT;
    rows_use(vrows_, vmax);
    ple_after = laid;
    q4_verifying = 1; q4_tree = 1; q4_dchild = 1; q4_forward(T, 3); q4_dchild = 0; q4_verifying = 0; q4_tree = 0;
    ple_after = -1;
}
// The next cycle's draft layers for the lanes of the cycle q4_dfinish just closed, each from the pending pick and the
// position its walk leaves (Splash's encodeDraftAhead, a decode cycle's tail): in a submission after the cycle's, the
// GPU runs them while the host takes the cycle's results and plans the next, whose q4_drafts then skips its layers.
static int an, amax; static uint64_t arows;
void q4_dahead(void) { rows_use(arows, amax); draft_layers(an); }
// The kept rows of a cycle's n lanes into their draft contexts, as Splash's DFlashDraft::addContextCommit: the step's T
// rows projected together, whichever lane holds them (64 at a time, the decode tiles' most), then one dispatch a layer
// (dkvp) that takes each lane's kept rows out of them by its path's mask.
static void draft_commit(int T, int n, int cap) {
    const uint64_t h = G.u, hn = h + (uint64_t)QS * D * 4, kb = hn + (uint64_t)QS * D * 4, kl = (uint64_t)QS * 512 * 2;
    for (int c = 0; c < T; c += 64) {
        const int m = T - c < 64 ? T - c : 64;
        RUN("tobf", 0, (m + 15) & ~15, 1, 256, .p = {G.dcap + (uint64_t)c * DCAP * 4, G.dxh}, .i = {DCAP, DCAP, m});
        sp_proj('f', dfc, m, G.dxh, h, 0, D, 0, 0);
        RUN("drms", 0, m, 1, 128, .p = {h, hn, dhn, [7] = G.dhh}, .f = {deps});
        for (int l = 0; l < DL; l++) {
            Ten *kv[2] = {Dl[l].k, Dl[l].v};
            const int ko[2] = {0, 256};
            sp_fused(2, kv, m, G.dhh, kb + l * kl + (uint64_t)c * 512 * 2, 512, ko, 0);
        }
    }
    rows_use(arows, amax); // each lane's session and the position after its kept rows
    for (int l = 0; l < DL; l++)
        RUN("dkvp", 0, cap * 2, n, 128, .p = {kb + l * kl, 0, ga(Dl[l].kn), G.dK, G.dV, G.tres + (uint64_t)8 * TRES_L * 4, G.dinv, vrows_ - ROWS_HDR + ROWS_LANE}, .i = {l, DB}, .f = {deps});
}
void q4_dfinish(void) {
    const int n = vn, T = vT;
    int cap = 0;
    for (int l = 0; l < n; l++) if (vlr[l] > cap) cap = vlr[l];
    vn = 0;
    // the next blocks' rows, which the walks write: each lane's DB rows from its new pending pick (q4_dahead)
    an = n; amax = 0; arows = rows_gpu(0);
    for (int l = 0; l < n; l++) if (vla[l] + vlr[l] + DB > amax) amax = vla[l] + vlr[l] + DB;
    RUN("dwalk", 0, n, 1, 32, .p = {G.ttr, G.vout, G.tok, G.tres, G.tmv, G.tid, arows, G.tpar, G.tlab, G.tforce}, .i = {0, 0, Q4_EOS, Q4_EOT, DB, 0, nforce});
    RUN("ple_commit", 0, 32, n, 256, .p = {G.pn, G.ph, G.tid, G.tpar, G.tres}); // the PLE history (the kept path pends: gpend)
    kv_commit(0, G.tres + (uint64_t)8 * TRES_L * 4); // the kept paths' K/V and indexer keys (Splash's encodeVerifyCommit)
    draft_commit(T, n, cap);
}
// The rows ids[0 .. n) of the last forward, kept, into the draft's context: row r of the current row table is that
// forward's row ids[r] (an MTP verify's accepted rows, when sessions too many for a cycle's lanes decode with a draft
// loaded). The GPU idle of every earlier use of the ids.
void q4_dkeep_rows(int n, const int *ids) {
    if (!q4_dflash || n <= 0) return;
    memcpy(host(G.mid), ids, (size_t)n * sizeof(int));
    RUN("rowcopy", 0, n, 1, 256, .p = {G.dcap, G.xs, G.mid}, .i = {DCAP});
    dgath = 1; q4_commit(n, 0);
}
const int *q4_dcycle_out(int lane) { return (const int *)host(G.tres) + lane * TRES_L; }
const int *q4_dcycle_rows(int lane) { return (const int *)host(G.tid) + lane * 16; }
const int *q4_dcycle_labels(int lane) { return (const int *)host(G.tlab) + lane * TLAB_L; }
// A check: the last draft block's lattice (candidates [7][16], their logits, the dedge scores [7][16][16]).
void q4_dlattice(const int **cand, const float **logit, const float **edge) { *cand = host(G.dci); *logit = host(G.dcv); *edge = host(G.dedg); }
void q4_dforce(const int *ids, int n) { nforce = n < q4_ctx ? n : q4_ctx; memcpy(host(G.tforce), ids, sizeof(int) * nforce); }
const float *q4_dprob(void) { return host(G.dprob); }
