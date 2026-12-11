// lisa-core: Qwen 4 graph, loading and sessions.
#include "qwen4.h"
#include "../../tokenizer/tokenizer.h"
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <dispatch/dispatch.h>

enum { D = 2048, NL = 40, NV = 248320, TM = Q4_ROWS }; // width, trunk blocks, vocabulary, rows per forward
// MTP drafts pick among the first NVD tokens only: half the head's weights. The byte-level BPE ids are in merge order, so
// these are the common ones (99.97% of English and code tokens, all common CJK); the target verifies every draft anyway.
enum { NVD = 131072 };
enum { SNAP = 32 * 16384 + 3 * 12288 };
enum { QD = Q4_VROWS };                                  // rows of a decode forward (more: the prompt path)              // recurrent state of one layer
typedef struct {
    Ten *an, *adi, *au, *fn, *fdi, *fu, *qkvz, *ba, *cw, *dt, *ssa, *sn, *so, *q, *k, *v, *o, *qn, *kn;
    Ten *gi, *gsi, *ge, *ue, *de, *gs, *us, *ds, *ixq, *ixk, *ixqn, *ixkn;
    int rec, idx; // recurrent block, index among its kind
    uint64_t gib; // the router and the shared gate as BF16 rows, when exact (0 if not)
} Layer;
static Layer Ls[NL + 1];
static Ten *meh, *menorm, *mhnorm, *mhn, *mhd, *mhu; // MTP block (blk.40)
static Ten *temb, *tout, *hn, *hd, *hu, *pk, *pv, *pnk, *pnq, *pnc, *pcw, *ptab;
static float eps, rbase;
static int nrec;
int q4_ctx, q4_verifying, q4_kv = 8, q4_dflash, q4_tree;
// DFlash2 draft (q4_load with a draft): DL layers on a block of DB rows (the anchor and DB - 1 mask rows) that read the
// target's hidden rows of DL layers (dtl: the mixer input of the layer after each), kept per session for the last
// DRING positions as each layer's keys and values (the ring).
enum { DL = 5, DB = 8, DRING = 2048, DCAP = DL * D };
typedef struct { Ten *ak, *q, *k, *v, *o, *mk, *g, *u, *d, *ab, *mb, *qn, *kn; uint64_t in, pn; } DLayer; // in, pn: F32 norms
static DLayer Dl[DL];
static Ten *dfc, *dhnw, *dfnw, *dinw[DL], *dpnw[DL], *dsp, *dpc, *dsc; // context projection, norms, selector
static uint64_t dhn, dfn; static int dtl[DL], dslot; static float deps, dbase; // dslot: the draft's weight file
static int kv_bytes(void) { return q4_kv == 16 ? 1024 : q4_kv == 8 ? 544 : 288; } // one cell of K or V
// Scratch (G.u .. G.score) and session 0's buffers (G.tok ..); session s is at + s * sess_stride.
static struct {
    uint64_t snap, psnap, vout, cat, mres, u, o2, xs, gb, ub, pos, tb, res, xn, li, mix, qkvz, ba, kb, vb, go, qr, rl, sg, ids, wts,
        act, ash, ye, ysh, mixh, xnh, goh, lih, acth, ashh, pe, pkey, pval, pkn, pqn, pg, pn, lg, hc, ixr, ixq, score, sel, qh, alist, hrow[2], hids, rinv, rinvp, gdp, smp, pkv, pki;
    uint64_t ixn, gkv, gft, dhh, dxh, dh, dn, ddy, dc, dq, dk, dv, dat, dpo, dr, dmi, dnh, dch, dath, dmih, dsel, dci, dcv, dlse, dtop, dprob, dcap, dedg, ixs, tmv, tid, ttr, tres, tq, tba, gpt, apart, hpart, ind, psrc; // the draft's (q4_draft, q4_commit, q4_dverify, q4_dfinish)
    uint64_t tok, S, cs, ph, ring, K, V, pool, hm, dK, dV;
} G;

static int nattn, nix; // attention layers (the MTP layer's too), the trunk's
static uint64_t dkept; // q4_commit's rows past this count (a device int) are not context (q4_dcycle)
static int dgath; // q4_commit reads the kept rows from G.xs (q4_dfinish gathered them)
enum { DT_N = 0, DT_TOK = 1, DT_PAR = 17, DT_DEP = 33, DT_BASE = 50, DT_GAIN = 64 }; // dtree's tree (dflash.metal)
enum { DW_KEPT = 0, DW_TOK = 1, DW_ROW = 20, DW_MOVES = 21, DW_LEN = 22 }; // dwalk's outcome
static int hmix; // G.mixh holds G.mix in half (the hyper mix took the matrix units)
// a projection of the hyper mix G.mix: from its half copy on the matrix units where the mix wrote one
// A short prompt (17 to 64 rows, ops.c short_rows) takes the decode projections as Splash's decode tiles take a prompt
// chunk of up to 64 rows: the hyper mix on the matrix units, its half copy read by the projections of 16-row fragments
static int dec_rows(int T) { return T <= QD || short_rows(T); }
static void linx(Ten *w, int T, uint64_t y, int ys) {
    if (dec_rows(T) && hmix && mx_ok(w)) mx(w, 0, T, 0, 0, (A){.p[1] = G.mixh, .p[2] = y, .i[6] = D, .i[7] = ys, .i[10] = 1});
    else if (T > QD && short_rows(T) && w->ty == 30 && w->ne[1] % 8 == 0) // BF16 rows: Splash's float projection
        RUN("routerm", 0, (int)w->ne[1] / 8, (T + 31) / 32, 256, .p = {0, G.mix, y, 0, 0, ga(w)}, .i = {D, (int)w->ne[1], 0, T, 0, 0, D, ys});
    else lin(w, T, G.mix, D, y, ys);
}
// projections of the hyper mix in one dispatch (Splash's fused segments, mxf), where the mix wrote its half copy; else 0
static int linf(int site, int n, Ten **w, const uint64_t *y, const int *ys, int T) {
    return dec_rows(T) && hmix && mxf(site, n, w, y, ys, T, G.mixh, D);
}
// where the decode mixers (gdn, attn) also write their output in half, G.goh, in floats from G.go
static int goh_at(void) { return (int)(((int64_t)G.goh - (int64_t)G.go) / 4); }
// attention or recurrent output projection added into the streams
static void outproj(Ten *w, int T) {
    if (T > QD) { if (!mm_add4(w, T, G.go, 4096, G.res, G.li + 256 * 4)) { mm(w, T, G.go, 4096, G.o2, D, 0, 0); EPI(3, T * D, G.o2, G.li + 256 * 4, G.res); } }
    else if (mx_ok(w)) mx(w, 3, T, 0, 0, (A){.p[1] = G.goh, .p[3] = G.li + 256 * 4, .p[6] = G.res, .i[6] = 4096, .i[8] = 260, .i[10] = 1});
    else mv(w, 3, T, 1, (A){.p[1] = G.go, .p[3] = G.li + 256 * 4, .p[6] = G.res, .i[6] = 4096, .i[8] = 260});
}
// Hyper-connection mix of the four streams into G.mix (and the injection weights after the low rank in G.li). Up to
// 8 rows the down projection norms the streams itself and the up projection rebuilds the normed values it mixes.
static void hcmix(uint64_t res, Ten *nw, Ten *down, Ten *up, int T) {
    hmix = 0;
    if (T > QD && !(short_rows(T) && mx_ok(down) && mx_ok(up))) {
        uint64_t qc = 0, qsc = 0; // the norm writes the down projection's int8 input too, where it takes that path
        const int q8 = q8_take(down, T, &qc, &qsc);
        // where both projections take the int8 path, nothing reads the normed streams: the norm keeps each row's
        // inverse norm (G.rinvp), and the up projection's mix norms the streams itself
        const int lean = q8 && mix_ok(up, T);
        RUN("rms", 0, T * 4, 1, 128, .p = {res, G.xn, ga(nw), qc, qsc, lean ? G.rinvp : 0}, .i = {D, 4, 0, T}, .f = {eps});
        if (q8) q8_have(G.xn, T, 4 * D);
        mm(down, T, G.xn, 4 * D, G.li, 260, 0, 0); EPI(1, T * 260, G.li);
        if (lean) mm_mix(up, T, G.li, 260, G.mix, D, res, G.rinvp, ga(nw));
        else if (!mm_mix(up, T, G.li, 260, G.mix, D, G.xn, 0, 0)) { mm(up, T, G.li, 260, G.u, 4 * D, 0, 0); EPI(2, T * D, G.u, G.xn, G.mix); }
        return;
    }
    if (mx_ok(down) && mx_ok(up)) { // on the matrix units; the down projection norms the streams, the up one mixes them
        // as Splash's hyper_connection_norm_quarters: a threadgroup of 1024 threads a row norms the streams and, where the
        // down weight's last 4 rows are the injection (down->inj, in F32), runs the injection dots in F32 into G.li's
        // columns 256 to 259; the down projection then runs the 256 low-rank columns alone (Splash's 8 x 8 grid)
        Ten lo = *down;
        if (down->inj || down->ne[1] == 256) {
            RUN("hcnormq", 0, T, 1, 1024, .p = {res, G.rinv, ga(nw), G.xnh, down->inj, G.li}, .i = {4 * D, 260}, .f = {eps});
            lo.ne[1] = 256;
        } else RUN("hcnormh", 0, T, 1, 256, .p = {res, G.rinv, ga(nw), G.xnh}, .i = {4 * D}, .f = {eps});
        mx(&lo, 1, T, 0, 0, (A){.p[1] = G.xnh, .p[2] = G.li, .p[9] = G.lih, .i[6] = 4 * D, .i[7] = 260, .i[8] = 256, .i[10] = 1});
        mx(up, 2, T, 0, 0, (A){.p[1] = G.lih, .p[2] = G.mix, .p[3] = res, .p[4] = ga(nw), .p[6] = G.rinv, .p[9] = G.mixh, .i[6] = 260, .i[7] = D, .i[8] = 4 * D, .i[10] = 1});
        hmix = 1;
        return;
    }
    // one row norms its streams in the down projection's threadgroups; several rows norm them first, once
    if (T > 1) RUN("hcnorm", 0, T, 1, 128, .p = {res, G.rinv}, .i = {4 * D}, .f = {eps});
    mv(down, 1, T, 1, (A){.p[1] = res, .p[2] = G.li, .p[3] = ga(nw), .p[6] = G.rinv, .i[6] = 4 * D, .i[7] = 260, .i[8] = 256, .i[9] = T > 1, .f[0] = eps});
    chk("hc_lo", G.li, 256); chk("hc_inject", G.li + 1024, 4);
    mv(up, 2, T, 1, (A){.p[1] = G.li, .p[2] = G.mix, .p[3] = res, .p[4] = ga(nw), .p[6] = G.rinv, .i[6] = 260, .i[7] = D, .i[8] = 4 * D});
    chk("hc_mixed", G.mix, T * D);
}
// One block on the residual G.res for the rows of the row table; layer 40 is the MTP block.
static int fpend = -1, tpar, tfold; // a verify tree's kept path not yet folded in (see fold_now), its tape, and gdnt's fold
static void fold_now(void);
static void layer(int l, int T) {
    Layer *L = &Ls[l];
    if (l == 1) { // PLE n-gram embedding
        uint64_t hcs = G.hc;
        RUN("ple_rows", 20, T, 1, 128, .p = {G.tok, hcs, ga(ptab), G.pe}, .i = {0, Q4_EOS});
        chk("ple_embd", G.pe, T * D);
        if (T <= QD && mx_ok(pk) && mx_ok(pv)) { // on the matrix tile from the rows in half, as Splash's a_m16 from bf16 rows
            RUN("tohalf", 0, 16 * ((T + 15) / 16), 1, 256, .p = {G.pe, G.xnh}, .i = {D, D, T}); // G.xnh: free until the mix
            mx(pk, 0, T, 0, 0, (A){.p[1] = G.xnh, .p[2] = G.pkey, .i[6] = D, .i[7] = 4 * D, .i[10] = 1});
            mx(pv, 0, T, 0, 0, (A){.p[1] = G.xnh, .p[2] = G.pval, .i[6] = D, .i[7] = D, .i[10] = 1});
        } else { lin(pk, T, G.pe, D, G.pkey, 4 * D); lin(pv, T, G.pe, D, G.pval, D); }
        RUN("rms", 0, T * 4, 1, 128, .p = {G.pkey, G.pkn, ga(pnk)}, .i = {D, 4}, .f = {eps});
        RUN("rms", 0, T * 4, 1, 128, .p = {G.res, G.pqn, ga(pnq)}, .i = {D, 4}, .f = {eps});
        RUN("ple_gate", 0, T, 4, 256, .p = {G.pkn, G.pqn, G.pval, G.pg});
        RUN("rms", 0, T * 4, 1, 128, .p = {G.pg, G.pn, ga(pnc)}, .i = {D, 4}, .f = {eps});
        chk("ple_gated", G.pg, T * 4 * D); chk("ple_norm", G.pn, T * 4 * D);
        RUN("ple_conv", 0, 32, 1, 256, .p = {G.pn, G.pg, ga(pcw), G.ph, G.res, q4_verifying ? G.psnap : 0}, .i = {T});
        chk("ple_out", G.res, T * 4 * D);
    }
    hcmix(G.res, L->an, L->adi, L->au, T);
    if (q4_dflash) for (int k = 0; k < DL; k++) // the draft's hidden rows: the mixer input of the layer after each of dtl
        if (l == dtl[k] + 1) RUN("dcap", 0, T, 1, 256, .p = {G.mix, G.dcap}, .i = {k});
    if (L->rec) {
        uint64_t snap = q4_verifying ? G.snap + (uint64_t)L->idx * QD * SNAP * 4 : 0; // per-row states, for verify rollback
        // a verify tree keeps each layer's input rows (Splash's tape): gdnfold folds its kept path in after the walk
        const uint64_t qz = q4_tree ? G.tq + ((uint64_t)tpar * nrec + L->idx) * QD * 12288 * 4 : G.qkvz, bb = q4_tree ? G.tba + (uint64_t)L->idx * QD * 64 * 4 : G.ba;
        if (q4_tree) snap = 0;
        // a prompt's packed rows in bf16 where the projection takes the int8 path, as Splash hands them to its passes
        const int b16 = T > QD && !snap && !q4_tree && !dbg && !getenv("LISA_GDN32") && mm_b16(L->qkvz, T, G.mix, D, qz, 12288);
        Ten *fw[2] = {L->qkvz, L->ba}; const uint64_t fy[2] = {qz, bb}; const int fs[2] = {12288, 64};
        // (a verify tree's tape alternates: its own fused site a tape, as the next verify is encoded while this one runs)
        if (b16 || !linf(q4_tree && tpar ? 128 + l : 2 * l + q4_tree, 2, fw, fy, fs, T)) {
            if (!b16) linx(L->qkvz, T, qz, 12288);
            linx(L->ba, T, bb, 64);
        }
        if (!b16) chk("qkvz", qz, T * 12288); chk("beta_alpha", bb, T * 64);
        uint64_t cs = G.cs + L->idx * 3 * 12288 * 4ull, st = G.S + L->idx * 32 * 16384 * 4ull;
        if (T > QD && !snap) { // a prompt: the passes of gdnprep, gdnseq, gdnpost
            A ga_ = {.p = {G.qkvz, G.ba, ga(L->cw), cs, st, G.go, ga(L->dt), ga(L->ssa), ga(L->sn), G.gdp}, .i = {T, b16}, .f = {eps}};
            go5(b16 ? "gdnprep16" : "gdnprep", 0, 0, 1, 1, 1, ga_, T, 16, 128); go5("gdnseq", 0, 0, 1, 1, 1, ga_, 32, 8, 128); go5(b16 ? "gdnpost16" : "gdnpost", 0, 0, 1, 1, 1, ga_, T, 32, 128);
        } else if (q4_tree && T <= 16 && !getenv("LISA_GDNOLD")) // a verify tree: Splash's per-path transform (gdnt)
            RUN("gdnt", 0, 32, 1, 256, .p = {qz, bb, ga(L->cw), cs, st, G.go, ga(L->dt), ga(L->ssa), ga(L->sn), G.gft + ((uint64_t)tpar * nrec + L->idx) * 5 * 8}, .i = {T, goh_at(), tfold}, .f = {eps});
        else
            RUN("gdn", 0, 32, 1, 512, .p = {qz, bb, ga(L->cw), cs, st, G.go, ga(L->dt), ga(L->ssa), ga(L->sn), snap}, .i = {T, goh_at()}, .f = {eps});
        chk("gdn_out", G.go, T * 4096);
        outproj(L->so, T);
        chk("hc_combine", G.res, T * 4 * D);
    } else {
        uint64_t Kc = G.K + (uint64_t)L->idx * q4_ctx * kv_bytes(), Vc = G.V + (uint64_t)L->idx * q4_ctx * kv_bytes();
        uint64_t ring = G.ring + L->idx * 512 * 4ull, pool = G.pool + (uint64_t)L->idx * (q4_ctx / 4) * 128 * 4;
        // QSA: every row's indexer key; beyond 512 earlier blocks a row attends to its 512 best blocks and its own
        // a verify tree's keys wait for its kept rows (q4_dfinish): its rows share positions
        const uint64_t ixd = q4_tree ? G.ixs + (uint64_t)L->idx * 16 * 128 * 4 : G.ixr;
        // q|k|v in one dispatch (the indexer key, BF16, runs beside it, as on Splash's float path)
        Ten *fw[3] = {L->q, L->k, L->v}; const uint64_t fy[3] = {G.qkvz, G.kb, G.vb}; const int fs[3] = {8192, 512, 512};
        if (!linf(2 * l + q4_tree, 3, fw, fy, fs, T)) { linx(L->q, T, G.qkvz, 8192); linx(L->k, T, G.kb, 512); linx(L->v, T, G.vb, 512); }
        linx(L->ixk, T, ixd, 128);
        if (q4_tree) {}
        else if (T > QD) { // a prompt: every row at once, then the ring
            RUN("ixkeyp", 0, T, 1, 128, .p = {G.ixr, ring, pool, ga(L->ixkn)}, .i = {T}, .f = {eps, rbase});
            RUN("ixring", 0, 1, 1, 128, .p = {G.ixr, ring}, .i = {T});
        } else RUN("ixkey", 0, 1, 1, 128, .p = {G.ixr, ring, pool, ga(L->ixkn)}, .i = {T}, .f = {eps, rbase});
        int sparse = rows_max >= 2052;
        if (sparse) {
            linx(L->ixq, T, G.ixq, 512);
            RUN("ixq", 0, T, 4, 128, .p = {G.ixq, ga(L->ixqn)}, .f = {eps, rbase});
            int nb = (rows_max + 1) / 4;
            // rows a batch: as many as the score buffer holds (64 rows of the whole context's blocks)
            const int per = (int)((size_t)64 * (q4_ctx / 4) / (size_t)nb < (size_t)T ? (size_t)64 * (q4_ctx / 4) / (size_t)nb : (size_t)T);
            for (int r = 0; r < T; r += per) {
                int n = T - r < per ? T - r : per;
                // a prompt's rows in tiles of 8 rows by 32 blocks on the matrix units (Splash's block_indexer_score)
                if (T > QD && !getenv("LISA_IXOLD")) RUN("ixscore8", 0, (nb + 31) / 32, (n + 7) / 8, 256, .p = {G.ixq, pool, G.score}, .i = {r, nb, n});
                else RUN("ixscore", 0, (nb + 63) / 64, n, 256, .p = {G.ixq, pool, G.score}, .i = {r, nb});
                RUN("ixtop", 0, n, 1, 1024, .p = {G.score, G.sel}, .i = {r, nb});
            }
        }
        // a verify tree (one session) at long context: its rows share their history below the anchor, which the
        // matrix units attend in tiles of 8 rows, split (attns, as Splash's sparse split and reduce), then each row its
        // own positions and the splits combined (attnr)
        static int tiles = -1; if (tiles < 0) tiles = getenv("LISA_ATTROW") == NULL;
        const int vt = tiles && q4_tree && T >= 2 && T <= QD && rows_max >= 1024;
        RUN("rope", q4_kv, T, 18, 256, .p = {G.qkvz, G.kb, G.vb, ga(L->qn), ga(L->kn), G.qr, Kc, Vc, T > QD || vt ? G.qh : 0}, .i = {T}, .f = {eps, rbase});
        if (T > QD) { // a prompt (one session, consecutive positions): tiles of 8 rows on the matrix units
            if (sparse) RUN("attlist", 0, (T + 7) / 8, 1, 256, .p = {G.sel, G.alist}, .i = {T});
            RUN(q4_kv == 8 ? "attnq8" : "attnq", q4_kv, 2, (T + 7) / 8, 256, .p = {G.qh, Kc, Vc, G.qkvz, G.go, sparse ? G.alist : 0}, .i = {T});
        }
        else if (vt) {
            if (sparse) RUN("attlist", 0, (T + 7) / 8, 1, 256, .p = {G.sel, G.alist}, .i = {T, 1});
            RUN(q4_kv == 8 ? "attns8" : "attns", q4_kv, 2 * 32, (T + 7) / 8, 256, .p = {G.qh, Kc, Vc, 0, 0, sparse ? G.alist : 0, G.hpart}, .i = {T});
            RUN("attnr", q4_kv, T, 16, 256, .p = {G.qh, Kc, Vc, G.qkvz, G.go, sparse ? G.sel : 0, G.hpart}, .i = {T, goh_at()});
        }
        else { // in chunks of 256 positions, then combined (attnc)
            RUN("attn", q4_kv, T, 16 * 9, 256, .p = {G.qr, Kc, Vc, 0, 0, sparse ? G.sel : 0, G.apart});
            RUN("attnc", 0, T, 16, 256, .p = {0, 0, 0, G.qkvz, G.go, sparse ? G.sel : 0, G.apart}, .i = {goh_at()});
        }
        chk("attn_out", G.go, T * 4096);
        outproj(L->o, T);
    }
    hcmix(G.res, L->fn, L->fdi, L->fu, T);
    // the router and the shared gate in one pass: decode steps, and short prompts (mx_short), where it beats the prompt tile
    if ((T <= QD || short_rows(T)) && L->gi->ty == 0 && L->gsi->ty == 0 && D == 2048) {
        if (L->gib && !getenv("LISA_ROUTEOLD")) // on 8x8 MMAs from the BF16 rows, as Splash's float projection
            RUN("routerm", 0, (256 + 8) / 8, (T + 31) / 32, 256, .p = {0, G.mix, G.rl, 0, G.sg, L->gib}, .i = {D, 256, 0, T, 0, 0, D, 256});
        else RUN("router", 0, (256 + 8) / 8, T, 256, .p = {ga(L->gi), G.mix, G.rl, ga(L->gsi), G.sg, L->gib}, .i = {D, 256, 0, T, 0, 0, D, 256});
    } else { linx(L->gi, T, G.rl, 256); linx(L->gsi, T, G.sg, 1); }
    // the grouped expert passes (rgroup and mxe, route and mxe32) on image formats
    const int grp = T <= QD && hmix && mx_ok(L->ge) && mx_ok(L->ue) && mx_ok(L->de) && gu_ok(L->ge, L->ue);
    static int pm = -1; if (pm < 0) pm = getenv("LISA_PMM64") == NULL;
    const int sx = T > QD && pm && mx_ok(L->ge) && mx_ok(L->ue) && mx_ok(L->de) && gu_ok(L->ge, L->ue);
    // Splash's shared slices: the shared expert runs in those passes as expert 256, a ninth route of each row weighted
    // by its gate's sigmoid (topk), where its images match the routed experts' shapes (LISA_SHOLD=1: apart)
    static int so = -1; if (so < 0) so = getenv("LISA_SHOLD") != NULL;
    const int shf = (grp || sx) && !so && mx_ok(L->gs) && mx_ok(L->us) && mx_ok(L->ds) && gu_ok(L->gs, L->us)
                    && L->gs->ne[1] == L->ge->ne[1] && L->ds->ne[0] == L->de->ne[0] && L->ds->ne[1] == L->de->ne[1];
    const int R = shf ? 9 : 8; // routes a row
    const int hsh = !shf && T <= QD && hmix && mx_ok(L->gs) && mx_ok(L->us) && gu_ok(L->gs, L->us); // G.ashh holds G.ash in half
    if (hsh) { mx(L->gs, 4, T, 0, 0, (A){.p[1] = G.mixh, .p[2] = G.ash, .p[4] = L->us->img, .p[9] = G.ashh, .i[6] = D, .i[7] = 512, .i[10] = 1}); }
    else if (T <= QD && !shf) { mv(L->gs, 4, T, 1, (A){.p[1] = G.mix, .p[2] = G.ash, .p[4] = ga(L->us), .i[6] = D, .i[7] = 512}); }
    chk("router", G.rl, T * 256); chk("shexp_gate", G.sg, T);
    // each row's selection (topk, as Splash's moe_route_select), then for the grouped expert passes the grouping by
    // expert (rgroup, as its moe_group_routes) (the shared expert's down pass runs beside the last, after the gate and
    // up pass it reads)
    RUN("topk", 0, T, 1, 32, .p = {G.rl, G.ids, G.wts, G.sg}, .i = {R});
    if (grp) RUN("rgroup", 0, 1, 1, 256, .p = {0, G.pos, G.tb, G.ind, G.psrc, G.ids}, .i = {T * 8, (int)L->ge->ne[1] / 32, (int)L->de->ne[1] / 32, R});
    if (hsh && mx_ok(L->ds)) { mx(L->ds, 0, T, 0, 0, (A){.p[1] = G.ashh, .p[2] = G.ysh, .i[6] = 512, .i[7] = D, .i[10] = 1}); }
    else if (T <= QD && !shf) { lin(L->ds, T, G.ash, 512, G.ysh, D); }
    if (dbg) { chk("topk", G.wts, 8); int *id = host(G.ids); fprintf(stderr, "ids %d %d %d %d %d %d %d %d\n", id[0], id[1], id[2], id[3], id[4], id[5], id[6], id[7]); }
    if (T > QD) { // experts grouped by expert on the matrix units
        // Splash's m32 expert passes (mxe32: 32-row tiles of the decode step's staged tile, K whole) where the images
        // allow (sx), else 64-row tiles (mm64); LISA_PMM64=1 forces the latter
        int n = T * R, rows = sx ? 32 : MM_ROWS, nt = n / rows + 257;
        RUN("route", 0, 1, 1, 1024, .p = {G.ids, G.pos, G.tb}, .i = {n, rows});
        // gate and up in one pass on half precision rows where their formats match (mm_gu), as Splash's
        const int gu = gu_ok(L->ge, L->ue);
        RUN("gather", 0, n, 1, 256, .p = {G.mix, G.pos, G.xs}, .i = {R, gu});
        if (sx) {
            mxe32(L->ge, 4, G.tb, nt, (A){.p[1] = G.xs, .p[4] = L->ue->img, .p[9] = G.act, .i[6] = D, .i[7] = 512}, shf ? L->gs : 0, L->us);
            mxe32(L->de, 0, G.tb, nt, (A){.p[1] = G.act, .p[9] = G.ye, .i[6] = 512, .i[7] = D}, shf ? L->ds : 0, 0); // in half, as Splash's bf16
        } else if (gu) { mm_gu(L->ge, L->ue, n, G.xs, D, G.act, 512, G.tb, nt); mm_h(L->de, n, G.act, 512, G.ye, D, G.tb, nt); }
        else {
            mm(L->ge, n, G.xs, D, G.gb, 512, G.tb, nt); mm(L->ue, n, G.xs, D, G.ub, 512, G.tb, nt);
            EPI(4, n * 512, G.gb, G.ub, G.act);
            mm(L->de, n, G.act, 512, G.ye, D, G.tb, nt);
        }
        if (!shf) {
            mm(L->gs, T, G.mix, D, G.gb, 512, 0, 0); mm(L->us, T, G.mix, D, G.ub, 512, 0, 0);
            EPI(4, T * 512, G.gb, G.ub, G.ash);
            mm(L->ds, T, G.ash, 512, G.ysh, D, 0, 0);
        }
        RUN("moe", 0, T, 8, 256, .p = {G.ye, G.wts, G.ysh, G.sg, G.li + 256 * 4, G.res, G.pos}, .i = {sx, R});
        return;
    }
    if (grp) { // routed experts grouped by expert on the matrix units:
        // an expert's rows share one pass over its weights, and a row's sums do not depend on the rows beside it
        const int n = T * R;
        // the expert passes' grids from the tile count (indirect, as Splash's): no threadgroups for absent tiles
        gpu_indirect = G.ind; mxe(L->ge, 4, G.tb, n, (A){.p[1] = G.mixh, .p[2] = G.act, .p[4] = L->ue->img, .p[6] = G.psrc, .p[9] = G.acth, .i[6] = D, .i[7] = 512}, shf ? L->gs : 0, L->us);
        gpu_indirect = G.ind + 12; mxe(L->de, 0, G.tb, n, (A){.p[1] = G.acth, .p[2] = G.ye, .i[6] = 512, .i[7] = D}, shf ? L->ds : 0, 0);
        RUN("moe", 0, T, 8, 256, .p = {G.ye, G.wts, G.ysh, G.sg, G.li + 256 * 4, G.res, G.pos}, .i = {0, R});
        return;
    }
    // routed experts: one threadgroup row per (row, expert) slot, as a row alone runs them. Consecutive verify rows share
    // many experts; their weights then come from the cache (grouping the slots by expert ran slower)
    mv(L->ge, 4, 1, T * 8, (A){.p[1] = G.mix, .p[2] = G.act, .p[4] = ga(L->ue), .p[5] = G.ids, .i[5] = 8, .i[6] = D, .i[7] = 512});
    mv(L->de, 0, 1, T * 8, (A){.p[1] = G.act, .p[2] = G.ye, .p[5] = G.ids, .i[5] = 1, .i[6] = 512, .i[7] = D});
    chk("act", G.act, T * 8 * 512); chk("ash", G.ash, T * 512); chk("ye", G.ye, T * 8 * D); chk("ysh", G.ysh, T * D);
    RUN("moe", 0, T, 8, 256, .p = {G.ye, G.wts, G.ysh, G.sg, G.li + 256 * 4, G.res});
    chk("l_out", G.res, T * 4 * D);
}
// Head on rows of a residual over the first nv tokens: final mix, output projection, picks (i1: into tokens after table
// row t + i2): the target's by its sessions' samplers (pick), the drafts' greedy (argmax). Logits rows keep the stride NV.
static void head(uint64_t res, Ten *n, Ten *d, Ten *u, int T, int out, int row0, int nv) {
    hcmix(res, n, d, u, T);
    Ten w = *tout; w.ne[1] = nv; // the first nv rows of the output projection
    if (T <= QD && hmix && mx_ok(&w)) mx(&w, 0, T, 0, 0, (A){.p[1] = G.mixh, .p[2] = G.lg, .i[6] = D, .i[7] = NV, .i[10] = 1});
    else if (T <= QD && mx_ok(&w)) mx(&w, 0, T, 0, 0, (A){.p[1] = G.mix, .p[2] = G.lg, .i[6] = D, .i[7] = NV});
    else mv(&w, 0, T, 1, (A){.p[1] = G.mix, .p[2] = G.lg, .i[6] = D, .i[7] = NV});
    // greedy sessions alone: the pick sharded over the GPU, as Splash's greedy lanes (pickg, pickr)
    int greedy = T <= 64;
    for (int i = 0; i < 64 && greedy; i++) greedy = ((const float *)host(G.smp))[i * 8] <= 0;
    if (nv == NV && greedy) {
        RUN("pickg", 0, 16, T, 256, .p = {G.lg, 0, G.smp, G.pkv, G.pki}, .i = {nv, 0, row0, NV, Q4_EOS, Q4_EOT});
        RUN("pickr", 0, T, 1, 32, .p = {0, out == 3 ? G.vout : G.tok, G.smp, G.pkv, G.pki}, .i = {nv, out != 3, row0, NV});
    } else if (nv == NV) RUN("pick", 0, T, 1, 1024, .p = {G.lg, out == 3 ? G.vout : G.tok, G.smp}, .i = {nv, out != 3, row0, NV, Q4_EOS, Q4_EOT});
    else RUN("argmax", 0, T, 1, 1024, .p = {G.lg, out == 3 ? G.vout : G.tok}, .i = {nv, out != 3, row0, NV}); // drafts: greedy
}
void q4_forward(int T, int out) {
    if (!q4_tree) fold_now();
    RUN("embed", temb->ty, T, 1, 64, .p = {ga(temb), G.tok, G.res}, .i = {0, rowb(temb)});
    chk("hc_init", G.res, T * 4 * D);
    for (int l = 0; l < NL; l++) layer(l, T);
    if (out == 1) head(G.res + (T - 1) * 4 * D * 4ull, hn, hd, hu, 1, 1, T - 1, NV);
    if (out >= 2) head(G.res, hn, hd, hu, T, out, 0, NV);
}
void q4_mtp(int T, uint64_t h, int out) {
    RUN("embed", temb->ty, T, 1, 64, .p = {ga(temb), G.tok, G.xn}, .i = {0, rowb(temb)});
    RUN("rms", 0, T * 4, 1, 128, .p = {h, G.cat + D * 4, ga(mhnorm)}, .i = {D, 4, 2 * D}, .f = {eps});
    RUN("rms", 0, T * 4, 1, 128, .p = {G.xn, G.cat, ga(menorm)}, .i = {D, 1, 2 * D}, .f = {eps});
    lin(meh, T * 4, G.cat, 2 * D, G.mres, D);
    uint64_t r = G.res; G.res = G.mres;
    layer(NL, T);
    G.res = r;
    if (out == 1) head(G.mres + (T - 1) * 4 * D * 4ull, mhn, mhd, mhu, 1, 1, T - 1, NVD);
    if (out == 2) head(G.mres, mhn, mhd, mhu, T, 2, 0, NVD);
}
void q4_mtp_head(int T, uint64_t res) { head(res, mhn, mhd, mhu, T, 2, 0, NVD); }

// The draft's context: rows r0 .. T - 1 of the current row table, whose hidden rows the last target forward captured,
// projected and normed, then each layer's keys and values into the rows' session rings. The large buffers are those of
// the prompt path's streams (G.u), free between forwards.
void q4_commit(int T, int r0) {
    if (T - r0 > 64 && mx_ok(dfc)) { // a prompt's rows 64 at a time, as the decode tiles take them
        const int g = dgath;
        for (int c = r0; c < T; c += 64) { dgath = g; q4_commit(c + 64 < T ? c + 64 : T, c); }
        return;
    }
    const int n = T - r0;
    const uint64_t x = dgath ? G.xs + (uint64_t)r0 * DCAP * 4 : G.dcap + (uint64_t)r0 * DCAP * 4, h = G.u, hn = G.u + (uint64_t)TM * D * 4, kb = hn + (uint64_t)TM * D * 4, vb = kb + (uint64_t)TM * 256 * 4;
    dgath = 0;
    if (n <= 0) return;
    // up to 64 rows as Splash's draft context: the captured rows in half on the decode tiles (16-row fragments), the
    // normed rows in half, and each layer's k|v in one pass (mxf)
    const int hr = n <= 64 && mx_ok(dfc) && mx_ok(Dl[0].k) && mx_ok(Dl[0].v);
    if (hr) {
        RUN("tohalf", 0, 16 * ((n + 15) / 16), 1, 256, .p = {x, G.dxh}, .i = {DCAP, DCAP, n});
        mx(dfc, 0, n, 0, 0, (A){.p[1] = G.dxh, .p[2] = h, .i[6] = DCAP, .i[7] = D, .i[10] = 1});
    } else lin(dfc, n, x, DCAP, h, D);
    RUN("rms", 0, n, 1, 128, .p = {h, hn, dhn, [7] = hr ? G.dhh : 0}, .i = {D, 1}, .f = {deps});
    for (int l = 0; l < DL; l++) {
        Ten *kv[2] = {Dl[l].k, Dl[l].v};
        const uint64_t ky[2] = {kb, vb};
        const int ks[2] = {256, 256};
        if (hr && !mxf(100 + l, 2, kv, ky, ks, n, G.dhh, D)) {
            mx(kv[0], 0, n, 0, 0, (A){.p[1] = G.dhh, .p[2] = kb, .i[6] = D, .i[7] = 256, .i[10] = 1});
            mx(kv[1], 0, n, 0, 0, (A){.p[1] = G.dhh, .p[2] = vb, .i[6] = D, .i[7] = 256, .i[10] = 1});
        } else if (!hr) { lin(Dl[l].k, n, hn, D, kb, 256); lin(Dl[l].v, n, hn, D, vb, 256); }
        RUN("dkv", 0, n, 2, 128, .p = {kb, vb, ga(Dl[l].kn), G.dK, G.dV, dkept}, .i = {l, r0}, .f = {deps, dbase});
    }
}
// The draft block of session s at position p (its anchor, the pending pick tokens[p]): the greedy chain of its DB - 1
// proposals into tokens[p + 1 ..]. The ring holds the context positions before p.
static void draft_body(int wide, int chain);
void q4_draft(int s, int p, int wide) { rows_seq(DB, s, p); draft_body(wide, 1); }
// chain: the greedy chain too (its tokens and q4_dprob), which only a cycle of the chain path reads
static void dmx(Ten *w, uint64_t xh, int K, uint64_t y, int N) { // a draft projection of its block's rows in half
    mx(w, 0, DB, 0, 0, (A){.p[1] = xh, .p[2] = y, .i[6] = K, .i[7] = N, .i[10] = 1});
}
static void draft_body(int wide, int chain) {
    RUN("dembed", temb->ty, DB, 1, 64, .p = {ga(temb), G.tok, G.dh}, .i = {0, rowb(temb)});
    const int I = (int)Dl[0].g->ne[1];
    for (int l = 0; l < DL; l++) {
        DLayer *L = &Dl[l];
        // attention: norm, dynamic weights, convolution, q|k|v, attention, output, convolution with the residual; the
        // projections read their rows in half (Splash's draft runs its block's projections on bf16 rows)
        RUN("rms", 0, DB, 1, 128, .p = {G.dh, G.dn, L->in, [7] = G.dnh}, .i = {D, 1}, .f = {deps});
        dmx(L->ak, G.dnh, D, G.ddy, 512);
        RUN("dconv", 0, DB * D / 256, 1, 256, .p = {G.dn, G.ddy, ga(L->ab), 0, G.dc, G.dch}, .i = {0});
        dmx(L->q, G.dch, D, G.dq, D); dmx(L->k, G.dch, D, G.dk, 256); dmx(L->v, G.dch, D, G.dv, 256);
        RUN("dqk", 0, DB, 18, 128, .p = {G.dq, G.dk, 0, ga(L->qn), ga(L->kn)}, .f = {deps, dbase});
        RUN("dattn", 0, DB, 16, 256, .p = {G.dq, G.dk, G.dv, G.dK, G.dV, G.dat, G.dath}, .i = {l});
        dmx(L->o, G.dath, D, G.dpo, D);
        RUN("dconv", 0, DB * D / 256, 1, 256, .p = {G.dpo, G.ddy, ga(L->ab), G.dh, G.dr}, .i = {1});
        // MLP: norm, dynamic weights, convolution, gate and up, down, convolution with the residual
        RUN("rms", 0, DB, 1, 128, .p = {G.dr, G.dn, L->pn, [7] = G.dnh}, .i = {D, 1}, .f = {deps});
        dmx(L->mk, G.dnh, D, G.ddy, 512);
        RUN("dconv", 0, DB * D / 256, 1, 256, .p = {G.dn, G.ddy, ga(L->mb), 0, G.dc, G.dch}, .i = {0});
        // gate, then up with SiLU of the gate (Splash's draft MLP: gguf_matrix_a, then gguf_matrix_g)
        mx(L->g, 0, DB, 0, 0, (A){.p[1] = G.dch, .p[2] = G.dmi, .i[6] = D, .i[7] = I, .i[10] = 1});
        mx(L->u, 5, DB, 0, 0, (A){.p[1] = G.dch, .p[2] = G.dmi, .p[3] = G.dmi, .p[9] = G.dmih, .i[6] = D, .i[7] = I, .i[8] = I, .i[10] = 1});
        dmx(L->d, G.dmih, I, G.dpo, D);
        RUN("dconv", 0, DB * D / 256, 1, 256, .p = {G.dpo, G.ddy, ga(L->mb), G.dr, G.dh}, .i = {1});
    }
    // rows 1 .. DB - 1 propose from the tokens below lead and the special ones from Q4_DSPECIAL on (Splash's subsets):
    // the target's head over them, the selector rows, the chain
    const int lead = wide ? Q4_DWIDE : Q4_DNARROW;
    RUN("rms", 0, DB, 1, 128, .p = {G.dh, G.dn, dfn, [7] = G.dnh}, .i = {D, 1}, .f = {deps});
    Ten w = *tout, w2 = *tout; w.ne[1] = lead; w2.ne[1] = NV - Q4_DSPECIAL; w2.off += (uint64_t)Q4_DSPECIAL * rowb(tout);
    // the leading rows on the matrix tile from the rows in half (as Splash's head pass), the special ones (not a whole
    // image tile from their first) on the column tile
    if (mx_ok(&w)) mx(&w, 0, DB - 1, 0, 0, (A){.p[1] = G.dnh + D * 2, .p[2] = G.lg, .i[6] = D, .i[7] = NV, .i[10] = 1});
    else mv(&w, 0, DB - 1, 1, (A){.p[1] = G.dn + D * 4, .p[2] = G.lg, .i[6] = D, .i[7] = NV});
    mv(&w2, 0, DB - 1, 1, (A){.p[1] = G.dn + D * 4, .p[2] = G.lg + lead * 4, .i[6] = D, .i[7] = NV});
    mx(dsp, 0, DB - 1, 0, 0, (A){.p[1] = G.dnh + D * 2, .p[2] = G.dsel, .i[6] = D, .i[7] = 256, .i[10] = 1});
    RUN("dtop16", 0, DB - 1, 32, 256, .p = {G.lg, G.dci, G.dcv, G.dlse, G.dtop}, .i = {lead + NV - Q4_DSPECIAL, NV, lead, Q4_DSPECIAL - lead});
    RUN("dtop16r", 0, DB - 1, 1, 32, .p = {G.lg, G.dci, G.dcv, G.dlse, G.dtop}, .i = {lead + NV - Q4_DSPECIAL, NV, lead, Q4_DSPECIAL - lead});
    if (chain) RUN("dchain", 0, 1, 1, 256, .p = {G.dci, G.dcv, G.dsel, ga(dpc), ga(dsc), G.tok, G.dlse, G.dprob});
    RUN("dedge", 0, 16, 7, 256, .p = {G.dci, G.dcv, G.dsel, ga(dpc), ga(dsc), G.tok, G.dedg});
}
// A DFlash2 cycle of session s, as Splash runs one on the GPU, in two parts. q4_dverify: the tree of n rows (dtree)
// from the pending pick at the position the last cycle's walk left (q4_dbase sets it before a session's first cycle),
// and its verify, which first folds the last cycle's kept path into the recurrent states (gdnt) and otherwise leaves
// the session as it was (its cells lie past the session's): it may run ahead of the host, and be dropped (the fold
// stays, which the next verify does not repeat). p: the highest position it may start from. q4_dfinish: the walk
// (dwalk), the rollback to the kept row, the kept path's cells, its draft context, and the next block from the new
// pending pick (from the narrow or wide tokens); its kept path folds in later (fpend). The outcome is q4_dcycle_out's once q4_dfinish's submission completes.
static int nolookup(void) { static int v = -1; if (v < 0) v = getenv("LISA_NOLOOKUP") != NULL; return v; }
// The kept path a verify tree left (fpend: its session, -1 none; on tape tpar) folded into the session's states alone,
// every recurrent layer in one pass (gdnfold): before anything else reads them.
static void fold_now(void) {
    if (fpend < 0) return;
    const uint64_t o = (uint64_t)fpend * sess_stride;
    RUN("gdnfold", 0, 32, nrec, 512, .p = {G.tq + (uint64_t)tpar * nrec * QD * 12288 * 4, G.tba, G.gpt, G.cs + o, G.S + o, G.tid, G.tres + DW_KEPT * 4}, .f = {eps});
    fpend = -1;
}
void q4_dbase(int p) { ((int *)host(G.tres))[DW_LEN] = p; }
void q4_dverify(int s, int p, int n) {
    const uint64_t tok = G.tok + (uint64_t)s * sess_stride;
    // the kept path of the session's last verify folds in at the start of this one's gdnt (Splash's pending tape); another
    // session's, or one this verify cannot take, folds first
    tfold = fpend == s && n <= 16 && !getenv("LISA_GDNOLD");
    if (!tfold) fold_now();
    fpend = -1; tpar ^= 1;
    const uint64_t vrows = rows_gpu(p + n - 1); // filled by dtree
    RUN("dtree", 0, 1, 1, 32, .p = {G.dci, G.dcv, G.dlse, G.dedg, tok, vrows, G.ttr, G.tres + DW_LEN * 4}, .i = {n, 0, s, Q4_EOS, Q4_EOT, nolookup()});
    q4_verifying = 1; q4_tree = 1; q4_forward(n, 3); q4_verifying = 0; q4_tree = 0; tfold = 0;
}
void q4_dfinish(int s, int p, int n, int wide, int chain) {
    const uint64_t tok = G.tok + (uint64_t)s * sess_stride, o = (uint64_t)s * sess_stride;
    const uint64_t drows = rows_gpu(p + n + DB), krows = rows_gpu(p + n - 1); // filled by dwalk
    RUN("dwalk", 0, 1, 1, 32, .p = {G.ttr, G.vout, tok, G.tres, G.tmv, G.tid, drows, krows}, .i = {0, s, Q4_EOS, Q4_EOT, DB, n});
    RUN("restore", 0, 548, nrec + 1, 256, .p = {G.snap, G.S + o, G.cs + o, G.psnap, G.ph + o, G.tres + DW_ROW * 4}, .i = {0, nrec, 1});
    fpend = s; // the kept path folds in at the next verify (or fold_now)
    go5("kvmove", 0, 0, 1, 1, 1, (A){.p = {G.K + o, G.V + o, G.tmv, G.tres + DW_MOVES * 4}, .i = {0, kv_bytes(), q4_ctx}}, (kv_bytes() / 16 + 63) / 64, nattn * 2, 64);
    RUN("rowcopy", 0, n, 1, 256, .p = {G.dcap, G.xs, G.tid}, .i = {DCAP}); dgath = 1;
    // the kept rows' QSA keys, on krows (positions from the tree's base), every attention layer in one pass
    RUN("ixkey", 0, nix, 1, 128, .p = {G.ixs, G.ring, G.pool, 0, G.tid, G.tres + DW_KEPT * 4, G.ixn}, .i = {n, 16 * 128, (q4_ctx / 4) * 128}, .f = {eps, rbase});
    dkept = G.tres + DW_KEPT * 4; q4_commit(n, 0); dkept = 0;
    rows_use(drows, p + n + DB); draft_body(wide, chain);
}
const int *q4_dcycle_out(void) { return host(G.tres); }
const float *q4_dcycle_gain(void) { return (const float *)host(G.ttr) + DT_GAIN; }
const float *q4_dprob(void) { return host(G.dprob); }
uint64_t q4_rowbuf(int k) { return G.hrow[k]; }
uint64_t q4_hm(void) { return G.hm; }
void q4_hcopy(int T, int mode, uint64_t x, uint64_t y, const int *ids) {
    static int slot;
    uint64_t b = G.hids + (uint64_t)(slot++ & 15) * 64 * 4; // ids regions rotate: a submission uses a few
    if (ids) memcpy(host(b), ids, sizeof(int) * T);
    RUN("hcopy", 0, T, 1, 256, .p = {x, y, b}, .i = {mode});
}
uint64_t q4_h(int mtp, int row) { return (mtp ? G.mres : G.res) + (uint64_t)row * 4 * D * 4; }
int *q4_picks(void) { return host(G.vout); }
void q4_sampler(int s, float temp, int top_k, float top_p, float min_p, uint64_t seed, int until) {
    float *e = (float *)host(G.smp) + s * 8;
    e[0] = temp; memcpy(&e[1], &top_k, 4); e[2] = top_p; e[3] = min_p;
    uint32_t lo = (uint32_t)seed, hi = (uint32_t)(seed >> 32); memcpy(&e[4], &lo, 4); memcpy(&e[5], &hi, 4); memcpy(&e[6], &until, 4); e[7] = 0;
}
float *q4_logits(int row) { return (float *)host(G.lg) + (size_t)row * NV; }
int q4_vocab(void) { return NV; }
int *q4_tokens(int s) { return host(G.tok + (uint64_t)s * sess_stride); }
// Session snapshots. A part of a session's memory: whole for the fixed states, the first n cells (and the cells n
// touches past it: the MTP block's row) of each layer for the caches.
static uint64_t lay[11];
static int snap_part(int i, int n, int layer, size_t *at, size_t *len) {
    const size_t F = 4, kvb = (size_t)kv_bytes(), ctx = (size_t)q4_ctx, m = (size_t)n + 8 < ctx ? (size_t)n + 8 : ctx;
    if (layer >= (i >= 5 && i <= 7 ? nattn : 1)) return 0;
    if (i == 0) { *at = lay[0]; *len = (m + 16) * 4; } // tokens, the pending pick and drafts included
    else if (i < 5) { *at = lay[i]; *len = lay[i + 1] - lay[i]; } // recurrent, conv, PLE and indexer states
    else if (i == 8) { *at = lay[8]; *len = 4 * D * F; } // the MTP residual row
    else if (i < 7) { *at = lay[i] + layer * ctx * kvb; *len = m * kvb; } // keys, values
    else { *at = lay[7] + layer * (ctx / 4) * 128 * F; *len = (m / 4 + 1 < ctx / 4 ? m / 4 + 1 : ctx / 4) * 128 * F; } // QSA block keys
    return 1;
}
const char *q4_identity(void) {
    static char id[128];
    snprintf(id, sizeof id, "qwen4exp %zu %zu kv%d%s%s", fsz[0], dslot == 1 ? 0 : fsz[1], q4_kv, q4_kv == 8 ? " token scales" : "", q4_dflash ? " dflash ring" : "");
    return id;
}
int q4_snapshot(int s, int n, FILE *f, int write) {
    if (fpend == s && !write) fpend = -1;
    else if (fpend == s) gpu_begin(), fold_now(), gpu_wait(gpu_submit());
    uint8_t *b = (uint8_t *)host(G.tok - lay[0]) + (size_t)s * sess_stride;
    size_t at, len;
    for (int i = 0; i < 9; i++)
        for (int l = 0; snap_part(i, n, l, &at, &len); l++)
            if ((write ? fwrite(b + at, 1, len, f) : fread(b + at, 1, len, f)) != len) return -1;
    if (q4_dflash) { // the draft's context ring, which a restored session drafts from
        const size_t dl = 2 * (lay[10] - lay[9]);
        if ((write ? fwrite(b + lay[9], 1, dl, f) : fread(b + lay[9], 1, dl, f)) != dl) return -1;
    }
    return 0;
}
void q4_copy(int d, int s, int n) {
    if (fpend == d) fpend = -1;
    if (fpend == s) gpu_begin(), fold_now(), gpu_wait(gpu_submit());
    uint8_t *b = (uint8_t *)host(G.tok - lay[0]);
    size_t at, len;
    for (int i = 0; i < 9; i++)
        for (int l = 0; snap_part(i, n, l, &at, &len); l++) memcpy(b + (size_t)d * sess_stride + at, b + (size_t)s * sess_stride + at, len);
    if (q4_dflash) memcpy(b + (size_t)d * sess_stride + lay[9], b + (size_t)s * sess_stride + lay[9], 2 * (lay[10] - lay[9]));
}
void q4_clear(int s) { if (fpend == s) fpend = -1; memset(host(G.S + (uint64_t)s * sess_stride), 0, G.K - G.S); }
void q4_restore(int s, int row) {
    fold_now();
    uint64_t o = (uint64_t)s * sess_stride;
    RUN("restore", 0, 548, nrec + 1, 256, .p = {G.snap, G.S + o, G.cs + o, G.psnap, G.ph + o}, .i = {row, nrec});
}

// The value after key in a config.json text (the first number after it), or -1.
static double cnum(const char *cfg, const char *key) {
    const char *p = strstr(cfg, key);
    if (!p) return -1;
    for (p += strlen(key); *p && !(*p >= '0' && *p <= '9') && *p != '-'; p++) {}
    return *p ? strtod(p, 0) : -1;
}
// A DFlash2 draft for this target as the weight file after the GGUF's (see qwen4.h).
static void draft_load(const char *id) {
    static char cfg[1 << 16];
    if (!st_open(dslot = fmap[1] ? 2 : 1, id, "df.", cfg, sizeof cfg)) die("draft %s: no tensors", id);
    if (!cfg[0]) die("draft %s: no config.json", id);
    if (cnum(cfg, "\"block_size\"") != DB || cnum(cfg, "\"mask_token_id\"") != 248077 || cnum(cfg, "\"hidden_size\"") != D ||
        cnum(cfg, "\"num_hidden_layers\"") != DL || cnum(cfg, "\"num_attention_heads\"") != 16 || cnum(cfg, "\"num_key_value_heads\"") != 2 ||
        cnum(cfg, "\"head_dim\"") != 128 || cnum(cfg, "\"conv_kernel_size\"") != 2 || cnum(cfg, "\"conv_group_size\"") != 16 ||
        cnum(cfg, "\"selector_rank\"") != 256 || cnum(cfg, "\"selector_top_k\"") != 16 || !strstr(cfg, "\"is_causal\": true"))
        die("draft %s: not a DFlash2 draft of this geometry (block 8, 5 layers, 16 over 2 heads of 128, selector 256)", id);
    if (strstr(cfg, "\"final_logit_softcapping\": null") == NULL) die("draft %s: logit softcapping is not supported", id);
    const char *t = strstr(cfg, "\"target_layer_ids\"");
    if (!t || !(t = strchr(t, '['))) die("draft %s: no target_layer_ids", id);
    for (int k = 0; k < DL; k++) {
        while (*t && !(*t >= '0' && *t <= '9')) t++;
        dtl[k] = (int)strtol(t, (char **)&t, 10);
        if (dtl[k] < 0 || dtl[k] >= NL - 1 || (k && dtl[k] <= dtl[k - 1])) die("draft %s: target layers must ascend below %d", id, NL - 1);
    }
    deps = (float)cnum(cfg, "\"rms_norm_eps\""); dbase = (float)cnum(cfg, "\"rope_theta\"");
    if (!(deps > 0) || !(dbase > 0)) die("draft %s: no rms_norm_eps or rope_theta", id);
    // every tensor BF16 of the expected shape
#define DT(var, k, n, ...) do { if (!(var = tn(__VA_ARGS__)) || var->ty != 30 || var->ne[0] != (k) || var->ne[1] != (n)) die("draft %s: tensor %s missing or not BF16 [%d, %d]", id, #var, (int)(n), (int)(k)); } while (0)
    int I = 0;
    for (int l = 0; l < DL; l++) {
        DLayer *L = &Dl[l];
        Ten *g = tn("df.layers.%d.mlp.gate_proj.weight", l);
        if (!I && g) I = (int)g->ne[1];
        DT(L->ak, D, 512, "df.layers.%d.attention_conv.kernel_projection.weight", l); DT(L->ab, D, 2, "df.layers.%d.attention_conv.base_kernel", l);
        DT(L->mk, D, 512, "df.layers.%d.mlp_conv.kernel_projection.weight", l); DT(L->mb, D, 2, "df.layers.%d.mlp_conv.base_kernel", l);
        if (L->ab->ne[2] != 2 || L->mb->ne[2] != 2) die("draft %s: convolution kernels are not [2, 2, %d]", id, D);
        DT(L->q, D, D, "df.layers.%d.self_attn.q_proj.weight", l); DT(L->k, D, 256, "df.layers.%d.self_attn.k_proj.weight", l);
        DT(L->v, D, 256, "df.layers.%d.self_attn.v_proj.weight", l); DT(L->o, D, D, "df.layers.%d.self_attn.o_proj.weight", l);
        DT(L->qn, 128, 1, "df.layers.%d.self_attn.q_norm.weight", l); DT(L->kn, 128, 1, "df.layers.%d.self_attn.k_norm.weight", l);
        DT(L->g, D, I, "df.layers.%d.mlp.gate_proj.weight", l); DT(L->u, D, I, "df.layers.%d.mlp.up_proj.weight", l);
        DT(L->d, I, D, "df.layers.%d.mlp.down_proj.weight", l);
        DT(dinw[l], D, 1, "df.layers.%d.input_layernorm.weight", l); DT(dpnw[l], D, 1, "df.layers.%d.post_attention_layernorm.weight", l);
    }
    if (I <= 0 || I % 32) die("draft %s: bad intermediate size", id);
    DT(dfc, DCAP, D, "df.fc.weight"); DT(dhnw, D, 1, "df.hidden_norm.weight"); DT(dfnw, D, 1, "df.norm.weight");
    DT(dsp, D, 256, "df.candidate_selector.hidden_projection.weight");
    DT(dpc, 256, NV, "df.candidate_selector.predecessor_codebook"); DT(dsc, 256, NV, "df.candidate_selector.successor_codebook");
#undef DT
    q4_dflash = 1;
}
// The draft's weights move to scratch and its file is unmapped: its projections quantized (see dq8), the rest as
// stored, its norms also as F32 (for rms).
static Ten *dproj(int i) { // its projections, i < 13 * DL + 2
    DLayer *L = &Dl[i / 13 < DL ? i / 13 : 0];
    Ten *c[13] = {L->ak, L->q, L->k, L->v, L->o, L->mk, L->g, L->u, L->d, L->ab, L->mb, L->qn, L->kn};
    return i < 13 * DL ? c[i % 13] : i == 13 * DL ? dfc : i == 13 * DL + 1 ? dsp : i == 13 * DL + 2 ? dpc : dsc;
}
enum { DTEN = 13 * DL + 4 };
// A projection the matvecs read (0: kept BF16): 2 as af4g64, Splash's 4-bit draft (its GgufPreparation gives every
// block projection of its drafts, the context projection fc and k, v included), which the decode tiles decode, in
// fragments of up to 64 rows over a prompt's (q4_commit); 1 as Q8_0 where K is not whole 256s, or with LISA_DRAFTQ8=1.
static int dq8(int i) {
    if (i >= 13 * DL + 2) return 0;
    if (i < 13 * DL && i % 13 >= 9) return 0;
    return dproj(i)->ne[0] % 256 == 0 && !getenv("LISA_DRAFTQ8") ? 2 : 1;
}
static size_t dbytes(Ten *t, int q) { return ((size_t)(q == 2 ? t->ne[0] / 64 * 36 : q ? t->ne[0] / 32 * 34 : t->ne[0] * 2) * t->ne[1] * t->ne[2] + 255) & ~255ull; }
// 32768 values of a BF16 tensor (ctx) as af4g64 blocks (MLX's affine 4-bit quantization in groups of 64, which
// Splash's GgufPreparation gives its drafts): scale (max - min) / 15 and bias min, both as half, codes rounded against
// the halves.
static void bf16_af4(void *ctx, size_t blk) {
    Ten *t = ctx;
    const uint16_t *x = (const uint16_t *)(fmap[dslot] + fdat[dslot] + t->q8) + blk * 32768;
    uint8_t *o = (uint8_t *)host(t->off) + blk * 512 * 36;
    size_t n = (size_t)t->ne[0] * t->ne[1] - blk * 32768;
    for (size_t b = 0; b < (n < 32768 ? n : 32768) / 64; b++, x += 64, o += 36) {
        float v[64], lo, hi;
        for (int i = 0; i < 64; i++) { uint32_t u = (uint32_t)x[i] << 16; memcpy(&v[i], &u, 4); }
        lo = hi = v[0];
        for (int i = 1; i < 64; i++) { lo = fminf(lo, v[i]); hi = fmaxf(hi, v[i]); }
        const _Float16 hs = (_Float16)((hi - lo) / 15), hb = (_Float16)lo;
        const float s = (float)hs, bias = (float)hb;
        memcpy(o, &hs, 2); memcpy(o + 2, &hb, 2);
        uint8_t c[64];
        for (int i = 0; i < 64; i++) { int q = s > 0 ? (int)lrintf((v[i] - bias) / s) : 0; c[i] = (uint8_t)(q < 0 ? 0 : q > 15 ? 15 : q); }
        for (int l = 0; l < 32; l++) o[4 + l] = c[l] | c[32 + l] << 4;
    }
}
static void bf16_q8(void *ctx, size_t blk) { // 32768 values of a BF16 tensor (ctx) as Q8_0 blocks
    Ten *t = ctx;
    const uint16_t *x = (const uint16_t *)(fmap[dslot] + fdat[dslot] + t->q8) + blk * 32768;
    uint8_t *o = (uint8_t *)host(t->off) + blk * 1024 * 34;
    size_t n = (size_t)t->ne[0] * t->ne[1] - blk * 32768;
    for (size_t b = 0; b < (n < 32768 ? n : 32768) / 32; b++, x += 32, o += 34) {
        float v[32], m = 0;
        for (int i = 0; i < 32; i++) { uint32_t u = (uint32_t)x[i] << 16; memcpy(&v[i], &u, 4); m = fmaxf(m, fabsf(v[i])); }
        const float d = m / 127, id = d > 0 ? 1 / d : 0;
        const _Float16 h = (_Float16)d;
        memcpy(o, &h, 2);
        for (int i = 0; i < 32; i++) o[2 + i] = (uint8_t)(int8_t)lrintf(v[i] * id);
    }
}
static void f32_of(uint64_t y, Ten *w) {
    const uint16_t *x = (const uint16_t *)(fmap[w->f] + fdat[w->f] + w->off);
    float *o = host(y);
    for (int i = 0; i < (int)w->ne[0]; i++) { uint32_t u = (uint32_t)x[i] << 16; memcpy(&o[i], &u, 4); }
}
static void draft_move(void) {
    for (int l = 0; l < DL; l++) { Dl[l].in = alloc(D * 4); f32_of(Dl[l].in, dinw[l]); Dl[l].pn = alloc(D * 4); f32_of(Dl[l].pn, dpnw[l]); }
    dhn = alloc(D * 4); f32_of(dhn, dhnw); dfn = alloc(D * 4); f32_of(dfn, dfnw);
    for (int i = 0; i < DTEN; i++) {
        Ten *t = dproj(i);
        const int q = dq8(i);
        const uint64_t src = t->off;
        t->off = alloc(dbytes(t, q)); t->f = -1;
        if (!q) { memcpy(host(t->off), fmap[dslot] + fdat[dslot] + src, (size_t)t->ne[0] * t->ne[1] * t->ne[2] * 2); continue; }
        t->q8 = src; // the source while converting
        dispatch_apply_f(((size_t)t->ne[0] * t->ne[1] + 32767) / 32768, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), t, q == 2 ? bf16_af4 : bf16_q8);
        t->q8 = 0; t->ty = q == 2 ? 40 : 8;
    }
    gpu_begin(); for (int i = 0; i < DTEN; i++) if (dq8(i)) img_make(dproj(i)); gpu_wait(gpu_submit()); // the decode tiles
    munmap(fmap[dslot], fsz[dslot]); fmap[dslot] = 0; fsz[dslot] = 0;
}

void q4_load(const char *model, int nsess, int ctx, const char *draft) {
    gguf_open(model);
    if (draft) draft_load(draft);
    if (kvi("qwen4exp.embedding_length") != D || kvi("qwen4exp.block_count") != NL + 1 || kvi("qwen4exp.expert_count") != 256 ||
        kvi("qwen4exp.hyper_connection.count") != 4 || kvi("qwen4exp.hyper_connection.low_rank") != 256 || kvi("qwen4exp.ssm.state_size") != 128)
        die("unsupported checkpoint geometry");
    eps = kvf("qwen4exp.attention.layer_norm_rms_epsilon"); rbase = kvf("qwen4exp.rope.freq_base");
    if (kvi("qwen4exp.attention.indexer.top_k") != 2048 || kvi("qwen4exp.attention.indexer.head_count") != 4 || kvi("qwen4exp.attention.indexer.key_length") != 128)
        die("unsupported QSA geometry");
    uint64_t n; const uint8_t *rec = kva("qwen4exp.attention.recurrent_layers", &n);
    int nr = 0, na = 0;
    for (int l = 0; l <= NL; l++) {
        Layer *L = &Ls[l];
        L->rec = l < NL && rec[l]; L->idx = L->rec ? nr++ : na++;
#define T_(f, name) L->f = tn("blk.%d." name, l)
        T_(an, "hc_attn_norm.weight"); T_(adi, "hc_attn_down_inject.weight"); T_(au, "hc_attn_up.weight");
        T_(fn, "hc_ffn_norm.weight"); T_(fdi, "hc_ffn_down_inject.weight"); T_(fu, "hc_ffn_up.weight");
        T_(qkvz, "attn_qkv_gate.weight"); T_(ba, "ssm_beta_alpha.weight"); T_(cw, "ssm_conv1d.weight"); T_(dt, "ssm_dt.bias");
        T_(ssa, "ssm_a"); T_(sn, "ssm_norm.weight"); T_(so, "ssm_out.weight");
        T_(q, "attn_q.weight"); T_(k, "attn_k.weight"); T_(v, "attn_v.weight"); T_(o, "attn_output.weight");
        T_(qn, "attn_q_norm.weight"); T_(kn, "attn_k_norm.weight");
        T_(gi, "ffn_gate_inp.weight"); T_(gsi, "ffn_gate_inp_shexp.weight"); T_(ge, "ffn_gate_exps.weight"); T_(ue, "ffn_up_exps.weight");
        T_(de, "ffn_down_exps.weight"); T_(gs, "ffn_gate_shexp.weight"); T_(us, "ffn_up_shexp.weight"); T_(ds, "ffn_down_shexp.weight");
        T_(ixq, "indexer.q_proj.weight"); T_(ixk, "indexer.k_proj.weight"); T_(ixqn, "indexer.q_norm.weight"); T_(ixkn, "indexer.k_norm.weight");
        if (!L->adi || !L->ge || (L->rec ? !L->qkvz : !L->q || !L->ixk)) die("layer %d: missing tensors", l);
    }
    meh = tn("blk.40.nextn.eh_proj.weight"); menorm = tn("blk.40.nextn.enorm.weight"); mhnorm = tn("blk.40.nextn.hnorm.weight");
    mhn = tn("blk.40.nextn.hc_head_norm.weight"); mhd = tn("blk.40.nextn.hc_head_down.weight"); mhu = tn("blk.40.nextn.hc_head_up.weight");
    if (!meh || !mhu) die("MTP block missing");
    temb = tn("token_embd.weight"); tout = tn("output.weight");
    hn = tn("output_hc_norm.weight"); hd = tn("output_hc_down.weight"); hu = tn("output_hc_up.weight");
    pk = tn("blk.1.ple_key.weight"); pv = tn("blk.1.ple_value.weight"); pnk = tn("blk.1.ple_norm_key.weight");
    pnq = tn("blk.1.ple_norm_query.weight"); pnc = tn("blk.1.ple_norm_conv.weight"); pcw = tn("blk.1.ple_conv1d.weight");
    ptab = tn("per_layer_token_embd.weight");
    if (!ptab || !pk) die("PLE tensors missing");

    // Q8_0 projections of the prompt path get planes for the int8 matrix units (mmq8), filled on first use
    Ten *q8t[64 * 24]; int nq8 = 0; size_t q8b = 0;
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        Ten *c[] = {L->adi, L->au, L->fdi, L->fu, L->qkvz, L->ba, L->so, L->q, L->k, L->v, L->o, L->ixq, L->ixk, L->gi, L->gsi, L->gs, L->us, L->ds};
        for (int i = 0; i < (int)(sizeof c / sizeof *c); i++)
            if (c[i] && c[i]->ty == 8) { q8t[nq8++] = c[i]; q8b += ((size_t)c[i]->ne[0] * ((c[i]->ne[1] + 63) & ~63) * 34 / 32 + 64 * 2 + 255) & ~255ull; }
    }
    Ten *c1[] = {pk, pv};
    for (int i = 0; i < 2; i++) if (c1[i]->ty == 8) { q8t[nq8++] = c1[i]; q8b += ((size_t)c1[i]->ne[0] * ((c1[i]->ne[1] + 63) & ~63) * 34 / 32 + 64 * 2 + 255) & ~255ull; }
    nrec = nr;
    // Splash's GGUF image of every quantized projection, for the decode matrix tile
    Ten *imt[64 * 24]; int nim = 0; size_t imb = 0;
    for (int l = 0; l <= NL; l++) {
        Layer *L = &Ls[l];
        Ten *c[] = {L->adi, L->au, L->fdi, L->fu, L->qkvz, L->ba, L->so, L->q, L->k, L->v, L->o, L->ixq, L->ixk, L->gs, L->us, L->ds, L->ge, L->ue, L->de};
        for (int i = 0; i < (int)(sizeof c / sizeof *c); i++) if (c[i] && img_bytes(c[i])) { imt[nim++] = c[i]; imb += img_bytes(c[i]); }
    }
    Ten *ch[] = {tout, hd, hu, meh, mhd, mhu, pk, pv}; // and the PLE projections, BF16 (as Splash's image of them)
    for (int i = 0; i < 8; i++) if (ch[i] && img_bytes(ch[i])) { imt[nim++] = ch[i]; imb += img_bytes(ch[i]); }
    // memory: scratch, then the sessions, within the RAM budget (physical RAM - 8 GiB) less the mapped weights
    size_t F = 4, scratch = (size_t)nr * QD * SNAP * F + QD * 9 * 8192 * F + (size_t)TM * 300000 * F + 9 * (size_t)NV * F + (66 << 20) + q8b + (size_t)(TM + 8) * 16 * 256 * 2 + (size_t)(TM / 8 + 1) * (1 + 8 * 513) * 4 + (size_t)TM * 4 * F + imb;
    uint64_t mem; size_t ml = sizeof mem; sysctlbyname("hw.memsize", &mem, &ml, 0, 0);
    const size_t ringb = q4_dflash ? (size_t)DL * 2 * DRING * 128 * 2 : 0;
    size_t dscr = q4_dflash ? (size_t)TM * DCAP * F + (size_t)DB * 24576 * F + (2 * DL + 2) * (D * F + 256) + (64 << 10) : 0;
    for (int i = 0; q4_dflash && i < DTEN; i++) {
        dscr += dbytes(dproj(i), dq8(i));
        if (dq8(i)) { Ten t = *dproj(i); t.ty = dq8(i) == 2 ? 40 : 8; dscr += img_bytes(&t); } // and its image (draft_move)
    }
    scratch += dscr;
    double avail = (double)mem - 8.0 * (1 << 30) - (double)fsz[0] - (double)(dslot == 1 ? 0 : fsz[1]) - scratch;
    if (avail > (double)gpu_max_buffer() - scratch) avail = (double)gpu_max_buffer() - scratch; // one buffer holds all
    size_t fixed = (size_t)nr * SNAP * F + 9 * 8192 * F + (size_t)na * 512 * F + 4 * D * F + (64 << 10) + 2 * ringb;
    size_t per_tok = 4 + (size_t)na * kv_bytes() * 2 + (size_t)na * 128 * F / 4 + 64 * F / 4;
    int cmax = (int)kvi("qwen4exp.context_length");
    long fit = (long)((avail / nsess - fixed) / per_tok) & ~255l;
    if (!ctx) ctx = fit < 131072 ? (int)fit : 131072; // longer only when asked: every session reserves its whole context
    if (ctx < 256 || ctx > cmax || (long)ctx > fit) die("%d sessions of %d tokens do not fit the RAM budget (at most %ld each)", nsess, ctx, fit);
    q4_ctx = ctx = (ctx + 255) & ~255;
    size_t off = 0; uint64_t *o = lay;
#define AT(i, n) (o[i] = off, off += ((size_t)(n) + 255) & ~255ull)
    AT(0, (ctx + 16) * 4); AT(1, (size_t)nr * 32 * 16384 * F); AT(2, (size_t)nr * 3 * 12288 * F); AT(3, 9 * 8192 * F);
    AT(4, (size_t)na * 512 * F); AT(5, (size_t)na * ctx * kv_bytes()); AT(6, (size_t)na * ctx * kv_bytes()); AT(7, (size_t)na * (ctx / 4) * 128 * F);
    AT(8, 4 * D * F); // the MTP residual row of the session's pending draft
    AT(9, ringb); AT(10, ringb); // the DFlash2 draft's keys and values
    sess_stride = off; nattn = na;
    scratch += (size_t)64 * (ctx / 4) * F; // QSA scores of 64 rows
    void *files[2] = {fmap[0], fmap[1]}; size_t sizes[2] = {fsz[0], fsz[1]};
    uint64_t base = gpu_init(files, sizes, fmap[1] && dslot != 1 ? 2 : 1, scratch + (size_t)nsess * sess_stride); // not the draft's file
    ops_init(base, TM);
#define AL(x, n) G.x = alloc((size_t)(n) * 4)
    AL(u, TM * 4 * D); AL(o2, TM * D); AL(xs, (TM * 9 + 32) * D); AL(gb, TM * 8 * 512); AL(ub, TM * 8 * 512); AL(pos, TM * 9); AL(tb, 1 + 3 * (TM * 9 / 32 + 257));
    AL(res, TM * 4 * D); AL(xn, TM * 4 * D); AL(li, TM * 260); AL(mix, TM * D); AL(qkvz, TM * 12288); AL(ba, TM * 64);
    AL(kb, TM * 512); AL(vb, TM * 512); AL(go, TM * 4096); AL(qr, TM * 4096); AL(rl, TM * 256); AL(sg, TM); AL(ids, TM * 9);
    AL(wts, TM * 9); AL(act, TM * 9 * 512); AL(ash, TM * 512); AL(ye, TM * 9 * D); AL(ysh, TM * D); AL(mixh, TM * D / 2); AL(xnh, 64 * 4 * D / 2); AL(goh, TM * 4096 / 2); AL(lih, TM * 260 / 2); AL(acth, TM * 9 * 512 / 2); AL(ashh, TM * 512 / 2); AL(pe, TM * D);
    AL(pkey, TM * 4 * D); AL(pval, TM * D); AL(pkn, TM * 4 * D); AL(pqn, TM * 4 * D); AL(pg, TM * 4 * D); AL(pn, TM * 4 * D);
    AL(apart, QD * 16 * 9 * 258); AL(hpart, QD * 16 * 32 * 258); AL(ind, 8); AL(psrc, QD * 9 + 16); AL(lg, QD * NV); AL(hc, 70); AL(snap, (size_t)nr * QD * SNAP); AL(psnap, QD * 9 * 8192); AL(vout, QD); AL(cat, TM * 4 * 2 * D);
    AL(mres, TM * 4 * D); AL(ixr, TM * 128); AL(ixq, TM * 512); AL(score, (size_t)64 * (ctx / 4)); AL(sel, TM * 2053); AL(qh, (TM + 8) * 16 * 256 / 2); AL(alist, (TM / 8 + 1) * (1 + 8 * 513));
    AL(hrow[0], 8 * 4 * D); AL(hrow[1], 8 * 4 * D); AL(hids, 16 * 64); AL(rinv, 64 * 4); AL(rinvp, TM * 4); AL(gdp, TM * (2048 * 2 + 4096 + 64)); AL(smp, 8 * 64); AL(pkv, 64 * 16); AL(pki, 64 * 16); // each session's sampler (q4_sampler), sessions 0 to 63
    for (int l = 0; l < NL; l++) Ls[l].au->q8mix = Ls[l].fu->q8mix = Ls[l].au->ty == 8 && Ls[l].fu->ty == 8;
    // each hyper-connection mix's injection weights (its down weight's rows 256 to 259) in F32, as Splash keeps them
    for (int l = 0; l <= NL; l++) {
        Ten *hd[2] = {Ls[l].adi, Ls[l].fdi};
        for (int k = 0; k < 2; k++) {
            Ten *t = hd[k];
            if (!t || t->ty != 8 || t->ne[1] != 260 || t->ne[0] != 4 * D) continue;
            const uint8_t *b = fmap[t->f] + fdat[t->f] + t->off + 256L * rowb(t);
            float *o = host(t->inj = alloc(4L * 4 * D * 4));
            for (long i = 0; i < 4L * 4 * D; i++) { // Q8_0: a half scale and 32 int8 a block of 32
                const uint8_t *blk = b + i / 32 * 34;
                uint16_t h; memcpy(&h, blk, 2);
                o[i] = (float)*(const __fp16 *)&h * (float)(int8_t)blk[2 + i % 32];
            }
        }
    }
    gpu_begin(); for (int i = 0; i < nim; i++) img_make(imt[i]); gpu_wait(gpu_submit());
    for (int l = 0; l < NL; l++) { // F32 routers of BF16 values as BF16 rows (Splash's NarrowToBfloat16)
        Layer *L = &Ls[l];
        if (L->gi->ty || L->gsi->ty || L->gi->ne[0] != D || L->gi->ne[1] != 256) continue;
        const uint32_t *g = (const uint32_t *)(fmap[L->gi->f] + fdat[L->gi->f] + L->gi->off), *gs = (const uint32_t *)(fmap[L->gsi->f] + fdat[L->gsi->f] + L->gsi->off);
        int exact = 1;
        for (long i = 0; i < 256L * D && exact; i++) exact = !(g[i] & 0xFFFF);
        for (long i = 0; i < D && exact; i++) exact = !(gs[i] & 0xFFFF);
        if (!exact) continue;
        L->gib = alloc(257 * (size_t)D * 2);
        uint16_t *o = host(L->gib);
        for (long i = 0; i < 256L * D; i++) o[i] = (uint16_t)(g[i] >> 16);
        for (long i = 0; i < D; i++) o[256L * D + i] = (uint16_t)(gs[i] >> 16);
    }
    for (int i = 0; i < nq8; i++) q8t[i]->q8 = alloc((size_t)q8t[i]->ne[0] * ((q8t[i]->ne[1] + 63) & ~63) * 34 / 32 + 64 * 2);
    if (q4_dflash) {
        AL(dh, DB * D); AL(dn, DB * D); AL(ddy, DB * 512); AL(dc, DB * D); AL(dq, DB * D); AL(dk, DB * 256); AL(dv, DB * 256);
        AL(dat, DB * D); AL(dpo, DB * D); AL(dr, DB * D); AL(dmi, DB * Dl[0].g->ne[1]); AL(dnh, 16 * D / 2); AL(dch, 16 * D / 2); AL(dhh, 64 * D / 2); AL(dxh, 64 * DCAP / 2); AL(dath, 16 * D / 2); AL(dmih, 16 * Dl[0].g->ne[1] / 2); AL(dsel, DB * 256); AL(dci, DB * 16); AL(dcv, DB * 16); AL(dlse, DB); AL(dtop, DB * 32 * 34); AL(dprob, DB);
        AL(dcap, (size_t)TM * DCAP); AL(dedg, 7 * 256); AL(ixs, (size_t)na * 16 * 128); AL(tmv, 32); AL(tid, 16); AL(ttr, 96); AL(tres, 32);
        AL(tq, (size_t)2 * nr * QD * 12288); AL(tba, (size_t)nr * QD * 64); AL(gpt, 3 * nr * 2);
        AL(gkv, (size_t)2 * nr * QD * 6208); AL(gft, 2 * nr * 5 * 2); AL(ixn, 2 * NL);
        for (int l = 0; l < NL; l++) if (!Ls[l].rec) ((uint64_t *)host(G.ixn))[Ls[l].idx] = ga(Ls[l].ixkn), nix++; // ixkey's norms by layer
        for (int p = 0; p < 2; p++) for (int i = 0; i < nr; i++) { // gdnt's tape table, by tape and layer (see gdnt)
            uint64_t *t = (uint64_t *)host(G.gft) + (p * nr + i) * 5;
            t[0] = G.gkv + ((uint64_t)p * nr + i) * QD * 6208 * 4; t[1] = G.gkv + ((uint64_t)(1 - p) * nr + i) * QD * 6208 * 4;
            t[2] = G.tq + ((uint64_t)(1 - p) * nr + i) * QD * 12288 * 4; t[3] = G.tid; t[4] = G.tres + DW_KEPT * 4;
        }
        for (int l = 0; l < NL; l++) if (Ls[l].rec) { // gdnfold's table: each recurrent layer's conv w, dt bias and A
            uint64_t *t = (uint64_t *)host(G.gpt) + 3 * Ls[l].idx;
            t[0] = ga(Ls[l].cw); t[1] = ga(Ls[l].dt); t[2] = ga(Ls[l].ssa);
        }
        draft_move();
    }
    uint64_t s0 = alloc((size_t)nsess * sess_stride);
    G.tok = s0 + o[0]; G.S = s0 + o[1]; G.cs = s0 + o[2]; G.ph = s0 + o[3]; G.ring = s0 + o[4]; G.K = s0 + o[5]; G.V = s0 + o[6]; G.pool = s0 + o[7]; G.hm = s0 + o[8]; G.dK = s0 + o[9]; G.dV = s0 + o[10];
    uint64_t *hc = host(G.hc), m; const uint8_t *a;
    a = kva("qwen4exp.ple.layer_multipliers", &m); memcpy(hc, a, 3 * 8);
    a = kva("qwen4exp.ple.head_offsets", &m); memcpy(hc + 3, a, 16 * 8);
    a = kva("qwen4exp.ple.head_vocab_sizes", &m); memcpy(hc + 19, a, 16 * 8);
    tok_init();
}

// The chat template of the Qwen 4 GGUF, as data (see include/lisa.h).
static const char *const q4_efforts[] = {"high", "xhigh", "low", "off", NULL};
const lisa_chat q4_chat = {
    .name = "Qwen 4 35B-A3B",
    .ctx_max = 1048576,
    .start = "",
    .open = {"<|im_start|>system\n", "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_start|>tool\n"},
    .close = {"<|im_end|>\n", "<|im_end|>\n", "\n", "\n<|im_end|>\n"},
    .think_open = "<think>",
    .think_close = "</think>",
    .efforts = q4_efforts,
    .effort = "Reasoning effort is set to %s.",
    .tools_intro = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided "
                   "with function signatures within <tools></tools> XML tags:\n<tools>\n",
    .tools_outro = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function="
                   "{function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    .tools_spaced = 1,
    .tool_style = LISA_TOOLS_XML,
    .tool_open = "<tool_call>",
    .tool_close = "</tool_call>",
    .sampler = {.temperature = 0, .top_p = 1},
};

