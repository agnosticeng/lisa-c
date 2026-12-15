// lisa-core: the per-layer n-gram embedding (PLE), its table gathered on the host.
#include "model.h"
#include <dispatch/dispatch.h>

// PLE n-gram embedding into the streams (before layer 1), as Splash's (Qwen4ExpTarget::addPrefillLayer's ple): each
// row's 16 n-gram table rows gathered in bf16 (G.pe), the key and value projections on the step's tiles (bf16 rows
// G.pkey [T][8192], G.pval [T][2048]), the gate (ngram_embedding_gate: the key, query and convolution norms, the gated
// values G.pg in F32 and the convolution inputs G.pn in bf16), then the dilated convolution onto the streams
// (ple_conv: ngram_embedding_conv's sums over the bf16 inputs, on lisa's history of them in F32).
typedef struct { uint32_t rows, hidden, streams, taps, dilation, write_history, tree, sequences, fold_rows; } SpNgram; // NgramEmbeddingParams
// The table's rows are gathered on the host (ple_gather), from the mapped file into G.prow, when the forward's
// submission is queued: every earlier submission has completed then, so the tokens the GPU picked or a tree laid are
// there. The GPU never reads the table, which therefore is not wired: 11.5 GB of the model's second shard stay in the
// page cache. A job's rows live in a ring of G.prow that holds the open and the held submissions' forwards.
typedef struct { uint64_t rows, dst; int T; } PleJob;
static PleJob pjob[64]; static int npjob, prcur;
// A verify's rows come from trees a submission laid on the GPU (ple_after, its ticket): the gather reads them, so the
// forward is cut before the embeddings. What precedes them (the first block) is a submission of its own, which runs
// while the host gathers; Splash runs the same dispatches beside its host step (EventStep::beside).
int ple_after = -1;
static void ple_gather_rows(const PleJob *j, int t0, int t1) {
    const int *rt = host(j->rows);
    const uint8_t *hd = (const uint8_t *)rt - ROWS_HDR; // the tree header (prelude.h: TON, TDEP, TANC)
    const int on = *(const int *)hd;
    const uint32_t *tr = (const uint32_t *)(hd + ROWS_TREE);
    const uint64_t *hc = host(G.hc);
    const uint8_t *tab = fmap[ptab->f] + fdat[ptab->f] + ptab->off;
    uint8_t *dst = host(j->dst);
    for (int t = t0; t < t1; t++) {
        const int s = rt[2 * t], pos = rt[2 * t + 1], dep = on ? (int)(tr[2 * t + 1] >> 16) : 0, base = pos - dep;
        const int *tok = (const int *)((const char *)host(G.tok) + (size_t)s * sess_stride);
        int64_t ctx[3] = {tok[on ? base + hd[16 + t * 16 + dep] : pos], Q4_EOS, Q4_EOS};
        int cut = 0;
        for (int k = 1; k < 3; k++) {
            const int q = pos - k;
            const int64_t u = q < 0 ? -1 : tok[on && q >= base ? base + hd[16 + t * 16 + (q - base)] : q];
            cut = cut || u < 0 || u == Q4_EOS; ctx[k] = cut ? Q4_EOS : u;
        }
        for (int h = 0; h < 16; h++) {
            uint64_t mixed = (uint64_t)ctx[0] * hc[0];
            for (int k = 1; k < (h < 8 ? 2 : 3); k++) mixed ^= (uint64_t)ctx[k] * hc[k];
            memcpy(dst + ((size_t)t * 16 + h) * 72, tab + (mixed % hc[19 + h] + hc[3 + h]) * 72, 72);
        }
    }
}
static void ple_gather_part(void *ctx, size_t i) { const PleJob *j = ctx; ple_gather_rows(j, (int)i * 64, (int)i * 64 + 64 < j->T ? (int)i * 64 + 64 : j->T); }
static void ple_gather(void *ctx) {
    const PleJob *j = ctx;
    if (j->T <= 64) ple_gather_rows(j, 0, j->T);
    else dispatch_apply_f((size_t)(j->T + 63) / 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ctx, ple_gather_part);
}
void ple(int T) {
    if (prcur + T > PRING) prcur = 0;
    PleJob *j = &pjob[npjob++ & 63];
    j->rows = rows_addr(); j->dst = G.prow + (uint64_t)prcur * PROWB; j->T = T; prcur += T;
    if (ple_after >= 0) { gpu_submit(); gpu_begin(); gpu_pre_after(ple_after); }
    gpu_precommit(ple_gather, j);
    RUN("ple_rows", 20, T, 1, 128, .p = {j->dst, G.pe});
    sp_proj('a', pk, T, G.pe, G.pkey, 0, 4 * D, 0, 0);
    sp_proj('a', pv, T, G.pe, G.pval, 0, D, 0, 0);
    const SpNgram np = {T, D, 4, 4, 3, 0, 0, 0, 0};
    const uint64_t gb[8] = {G.pkey, G.pval, G.res, ga(pnk), ga(pnq), ga(pnc), G.pg, G.pn};
    gpu_sp("ngram_embedding_gate", 0, 0, gb, 8, &np, sizeof np, 8, T, 1, 1, 256, 0);
#define CAPR(k) (!q4_verifying && (k) < nlane && q4_cap[k] ? lane_f[k] + q4_cap[k] : 0) // each lane's captured row
    RUN("ple_conv", 0, 32, 1, 256, .p = {G.pn, G.pg, ga(pcw), G.ph, G.res, q4_verifying && !q4_tree ? G.psnap : 0, G.cap + gcell}, .i = {T, CAPR(0), CAPR(1), CAPR(2), CAPR(3), CAPR(4), CAPR(5), CAPR(6), CAPR(7), (int)(capb / 4)});
#undef CAPR
    chk("ple_out", G.res, T * 4 * D);
}
