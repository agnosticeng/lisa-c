// lisa-text: the per-layer n-gram embedding (PLE), its table gathered on the host.
#include "model.h"
#include <dispatch/dispatch.h>

// The table's rows are gathered on the host, from the mapped file into G.prow, when the forward's submission is queued:
// every earlier submission has completed then, so the tokens the GPU picked or a tree laid are there. The GPU never reads
// the table, which therefore is not wired: its 11.5 GB stay in the page cache. A job's rows live in a ring of G.prow that
// holds the open and the held submissions' forwards.
typedef struct { uint64_t rows, to; int T; } Job;
static Job job[64]; static int njob, ring;
// A verify's rows come from trees a submission laid on the GPU (ple_after, its ticket): the gather reads them, so the
// forward is cut before the embeddings. What precedes them (the first block) is a submission of its own, which runs
// while the host gathers; Splash runs the same dispatches beside its host step (EventStep::beside).
int ple_after = -1;
void ple_reset(void) { memset(job, 0, sizeof job); njob = ring = 0; ple_after = -1; }
static void gather(void *ctx, size_t part) { // 64 rows
    const Job *j = ctx;
    const int *rt = host(j->rows);
    const uint8_t *head = (const uint8_t *)rt - ROWS_HDR; // a tree's rows hold their depth and their ancestors (prelude.h)
    const int tree = *(const int *)head;
    const uint32_t *node = (const uint32_t *)(head + ROWS_TREE);
    const uint64_t *hash = host(G.hc); // the context's multipliers, the heads' offsets and vocabularies
    const uint8_t *table = data(W.ptab);
    for (int t = (int)part * 64; t < j->T && t < (int)part * 64 + 64; t++) {
        const int pos = rt[2 * t + 1], depth = tree ? (int)(node[2 * t + 1] >> 16) : 0, base = pos - depth;
        const int *tok = sess_tokens(rt[2 * t]);
        const uint8_t *path = head + ROWS_ANC + t * 16;
        uint64_t ctxt[3];
        for (int k = 0, cut = 0; k < 3; k++) { // the token and the two before it, none past a turn's end
            const int q = pos - k, id = q < 0 ? Q4_EOS : tok[tree && q >= base ? base + path[q - base] : q];
            cut |= k && id == Q4_EOS;
            ctxt[k] = cut ? Q4_EOS : id < 0 ? Q4_IMAGE : (uint64_t)id;
        }
        for (int h = 0; h < 16; h++) {
            uint64_t mixed = ctxt[0] * hash[0] ^ ctxt[1] * hash[1];
            if (h >= 8) mixed ^= ctxt[2] * hash[2];
            memcpy((uint8_t *)host(j->to) + t * PROWB + h * 72, table + (mixed % hash[19 + h] + hash[3 + h]) * 72, 72);
        }
    }
}
static void gather_all(void *ctx) { dispatch_apply_f((size_t)(((Job *)ctx)->T + 63) / 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ctx, gather); }

// The embedding into the streams (before layer 1), as Splash's (Qwen4ExpTarget::addPrefillLayer's ple): the rows' table
// rows in bf16, their key and value projections, the gate (ngram_embedding_gate: the norms, the gated values G.pg in
// F32, the convolution inputs G.pn in bf16), then the dilated convolution onto the streams (ple_conv: Splash's
// ngram_embedding_conv over lisa's history of the inputs in F32).
void ple(int T) {
    if (ring + T > PRING) ring = 0;
    Job *j = &job[njob++ & 63];
    *j = (Job){row_table, G.prow + (uint64_t)ring * PROWB, T}; ring += T;
    if (ple_after >= 0) { gpu_submit(); gpu_begin(); }
    gpu_precommit(gather_all, j, ple_after);
    RUN("ple_rows 20", T, 1, 128, .p = {j->to, G.pe});
    proj('a', W.pk, T, G.pe, G.pkey, 0, 4 * D, 0);
    proj('a', W.pv, T, G.pe, G.pval, 0, D, 0);
    const struct { uint32_t rows, hidden, streams, taps, dilation, write_history, tree, sequences, fold_rows; } p = {T, D, 4, 4, 3, 0, 0, 0, 0};
    SP("ngram_embedding_gate", GRID(T, 1, 1, 256), p, G.pkey, G.pval, G.res, ga(W.pnk), ga(W.pnq), ga(W.pnc), G.pg, G.pn);
    A a = {.p = {G.pn, G.pg, ga(W.pcw), G.ph, G.res, q4_verifying && !q4_tree ? G.psnap : 0, G.cap + gcell}, .i = {T, [9] = (int)(capb / 4)}};
    for (int k = 0; k < nlane && !q4_verifying; k++) if (cap_at[k]) a.i[1 + k] = lane[k].first + cap_at[k]; // each lane's captured row
    run("ple_conv", a, GRID(32, 1, 1, 256));
}
