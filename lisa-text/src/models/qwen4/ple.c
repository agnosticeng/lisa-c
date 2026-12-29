// lisa-text: the per-layer n-gram embedding (PLE), its table gathered on the host.
#include "model.h"
#include <dispatch/dispatch.h>
#include <sys/mman.h>

// The table's rows are gathered on the host, from the mapped file into G.prow, when the forward's submission is queued:
// every earlier submission has completed then, so the tokens the GPU picked or a tree laid are there. The GPU never reads
// the table, which therefore is not wired: its bytes (11.5 GB in IQ4_NL, 41 in bf16) stay in the page cache, or on the disk where it does not hold them. A job's rows live in a ring of G.prow that
// holds the open and the held submissions' forwards.
#ifdef __linux__
// Linux reads the start alone of a range it is told will be needed: threads fault the whole table in, behind the first
// tokens. A row it does not hold yet has its 16 places read at once, not one after the other (gather).
#include <pthread.h>
#include <stdatomic.h>
enum { WARMERS = 4, WARM_STEP = 4 << 20, HOST_PAGE = 4096 };
static atomic_int warming; static pthread_t warmer[WARMERS];
static void *warm(void *arg) {
    const size_t n = (size_t)rowb(W.ptab) * (size_t)W.ptab->ne[1], part = n / WARMERS, i = (size_t)(uintptr_t)arg, end = i == WARMERS - 1 ? n : (i + 1) * part;
    const uintptr_t at = (uintptr_t)data(W.ptab);
    for (size_t b = i * part; b < end && warming; b += WARM_STEP) madvise((void *)((at + b) & ~(uintptr_t)(HOST_PAGE - 1)), WARM_STEP < end - b ? WARM_STEP : end - b, MADV_POPULATE_READ);
    return NULL;
}
void ple_warm(void) { warming = 1; for (int i = 0; i < WARMERS; i++) if (pthread_create(&warmer[i], NULL, warm, (void *)(uintptr_t)i)) warmer[i] = 0; }
static void warm_end(void) { if (!warming) return; warming = 0; for (int i = 0; i < WARMERS; i++) if (warmer[i]) pthread_join(warmer[i], NULL); }
static void soon(const uint8_t *p, size_t n) { const uintptr_t a = (uintptr_t)p & ~(uintptr_t)(HOST_PAGE - 1); madvise((void *)a, (uintptr_t)p + n - a, MADV_WILLNEED); }
#else
static void warm_end(void) {}
static void soon(const uint8_t *p, size_t n) { (void)p; (void)n; }
#endif
typedef struct { uint64_t rows, to; int T; } Job;
static Job job[64]; static int njob, ring;
// A verify's rows come from trees a submission laid on the GPU (ple_after, its ticket): the gather reads them, so the
// forward is cut before the embeddings. What precedes them (the first block) is a submission of its own, which runs
// while the host gathers; Splash runs the same dispatches beside its host step (EventStep::beside).
int ple_after = -1;
void ple_reset(void) { warm_end(); memset(job, 0, sizeof job); njob = ring = 0; ple_after = -1; }
static void gather(void *ctx, size_t part) { // 64 rows
    const Job *j = ctx;
    const int *rt = host(j->rows);
    const uint8_t *head = (const uint8_t *)rt - ROWS_HDR; // a tree's rows hold their depth and their ancestors (prelude.h)
    const int tree = *(const int *)head;
    const uint32_t *node = (const uint32_t *)(head + ROWS_TREE);
    const uint64_t *hash = host(G.hc); // the context's multipliers, the heads' offsets and vocabularies
    const uint8_t *table = data(W.ptab); const size_t bytes = (size_t)rowb(W.ptab);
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
        const uint8_t *from[16];
        for (int h = 0; h < 16; h++) {
            uint64_t mixed = ctxt[0] * hash[0] ^ ctxt[1] * hash[1];
            if (h >= 8) mixed ^= ctxt[2] * hash[2];
            soon(from[h] = table + (mixed % hash[19 + h] + hash[3 + h]) * bytes, bytes);
        }
        for (int h = 0; h < 16; h++) memcpy((uint8_t *)host(j->to) + ((size_t)t * 16 + h) * bytes, from[h], bytes);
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
    run(key("ple_rows %d", W.ptab->ty), (A){.p = {j->to, G.pe}}, GRID(T, 1, 1, 128));
    proj('a', W.pk, T, G.pe, G.pkey, 0, 4 * D, 0);
    proj('a', W.pv, T, G.pe, G.pval, 0, D, 0);
    const struct { uint32_t rows, hidden, streams, taps, dilation, write_history, tree, sequences, fold_rows; } p = {T, D, 4, 4, 3, 0, 0, 0, 0};
    SP("ngram_embedding_gate", GRID(T, 1, 1, 256), p, G.pkey, G.pval, G.res, ga(W.pnk), ga(W.pnq), ga(W.pnc), G.pg, G.pn);
    A a = {.p = {G.pn, G.pg, ga(W.pcw), G.ph, G.res, q4_verifying && !q4_tree ? G.psnap : 0, G.cap + gcell}, .i = {T, [9] = (int)(capb / 4)}};
    for (int k = 0; k < nlane && !q4_verifying; k++) if (cap_at[k]) a.i[1 + k] = lane[k].first + cap_at[k]; // each lane's captured row
    if (W.pcw->ty != 1 && W.pcw->ty != 30) fatal("%s: unsupported tensor type %d", W.pcw->name, W.pcw->ty);
    run(key("ple_conv %d", W.pcw->ty), a, GRID(32, 1, 1, 256));
}
