// lisa-text: a DFlash2 cycle: drafts, their trees, the target's verify and the kept rows, planned on the host and run
// whole on the GPU.
#include "engine.h"

// The draft proposes from the narrow tokens while the session's last 64 (its anchor among them) lie in them, from the
// wide ones while they lie in those, else from the whole vocabulary (Splash's DFlashDraft::step): 0, 1 or 2.
static int vocabulary(int s) {
    const int *tk = sess_tokens(s), p = S[s].len;
    int w = 0;
    for (int i = p > 63 ? p - 63 : 0; i <= p; i++)
        if (tk[i] >= Q4_DNARROW && tk[i] < Q4_DSPECIAL) { if (tk[i] >= Q4_DWIDE) return 2; w = 1; }
    return w;
}
static int room(int n, const int *sess, int more) { for (int i = 0; i < n; i++) if (S[sess[i]].len + 2 * Q4_VROWS + more + 4 > sess_ctx) return 0; return 1; }
// Sessions draft together, a lane each; more of them leave each lane too few rows for its draft's block to pay
int cycle_fits(int n, const int *sess) { return n <= LANES && room(n, sess, Q4_DBLOCK); }

// The host picks a cycle's rows before it runs, from the chances of the last cycle's trees and the step costs (Splash:
// nothing from the cycle's own drafts), then waits once, for the kept tokens.
int cycle(int n, const int *sess, int *out, int *nout) {
    // The last cycle's tail ran this one's draft layers (Splash's continuesDraftAhead) if these are its sessions in
    // their lanes, each as that cycle left it, and nothing was submitted since.
    static struct { int n, ticket, sess[LANES], ver[LANES], len[LANES]; } tail;
    int rows[LANES], lens[LANES], wide = 0, total = 0, laid, ahead = tail.n == n && gpu_last() == tail.ticket;
    struct Cycle c = {.n = n, .sess = sess, .rows = rows, .kept = nout, .cap = NARROW, .tail = -1, .t = {now()}};
    for (int i = 0; ahead && i < n; i++) ahead = tail.sess[i] == sess[i] && tail.ver[i] == S[sess[i]].ver && tail.len[i] == S[sess[i]].len;
    tail.n = 0;
    cycle_start();
    if (!ahead) { if (lg_ticket >= 0) gpu_wait(lg_ticket); else gpu_idle(); }
    c.t[1] = now();
    c.expect = choose_rows(n, sess, rows);
    if (n == 1) { const int left = S[*sess].upto - S[*sess].len; *rows = left < *rows ? left : *rows; if (*rows < 2) *rows = 2; }
    for (int i = 0; i < n; i++) {
        const int s = sess[i], w = vocabulary(s);
        total += rows[i]; lens[i] = S[s].len;
        if (rows[i] > NARROW) c.cap = WIDE;
        if (w > wide) wide = w; // one vocabulary a step: the widest a lane needs
    }
    if (forced.rows) c.cap = forced.cap;
    // Two parts, as Splash submits it (submitCommandPartsAsync): the drafts' and trees' goes, and the verify and its
    // commit are encoded while the GPU runs it. Several lanes' rows: the host chose how many, the GPU lays them by the
    // trees' estimates of this cycle (q4_dlay, Splash's draft_verify_rows): every lane its anchor, then the largest
    // estimates, the earlier lane first among equals, none past the lane cap.
    const int pooled = n > 1 && !checks.rows;
    gpu_begin(); q4_dbegin();
    q4_drafts(n, sess, lens, wide, ahead);
    for (int i = 0; i < n; i++) {
        const int s = sess[i], left = S[s].upto - lens[i];
        if (pooled) q4_dgrow(i, s, lens[i], left, estimates(s)); else q4_dlane(s, lens[i], rows[i], left, estimates(s));
    }
    if (pooled) q4_dgrown(n), q4_dlay(n, sess, lens, total, c.cap); else q4_dlaid();
    c.t[2] = now();
    c.trees = gpu_submit();
    gpu_begin(); q4_dverify(c.trees);
    laid = total;
    if (pooled) gpu_wait(c.trees), laid = q4_drows(rows); // the GPU runs the verify's first block meanwhile
    q4_dfinish();
    c.t[3] = now();
    c.verify = gpu_submit();
    if (room(n, sess, 2 * Q4_DBLOCK)) { // the cycle's tail: the next one's draft layers, while the host takes the results
        gpu_begin(); q4_dahead();
        c.tail = tail.ticket = gpu_submit(); tail.n = n;
    }
    gpu_wait(c.verify);
    c.t[4] = now();
    double passes = 0;
    for (int i = 0; i < n; i++) {
        const int s = sess[i], *o = q4_dcycle_out(i);
        if (!forced.rows && !forced.warm) observe_labels(s, i); // a measured or a warmup cycle teaches nothing (Splash's forcedStep)
        chances_keep(s, i);
        passes += (rows[i] + NARROW - 1) / NARROW * lens[i] / 1000.0;
        nout[i] = o[0];
        memcpy(out + i * LISA_STEP, o + 1, sizeof(int) * o[0]);
        S[s].len += o[0]; S[s].gpick = 1; S[s].draft = 0;
        tail.sess[i] = s; tail.ver[i] = S[s].ver; tail.len[i] = S[s].len;
    }
    c.total = total; c.ahead = ahead; c.price = step_price(n, total, c.cap) + history_cost * passes;
    if (!forced.rows) cycle_log(&c);
    // the context cost learns from the whole call, as the table's points are timed, but for the wait of a cycle that
    // follows a prompt: that is the prompt's time
    if (!forced.rows && !forced.warm && laid == total) observe_wall(n, total, c.cap, passes, 1000 * (now() - c.t[!ahead]));
    return 0;
}

#ifdef LISA_CHECKS
#include <signal.h>
// By a cycle's lanes: cycles, rows, tokens kept, expected, predicted ms, wall, GPU time, then its phases: wait before,
// plan and drafts' encode, verify's encode, wait.
static double sums[LANES + 1][11];
static FILE *logits;
static void report(void) {
    for (int n = 1; n <= LANES; n++) {
        const double *s = sums[n], k = s[0];
        if (k) fprintf(stderr, "cycles of %d lane%s: %.0f, %.1f rows, %.2f tokens (%.2f expected), %.2f ms (%.2f predicted, history %.2f), gpu %.2f, %.0f tok/s; wait before %.3f, plan %.3f, encode %.3f, wait %.3f\n",
                       n, n > 1 ? "s" : "", k, s[1] / k, s[2] / k, s[3] / k, s[5] / k, s[4] / k, history_cost, s[6] / k, 1000 * s[2] / s[5], s[7] / k, s[8] / k, s[9] / k, s[10] / k);
    }
}
static void stopped(int sig) { (void)sig; exit(0); }
void cycle_clear(void) { memset(sums, 0, sizeof sums); }
void cycle_start(void) {
    static int started;
    if (started++) return;
    if (checks.stat) { atexit(report); signal(SIGTERM, stopped); } // a stopped server prints them too
    if (checks.vlog) logits = fopen(checks.vlog, "wb");
    if (!checks.force) return;
    FILE *f = fopen(checks.force, "r"); int m = 0, *ids = malloc(sizeof(int) * sess_ctx); // whitespace-separated ids, which the walks follow
    while (f && m < sess_ctx && fscanf(f, "%d", &ids[m]) == 1) m++;
    if (f) fclose(f);
    q4_dforce(ids, m); free(ids);
}
// LISA_DSPAN: where the GPU idles in a cycle, from its commands' GPU spans
static void spans(const struct Cycle *c) {
    static double end; static int tail = -1;
    double t0, t1, a0, a1, b0, b1;
    gpu_span(c->trees, &a0, &a1); gpu_span(c->verify, &b0, &b1);
    if (c->ahead && tail >= 0) {
        gpu_span(tail, &t0, &t1);
        fprintf(stderr, "span: %d rows: tail starts %.0f us after the last verify, runs %.0f; gap %.0f; trees run %.0f; gap %.0f; verify runs %.0f; period %.0f\n", c->total,
                1e6 * (t0 - end), 1e6 * (t1 - t0), 1e6 * (a0 - t1), 1e6 * (a1 - a0), 1e6 * (b0 - a1), 1e6 * (b1 - b0), 1e6 * (b1 - end));
        if (c->verify - c->trees == 2) { // the verify's first block, in a submission of its own
            gpu_span(c->trees + 1, &t0, &t1);
            fprintf(stderr, "first block: starts %.0f us after the trees, runs %.0f; gap %.0f\n", 1e6 * (t0 - a1), 1e6 * (t1 - t0), 1e6 * (b0 - t1));
        }
    }
    end = b1; tail = c->tail;
}
void cycle_log(const struct Cycle *c) {
    const double ms[5] = {1000 * (c->t[1] - c->t[0]), 1000 * (c->t[2] - c->t[1]), 1000 * (c->t[3] - c->t[2]), 1000 * (c->t[4] - c->t[3]), 1000 * (c->t[4] - c->t[0])};
    const double gpu = 1000 * (gpu_time(c->trees) + gpu_time(c->verify));
    int kept = 0;
    for (int i = 0, first = 0; i < c->n; first += c->rows[i++]) {
        const int *row = q4_dcycle_rows(i);
        kept += c->kept[i];
        // LISA_VLOG: a kept row's logits after the position it picks, its row, its depth and the cycle's rows and lanes
        for (int j = 0; logits && j < c->kept[i]; j++) {
            const int h[5] = {S[c->sess[i]].len - c->kept[i] + j + 1, first + row[j], j, c->total, c->n};
            fwrite(h, sizeof h, 1, logits); fwrite(head_logits(first + row[j]), sizeof(float), (size_t)H.nv, logits);
        }
    }
    const double add[11] = {1, c->total, kept, c->expect, c->price, ms[4], gpu, ms[0], ms[1], ms[2], ms[3]};
    for (int i = 0; i < 11; i++) sums[c->n][i] += add[i];
    if (checks.span) spans(c);
    if (!checks.step) return;
    fprintf(stderr, "step: %d rows of %d lanes (expected %.3f, cost %.2f ms), retained %d, wall %.2f ms (before %.2f, plan %.2f, encode %.2f, wait %.2f), gpu %.2f ms, history %.4f, ahead %d\nlanes:",
            c->total, c->n, c->expect, c->price, kept, ms[4], ms[0], ms[1], ms[2], ms[3], gpu, history_cost, c->ahead);
    for (int i = 0; i < c->n; i++) fprintf(stderr, " s%d %d>%d", c->sess[i], c->rows[i], c->kept[i]);
    fprintf(stderr, "\n");
}
#endif
