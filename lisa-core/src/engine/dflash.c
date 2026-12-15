// lisa-core: DFlash2 cycles: drafts, their trees, the target's verify and the kept rows, planned on the host and run whole
// on the GPU; their statistics and checks.
#include "engine.h"
#include <signal.h>

// DFlash2 verify depth: the drafts verified with the pending pick, 1 to Q4_DBLOCK - 1, each cycle the one with the most
// expected tokens per second: 1 + q1 + q1 q2 + ... (q_i the draft's probability of proposal i) over the cycle's wall,
// measured per depth (dwall, smoothed; dseen its samples) and, for a depth not measured yet, scaled from the measured
// ones by 1 + 0.3 d.
static float dwall[Q4_VROWS]; static int dseen[Q4_VROWS]; // by rows - 1
static double dstat[3]; // tree steps: tokens kept, tokens expected, steps (LISA_DSTAT prints them at exit)
static double dph[7], dprev; // a cycle's phases (LISA_DSTAT): to the drafts' submit, to the verify's, to the results, after them; cycles; between cycles
static int dsize[Q4_SROWS + 1]; static double dgpu[Q4_SROWS + 1], denc[Q4_SROWS + 1], dcyc[Q4_SROWS + 1], dlan[Q4_SROWS + 1]; // by a cycle's rows: cycles, GPU time, encode, wall, lanes (but the table's measurement)
static double dln[LANES + 1][6]; // by a cycle's lanes: cycles, rows, tokens kept, tokens expected, wall, predicted cost
static void dstat_print(void) {
    if (!dstat[2]) return;
    for (int n = 1; n <= LANES; n++) if (dln[n][0]) fprintf(stderr, "cycles of %d lane%s: %.0f, %.1f rows, %.2f tokens (%.2f expected), %.2f ms (%.2f predicted, k %.2f), %.0f tok/s\n", n, n > 1 ? "s" : "", dln[n][0], dln[n][1] / dln[n][0], dln[n][2] / dln[n][0], dln[n][3] / dln[n][0], 1000 * dln[n][4] / dln[n][0], dln[n][5] / dln[n][0], sc_k, dln[n][2] / dln[n][4]);
    if (dph[4]) fprintf(stderr, "cycle ms: plan and drafts' encode %.3f, verify's encode %.3f, wait %.3f, results %.3f, between cycles %.3f, wait before %.3f\n", 1000 * dph[0] / dph[4], 1000 * dph[1] / dph[4], 1000 * dph[2] / dph[4], 1000 * dph[3] / dph[4], 1000 * dph[5] / dph[4], 1000 * dph[6] / dph[4]);
    fprintf(stderr, "tree: %.2f tokens a step, %.2f expected; rows (steps, ms):", dstat[0] / dstat[2], dstat[1] / dstat[2]);
    for (int n = 2; n <= Q4_SROWS; n++) if (dsize[n]) fprintf(stderr, " %d (%d, %.1f, gpu %.1f, encode %.2f)", n, dsize[n], 1000 * dcyc[n] / dsize[n], 1000 * dgpu[n] / dsize[n], 1000 * denc[n] / dsize[n]);
    fprintf(stderr, "\n");
}
void dstat_clear(void) { memset(dstat, 0, sizeof dstat); memset(dsize, 0, sizeof dsize); memset(dgpu, 0, sizeof dgpu); memset(denc, 0, sizeof denc); }
static void dstat_exit(int sig) { (void)sig; exit(0); }
static double dt_last; int dd_last;
static double dcost(int d) {
    double r = 0; int n = 0;
    if (dseen[d] >= 2) return dwall[d];
    for (int k = 1; k < Q4_VROWS; k++) if (dseen[k] >= 2) r += dwall[k] / (1 + 0.09 * k), n++;
    return (n ? r / n : 1) * (1 + 0.09 * d);
}
static int ddepth(const float *q) {
    double e = 1, p = 1, best = 0; int bd = 1;
    for (int d = 1; d < Q4_DBLOCK; d++) {
        p *= q[d - 1]; e += p;
        if (e / dcost(d) > best) best = e / dcost(d), bd = d;
    }
    return bd;
}

// The draft proposes from the narrow tokens while the session's last 64 (its anchor among them) lie in them, from the
// wide ones while they lie in those, else from the whole vocabulary (Splash's DFlashDraft::step): 0, 1 or 2.
static int dwide(int s, int p) {
    const int *tk = q4_tokens(s);
    int w = 0;
    for (int i = p > 63 ? p - 63 : 0; i <= p; i++)
        if (tk[i] >= Q4_DWIDE && tk[i] < Q4_DSPECIAL) return 2;
        else if (tk[i] >= Q4_DNARROW && tk[i] < Q4_DSPECIAL) w = 1;
    return w;
}

// LISA_VLOG: the logits of lane i's kept rows, each with the position it picks, its row, its depth and the cycle's rows
static void log_rows(FILE *f, int i, int s, int kept, const int *rows, int total, int n) {
    const int *id = q4_dcycle_rows(i);
    int first = 0;
    for (int k = 0; k < i; k++) first += rows[k];
    for (int j = 0; j < kept; j++) {
        const int h[5] = {S[s].len + j + 1, first + id[j], j, total, n};
        fwrite(h, sizeof h, 1, f); fwrite(q4_logits(first + id[j]), sizeof(float), (size_t)q4_vocab(), f);
    }
}
// LISA_DSPAN: where the GPU idles in a cycle, from its commands' GPU spans (tic0 the trees', tic the verify's, ttail the
// tail's or -1)
static void log_span(int total, int cont, int tic0, int tic, int ttail) {
    static double pend, ptail0, ptail1; static int ptic = -1;
    double a0, a1, b0, b1;
    gpu_span(tic0, &a0, &a1); gpu_span(tic, &b0, &b1);
    if (ptic >= 0 && cont) gpu_span(ptic, &ptail0, &ptail1);
    if (cont) fprintf(stderr, "span: %d rows: tail starts %.0f us after the last verify, runs %.0f; gap %.0f; trees run %.0f; gap %.0f; verify runs %.0f; period %.0f\n", total,
                      1e6 * (ptail0 - pend), 1e6 * (ptail1 - ptail0), 1e6 * (a0 - ptail1), 1e6 * (a1 - a0), 1e6 * (b0 - a1), 1e6 * (b1 - b0), 1e6 * (b1 - pend));
    if (cont && tic - tic0 == 2) { // the verify's first block, in a submission of its own
        double c0, c1; gpu_span(tic0 + 1, &c0, &c1);
        fprintf(stderr, "first block: starts %.0f us after the trees, runs %.0f; gap %.0f\n", 1e6 * (c0 - a1), 1e6 * (c1 - c0), 1e6 * (b0 - c1));
    }
    pend = b1; ptic = ttail;
}
// A whole cycle on the GPU (q4_dcycle, as Splash runs one): the host picks its rows before it runs, from the
// chances of the last cycle's tree and the step costs (Splash: nothing from the cycle's own draft), then waits once,
// for the kept tokens; nothing is submitted ahead of the host.
// n sessions' cycles in one (a lane each, all their trees in one target forward of at most Q4_VROWS rows): a lone
// session's rows are choose_rows', several lanes' choose_lanes'.
int dflash_gpu(int n, const int *sess, int *out, int *nout, double t) {
    static int reg;
    if (!reg++ && checks.stat) { atexit(dstat_print); signal(SIGTERM, dstat_exit); } // a stopped server prints them too
    if (reg == 1 && checks.force) { // a check: a token id file (whitespace-separated) the walks follow
        FILE *f = fopen(checks.force, "r"); int m = 0, *ids = malloc(sizeof(int) * q4_ctx);
        while (f && m < q4_ctx && fscanf(f, "%d", &ids[m]) == 1) m++;
        if (f) fclose(f);
        q4_dforce(ids, m); free(ids);
    }
    // a cycle is timed from its plan to its results: a request's prompt is done before its first (Splash's prefill
    // returns its results before the decode begins)
    const double tin = now();
    // Whether the cycle continues the last one's tail (Splash's continuesDraftAhead): the same sessions in the same
    // lanes, each as that cycle left it, and no submission since. Its draft layers have then run, or are running.
    static struct { int on, n, tic, sess[LANES], ver[LANES], len[LANES]; } ah;
    int cont = ah.on && ah.n == n && gpu_last() == ah.tic;
    for (int i = 0; cont && i < n; i++) cont = ah.sess[i] == sess[i] && ah.ver[i] == S[sess[i]].ver && ah.len[i] == S[sess[i]].len;
    ah.on = 0;
    if (!cont) { if (lg_ticket >= 0) gpu_wait(lg_ticket); else gpu_idle(); }
    static FILE *vlog; static int vl;
    if (!vl++ && checks.vlog) vlog = fopen(checks.vlog, "wb");
    t = now();
    int rows[LANES], total = 0, cap = SC_NARROW; double dx[LANES], passes = 0; // cap: the most rows a lane takes
    if (n == 1) {
        const int s = sess[0], left = S[s].upto - S[s].len;
        int r = choose_rows(s, left, &dx[0]);
        r = left < r ? (left > 2 ? left : 2) : r < 2 ? 2 : r;
        rows[0] = total = r;
    } else {
        const double e = choose_lanes(n, sess, rows);
        for (int i = 0; i < n; i++) total += rows[i], dx[i] = e / n;
    }
    // the wide cap where the choice gives a lane more than a draft's block (StepCosts::choose)
    for (int i = 0; i < n; i++) if (rows[i] > SC_NARROW) cap = SC_WIDE;
    if (sc_forced) cap = sc_fcap;
    // the cycle in two parts, as Splash submits it (Runtime: submitCommandPartsAsync): the drafts' and trees' part
    // goes, and the verify and its commit are encoded while the GPU runs it; the verify's host work writes nothing
    // the drafts read
    gpu_begin();
    q4_dbegin();
    int lens[LANES], wide = 0; // one vocabulary a step: the widest a lane needs (Splash: narrow only if every lane holds it)
    for (int i = 0; i < n; i++) { lens[i] = S[sess[i]].len; const int w = dwide(sess[i], lens[i]); if (w > wide) wide = w; }
    q4_drafts(n, sess, lens, wide, cont);
    // several lanes' rows: the host chose the step's rows from the last cycle's chances; the GPU lays them over the
    // lanes by their trees' estimates of this cycle (q4_dlay, Splash's draft_verify_rows): every lane its anchor, then
    // the largest estimates, the earlier lane first among equals, none past the step's lane cap
    const int pooled = n > 1 && !checks.rows;
    if (pooled) {
        for (int i = 0; i < n; i++) q4_dgrow(i, sess[i], lens[i], S[sess[i]].upto - lens[i], dcal(sess[i]));
        q4_dgrown(n); q4_dlay(n, sess, lens, total, cap);
    } else { for (int i = 0; i < n; i++) q4_dlane(sess[i], lens[i], rows[i], S[sess[i]].upto - lens[i], dcal(sess[i])); q4_dlaid(); }
    const double ta = now();
    const int tic0 = gpu_submit();
    int laid = total;
    gpu_begin();
    q4_dverify(tic0);
    if (pooled) { gpu_wait(tic0); laid = q4_drows(rows); } // the GPU runs the verify's first block meanwhile
    q4_dfinish(); // the verify and its commit in one command, as Splash encodes a cycle (encodeVerifyCommit)
    const double te = now();
    const int tic = gpu_submit();
    // the cycle's tail: the next cycle's draft layers, while the host takes the results (where every lane has room)
    int tail = 1;
    for (int i = 0; i < n; i++) if (lens[i] + 2 * Q4_VROWS + 2 * Q4_DBLOCK + 4 > q4_ctx) tail = 0;
    if (tail) { gpu_begin(); q4_dahead(); ah.tic = gpu_submit(); ah.n = n; }
    gpu_wait(tic);
    const double tw = now();
    if (!sc_forced) { // but the table's measurement
        dph[0] += ta - t; dph[1] += te - ta; dph[2] += tw - te; dph[4] += 1;
        if (dprev && tin - dprev < 0.02) dph[5] += tin - dprev, dph[6] += t - tin; // but after a prompt
    }
    if (!sc_forced) { dgpu[total] += gpu_time(tic) + gpu_time(tic0); denc[total] += te - t; dcyc[total] += tw - t; dsize[total]++; dlan[total] += n; }
    for (int i = 0; i < n; i++) {
        const int s = sess[i], len = S[s].len;
        const int *o = q4_dcycle_out(i), kept = o[0];
        if (vlog) log_rows(vlog, i, s, kept, rows, total, n);
        if (!sc_forced && !sc_warm) dobserve(s, i); // a measured or a warmup cycle teaches nothing (Splash's forcedStep)
        dkeep(s, i);
        for (int k = 0; k < kept; k++) out[i * LISA_STEP + k] = o[1 + k];
        nout[i] = kept;
        S[s].len = len + kept; S[s].gpick = 1; S[s].draft = 0;
        if (tail) ah.sess[i] = s, ah.ver[i] = S[s].ver, ah.len[i] = len + kept, ah.on = 1;
        passes += passes_of(rows[i]) * len / 1000.0;
        dstat[0] += kept; dstat[1] += dx[i]; dstat[2] += 1;
        if (!sc_forced) dln[n][2] += kept, dln[n][3] += dx[i];
    }
    if (!sc_forced && sc_on[n]) dln[n][5] += sc_price(n, total, cap) + sc_k * passes;
    if (!sc_forced && checks.span) log_span(total, cont, tic0, tic, tail ? ah.tic : -1);
    if (!sc_forced && checks.step) {
        double ex = 0; int kept = 0;
        for (int i = 0; i < n; i++) ex += dx[i], kept += nout[i];
        fprintf(stderr, "step: %d rows of %d lanes (expected %.3f, cost %.2f ms), retained %d, wall %.2f ms (before %.2f, plan %.2f, encode %.2f, wait %.2f), gpu %.2f ms, k %.4f, ahead %d\n", total, n, ex,
                sc_on[n] ? sc_price(n, total, cap) + sc_k * passes : 0, kept, 1000 * (tw - tin), 1000 * (t - tin), 1000 * (ta - t), 1000 * (te - ta), 1000 * (tw - te), 1000 * (gpu_time(tic) + gpu_time(tic0)), sc_k, cont);
        fprintf(stderr, "lanes:"); // each lane's rows and kept tokens
        for (int i = 0; i < n; i++) fprintf(stderr, " s%d %d>%d", sess[i], rows[i], nout[i]);
        fprintf(stderr, "\n");
    }
    // the context cost learns from the span the table's points are timed over, the whole call, but for the wait of a
    // cycle that follows a prompt: that is the prompt's time
    if (!sc_forced && !sc_warm && laid == total) sc_observe(n, total, cap, passes, 1000 * (now() - (cont ? tin : t)));
    if (!sc_forced) dph[3] += now() - tw, dln[n][0] += 1, dln[n][1] += total, dln[n][4] += now() - t;
    dprev = now();
    return 0;
}

// A DFlash2 step of a lone session: its draft block (unless it holds one), then the verify of its pending pick and the
// depth's proposals in one target forward; then (queued, not waited for) the rollback, the kept rows into the draft's
// context and the next block, from the new pending pick: 1 to depth + 1 tokens.
int dflash(int s, int *out, int *nout) {
    int len = S[s].len, *tk = q4_tokens(s);
    double t = now(); // the wall since the previous step is that step's cost, when this one follows it at once
    if (dd_last && t - dt_last < 1) {
        float *c = &dwall[dd_last], x = (float)(t - dt_last);
        int k = dseen[dd_last]++;
        *c = k == 1 ? x : k > 1 ? 0.9f * *c + 0.1f * x : 0; // the first wall of a depth also builds its pipelines
    }
    drop(); lg_none();
    if (S[s].len + 2 * Q4_VROWS + Q4_DBLOCK + 4 <= q4_ctx) return dflash_gpu(1, &s, out, nout, t);
    // the greedy chain, near the context's end: the block's probabilities choose the depth
    if (!S[s].draft) { gpu_begin(); q4_draft(s, len, dwide(s, len)); gpu_submit(); }
    gpu_idle();
    const int d = checks.rows ? checks.rows - 1 : ddepth(q4_dprob());
    gpu_begin();
    rows_seq(d + 1, s, len); q4_verifying = 1; q4_forward(d + 1, 3); q4_verifying = 0;
    gpu_wait(gpu_submit());
    int *vo = q4_picks(), a = 0, k;
    // row j picked tokens[len + 1 + j] by the session's sampler (pick, on the GPU)
    while (a < d && tk[len + 1 + a] == vo[a]) a++;
    for (k = 0; k < a && !lisa_eog(tk[len + k]); k++) {} // rows 0..k are consumed
    for (int j = 0; j <= k; j++) out[j] = tk[len + j];
    *nout = k + 1;
    tk[len + k + 1] = vo[k];
    gpu_begin();
    if (k < d) q4_restore(s, k);
    q4_kv_commit();
    rows_seq(k + 1, s, len); q4_commit(k + 1, 0);
    S[s].len = len + k + 1; S[s].gpick = 1; S[s].draft = 0;
    if (S[s].len + 2 * Q4_VROWS + 4 <= q4_ctx) q4_draft(s, S[s].len, dwide(s, S[s].len)), S[s].draft = 1;
    gpu_submit();
    dt_last = t; dd_last = d;
    return 0;
}

// A check (not in lisa.h): the draft block of session s from its pending pick, and its lattice (q4_dlattice).
void lisa_dlattice(int s, const int **cand, const float **logit, const float **edge) {
    settle(); gpu_begin(); q4_draft(s, S[s].len, dwide(s, S[s].len)); gpu_wait(gpu_submit());
    q4_dlattice(cand, logit, edge);
}
