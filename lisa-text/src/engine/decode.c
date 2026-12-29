// lisa-text: lisa_decode: plain steps, MTP drafts, and the choice between them and a DFlash2 cycle.
#include "engine.h"

// Drafts per session when n decode together: their verify rows, n * (d + 1), fit one decode forward. Auto: the depth
// with the most expected tokens per second, over sessions 1 + c0 + c0 c1 + ... (c_i the session's acceptance of index
// i) by the step's measured wall (smoothed); a depth with fewer than 3 measurements is tried first.
// Steps whose client picks (lisa_choose) have walls of their own.
static struct Cost { float wall; int seen; } costs[2][MAXS + 1][DEPTH + 1], (*cost)[DEPTH + 1] = costs[0];
static struct { double t; int n, d; struct Cost (*of)[DEPTH + 1]; } before; // the last step, whose wall this one's start gives; n 0: not to be timed
void untimed(void) { before.n = 0; }
static void timed(double t, int n) {
    if (before.n == n && before.of == cost && t - before.t < 1) {
        float x = (float)(t - before.t);
        float *w = &cost[n][before.d].wall;
        const int k = cost[n][before.d].seen++; // the first wall of a shape also builds its pipelines: not a measurement
        if (k > 1 && x > 2 * *w) x = 2 * *w; // one hiccup must not rule a depth out: nothing measures it again
        *w = k == 1 ? x : k > 1 ? 0.8f * *w + 0.2f * x : 0;
    }
    before.n = 0;
}
void decode_reset(void) { memset(costs, 0, sizeof costs); memset(&before, 0, sizeof before); }
static int depth(int n, const int *sess) {
    int top = mtp < 0 || !drafts() ? 0 : mtp ? mtp : DEPTH, best = 0; double most = 0;
    while (top && (n > LANES || n * (top + 1) > VROWS)) top--;
    if (mtp) return top;
    for (int d = 0; d <= top; d++) {
        double tok = n;
        if (cost[n][d].seen < 4) return d;
        for (int i = 0; i < n; i++) { double p = 1; for (int k = 0; k < d; k++) tok += p *= S[sess[i]].acc[k] / S[sess[i]].tries[k]; }
        if (tok / cost[n][d].wall > most) most = tok / cost[n][d].wall, best = d;
    }
    return best;
}

// What follows tok in session s: its client's choice, from row `row` of the last head's logits, or `pick`, the GPU's.
// -1: the client ends the step.
static int follows(int s, int row, int tok, int pick) {
    struct Session *x = &S[s];
    if (!x->next) return pick;
    x->lg = row;
    const int t = x->next(x->ctx, s, tok, pick);
    x->lg = -1;
    return t;
}
// The same after a forward of n sessions' one row each (row i session i's), its submission done, the pick of each at
// tokens[at]: the client's in its place.
static void choices(int n, const int *sess, int ahead) {
    for (int i = 0; i < n; i++) {
        struct Session *x = &S[sess[i]];
        if (!x->next) continue;
        int *tk = sess_tokens(sess[i]) + x->len + ahead;
        const int was = tk[0], t = follows(sess[i], i, tk[-1], was);
        if (t >= 0) { x->gpick = 0; if (t != was) tk[0] = t; }
    }
}

// Without drafts: each session's pending pick is returned and its row runs, LANES sessions per forward, all in one
// submission; the GPU writes each row's pick after it. The same step for the next positions is encoded and held.
struct Held nx;
static void encode_plain(int n, const int *sess) {
    int p[MAXS];
    for (int i = 0; i < n; i++) p[i] = S[sess[i]].len;
    gpu_begin();
    for (int c = 0; c < n; c += LANES) {
        const int k = n - c < LANES ? n - c : LANES;
        rows(k, sess + c, p + c); model->forward(k, 2);
        if (q4_dflash) q4_commit(k, 0); // every row is kept: the draft's context
    }
}
static int plain(int n, const int *sess, int *out, int *nout) {
    static int last = -1;
    int hit = nx.on && nx.n == n && !checks.prof, hold = !checks.prof;
    for (int i = 0; i < n && hit; i++) hit = nx.s[i] == sess[i] && nx.len[i] == S[sess[i]].len;
    if (hit) { const int prev = last; nx.on = 0; last = gpu_release(1); if (prev >= 0) gpu_wait(prev); }
    else { settle(); encode_plain(n, sess); last = gpu_submit(); }
    lg_none(); lg_ticket = last;
    for (int i = 0; i < n; i++) {
        struct Session *s = &S[sess[i]];
        if (i >= (n - 1) / LANES * LANES) s->lg = i % LANES; // the last forward's rows keep their logits
        out[i * LISA_STEP] = sess_tokens(sess[i])[s->len++]; nout[i] = 1;
        s->draft = 0; s->gpick = 1;
        hold &= s->len + 5 <= sess_ctx;
    }
    if (hold) {
        if (model->hold) model->hold();
        encode_plain(n, sess); gpu_hold();
        nx.on = 1; nx.n = n;
        for (int i = 0; i < n; i++) nx.s[i] = sess[i], nx.len[i] = S[sess[i]].len;
    }
    int choose = 0;
    for (int i = 0; i < n; i++) choose |= S[sess[i]].next != NULL;
    if (choose) gpu_wait(last), choices(n, sess, 0); // the held step reads them when it runs
    return 0;
}

// Sessions without an MTP draft (at most LANES): one row each, and a draft from it.
static void first_drafts(int n, const int *sess) {
    int p[LANES], ids[LANES];
    for (int i = 0; i < n; i++) p[i] = S[sess[i]].len;
    gpu_begin(); rows(n, sess, p); model->forward(n, 2);
    if (q4_dflash) q4_commit(n, 0);
    int choose = 0;
    for (int i = 0; i < n; i++) p[i]++, ids[i] = i, S[sess[i]].gpick = 1, choose |= S[sess[i]].next != NULL;
    if (choose) { gpu_wait(lg_ticket = gpu_submit()); choices(n, sess, 1); gpu_begin(); } // the drafts follow the clients' picks
    rows(n, sess, p); q4_mtp(n, q4_h(0, 0), 2); q4_hcopy(n, 1, q4_h(1, 0), q4_hm(), ids);
    gpu_submit();
    for (int i = 0; i < n; i++) S[sess[i]].len++, S[sess[i]].draft = 1;
}
// Sessions with a draft draft d - 1 more (all in the same MTP passes), verify their d + 1 rows in one target forward,
// keep the accepted rows (never past a turn end), roll the rest back, and run the MTP block over the kept rows, which
// drafts again: keep[i] + 1 tokens.
static void verify_drafts(int n, const int *sess, int d, int *keep) {
    int p[LANES], rs[VROWS], rp[VROWS], ids[VROWS], last[LANES], seq[LANES], R = 0, C = 0;
    if (d > 1) {
        uint64_t h = q4_rowbuf(0);
        gpu_begin();
        for (int j = 1; j < d; j++) { // row j of a session is (s, len + j), its token the previous draft
            for (int i = 0; i < n; i++) p[i] = S[sess[i]].len + j;
            rows(n, sess, p);
            if (j == 1) q4_hcopy(n, 2, q4_hm(), h, NULL);
            q4_spec = 1; q4_mtp(n, h, 2); q4_spec = 0; h = q4_h(1, 0);
        }
        gpu_submit(); // the GPU runs the drafts while the verify forward is encoded
    }
    for (int i = 0; i < n; i++) for (int k = 0; k <= d; k++) rs[R] = sess[i], rp[R++] = S[sess[i]].len + k;
    gpu_begin(); rows(R, rs, rp); q4_verify(R);
    gpu_wait(lg_ticket = gpu_submit());
    for (int i = 0; i < n; i++) { // row k picked tokens[len + 1 + k] by its session's sampler (pick, on the GPU)
        struct Session *s = &S[sess[i]];
        const int *pick = head_picks() + i * (d + 1);
        int *tk = sess_tokens(sess[i]) + s->len, a = 0, k = 0, t = 0;
        if (s->next) while ((t = follows(sess[i], i * (d + 1) + a, tk[a], pick[a])) >= 0 && a < d && tk[1 + a] == t) a++;
        else while (a < d && tk[1 + a] == pick[a]) a++;
        for (int j = 0; j <= a && j < d; j++) s->acc[j] = 0.98f * s->acc[j] + (j < a), s->tries[j] = 0.98f * s->tries[j] + 1;
        while (k < a && (s->next || !lisa_eog(tk[k]))) k++; // rows 0..k are consumed
        tk[k + 1] = s->next && t >= 0 ? t : pick[k]; keep[i] = k; s->gpick = !s->next || t < 0;
        for (int j = 0; j <= k; j++) ids[C] = i * (d + 1) + j, rs[C] = sess[i], rp[C++] = s->len + j;
        last[i] = C - 1; seq[i] = i;
    }
    gpu_begin();
    for (int i = 0; i < n; i++) if (keep[i] < d) q4_restore(sess[i], i * (d + 1) + keep[i]);
    q4_kv_commit();
    if (q4_dflash) rows(C, rs, rp), q4_dkeep_rows(C, ids); // the kept rows into the draft's context
    for (int i = 0; i < C; i++) rp[i]++;
    rows(C, rs, rp); q4_hcopy(C, 0, q4_h(0, 0), q4_rowbuf(0), ids);
    q4_mtp(C, q4_rowbuf(0), 0);
    for (int i = 0; i < n; i++) p[i] = S[sess[i]].len += keep[i] + 1;
    rows(n, sess, p); q4_hcopy(n, 0, q4_h(1, 0), q4_rowbuf(1), last); // each session's last row drafts again
    q4_mtp_head(n, q4_rowbuf(1));
    q4_hcopy(n, 1, q4_rowbuf(1), q4_hm(), seq);
    gpu_submit();
}

// A pending pick the GPU made by rules the session has changed since (its sampler, its least length): made again from
// the logits it was taken from.
static void pick_again(int s) {
    struct Session *x = &S[s];
    if (x->lg < 0 || !x->gpick || x->gver == x->ver) return;
    int *tk = sess_tokens(s) + x->len;
    settle();
    const int was = *tk;
    sampler(s);
    gpu_begin(); head_pick(s, x->len, x->lg); gpu_wait(gpu_submit());
    if (*tk != was) x->draft = 0; // the draft followed it
}
int lisa_next(int s) {
    ENTRY(-1)
    if (s < 0 || s >= ns || !S[s].live || !S[s].len) return -1;
    gpu_idle(); // the queue runs in order: the last submission done, the one that made the pick is
    pick_again(s);
    return sess_tokens(s)[S[s].len];
}
// One step for n sessions; tokens[len] of each is its pending pick.
int lisa_decode(int n, const int *sess, const lisa_sampler *smp, int *out, int *nout) {
    ENTRY(-1)
    const double t = now();
    int exact = 0, by = 0, d, with[MAXS], at[MAXS], without[MAXS], keep[LANES], m = 0, k = 0;
    if (n < 1 || n > MAXS) return fail("1 to %d sessions in one step", MAXS);
    for (int i = 0; i < n; i++) k += S[sess[i]].next != NULL;
    cost = costs[k > 0]; k = 0;
    timed(t, n);
    for (int i = 0; i < n; i++) {
        struct Session *s = &S[sess[i]];
        if (smp && smp->temperature > 0 && !sampled(sess[i]) && !s->exact) s->smp = *smp, s->ver++;
        pick_again(sess[i]);
        sampler(sess[i]);
        exact |= s->exact && !s->next; by |= s->next != NULL;
    }
    if (q4_dflash && !exact && !by && cycle_fits(n, sess)) { drop(); lg_none(); return cycle(n, sess, out, nout); }
    // an exact session whose client does not choose inside the step decodes without drafts, as do more sessions than a cycle has lanes
    d = exact || (q4_dflash && n == 1) ? 0 : depth(n, sess);
    for (int i = 0; i < n; i++) if (S[sess[i]].len + d + 4 > sess_ctx) return fail("context full (%d of %d tokens)", S[sess[i]].len, sess_ctx);
    if (!d) { before.t = t; before.n = n; before.d = 0; before.of = cost; return plain(n, sess, out, nout); }
    settle();
    lg_none();
    for (int i = 0; i < n; i++) if (S[sess[i]].draft) with[m] = sess[i], at[m++] = i; else without[k++] = sess[i];
    for (int i = 0; i < n; i++) out[i * LISA_STEP] = sess_tokens(sess[i])[S[sess[i]].len], nout[i] = 1;
    if (k) first_drafts(k, without);
    else before.t = t, before.n = n, before.d = d, before.of = cost; // only steps whose every session verifies drafts time depth d
    if (m) verify_drafts(m, with, d, keep);
    for (int i = 0; i < m; i++) {
        nout[at[i]] = keep[i] + 1;
        memcpy(out + at[i] * LISA_STEP, sess_tokens(with[i]) + S[with[i]].len - keep[i] - 1, sizeof(int) * (size_t)(keep[i] + 1));
    }
    return 0;
}
