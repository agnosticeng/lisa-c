// lisa-core: lisa_decode: plain steps, MTP drafts, and the choice between them and a DFlash2 cycle.
#include "engine.h"

// Auto depth: the measured wall of a step of n sessions at depth d (seconds, smoothed; 0 unmeasured) and its samples.
static float cost[MAXS + 1][DEPTH + 1]; static int seen[MAXS + 1][DEPTH + 1];
static double t_last; static int n_last = -1, d_last;
// Drafts per session when n decode together: their verify rows, n * (d + 1), fit one decode forward (VROWS rows of
// at most LANES sessions).
// Auto: the depth with the most expected tokens per second, sum over sessions of 1 + c0 + c0 c1 + ... (c_i the
// session's acceptance of index i) over the step's measured wall; a depth with fewer than 3 measurements is tried first.
static int depth(int n, const int *sess) {
    int top = mtp < 0 ? 0 : mtp ? mtp : DEPTH;
    while (top && (n > LANES || n * (top + 1) > VROWS)) top--;
    if (mtp) return top;
    int best = 0; double rate = 0;
    for (int d = 0; d <= top; d++) {
        if (seen[n][d] < 4) return d;
        double tok = 0;
        for (int i = 0; i < n; i++) {
            double p = 1; tok += 1;
            for (int k = 0; k < d; k++) { p *= S[sess[i]].acc[k] / S[sess[i]].tries[k]; tok += p; }
        }
        if (tok / cost[n][d] > rate) rate = tok / cost[n][d], best = d;
    }
    return best;
}

// Without drafts: each session's pending pick is returned and its row runs, LANES sessions per forward, all in one
// submission; the GPU writes each row's pick after it. The same step for the next positions is encoded and held.
static int last_step = -1;
static void encode_plain(int n, const int *sess) {
    int p[MAXS];
    for (int i = 0; i < n; i++) p[i] = S[sess[i]].len;
    gpu_begin();
    for (int c = 0; c < n; c += LANES) {
        int k = n - c < LANES ? n - c : LANES;
        rows(k, sess + c, p + c); q4_forward(k, 2);
        if (q4_dflash) q4_commit(k, 0); // every row is kept: the draft's context
    }
}
static int plain(int n, const int *sess, int *out, int *nout, double t) {
    for (int i = 0; i < n; i++)
        if (S[sess[i]].len + 4 > q4_ctx) return fail("context full (%d of %d tokens)", S[sess[i]].len, q4_ctx);
    int hit = nx.on && nx.n == n && !gpu_prof;
    for (int i = 0; i < n && hit; i++) hit = nx.s[i] == sess[i] && nx.len[i] == S[sess[i]].len;
    if (hit) { nx.on = 0; int prev = last_step; last_step = gpu_release(1); if (prev >= 0) gpu_wait(prev); }
    else { settle(); encode_plain(n, sess); last_step = gpu_submit(); }
    int room = 1;
    lg_none(); lg_ticket = last_step;
    for (int i = 0; i < n; i++) {
        int s = sess[i];
        if (i >= (n - 1) / LANES * LANES) S[s].lg = i % LANES; // the last forward's rows keep their logits
        S[s].gpick = 1;
        out[i * LISA_STEP] = q4_tokens(s)[S[s].len]; nout[i] = 1;
        S[s].len++; S[s].draft = 0;
        room &= S[s].len + 5 <= q4_ctx;
    }
    if (room && !gpu_prof) { // the next step, held
        q4_hold(); encode_plain(n, sess); gpu_hold();
        nx.on = 1; nx.n = n;
        for (int i = 0; i < n; i++) nx.s[i] = sess[i], nx.len[i] = S[sess[i]].len;
    }
    t_last = t; n_last = n; d_last = 0;
    return 0;
}

// lisa_decode's sampler for a session without its own; always 1 (a condition's convenience)
static int smp_own(int s, const lisa_sampler *smp) {
    if (smp && smp->temperature > 0 && !sampled(s) && !S[s].exact) S[s].smp = *smp, S[s].ver++;
    return 1;
}

// A pending pick that ends the turn too soon, or that the session samples: from the logits that made it (the GPU wrote
// it: wait for it, once for the step's sessions)
static void settle_pick(int s, const lisa_sampler *smp, int *waited) {
    if (!smp_own(s, smp) || S[s].lg < 0 || !S[s].gpick || S[s].gver == S[s].ver) return;
    if (!*waited && lg_ticket >= 0) gpu_wait(lg_ticket), *waited = 1;
    int *tk = q4_tokens(s), was = tk[S[s].len];
    if (sampled(s)) tk[S[s].len] = sample_at(s, S[s].len, S[s].lg);
    else no_end(s, S[s].len, &tk[S[s].len], S[s].lg);
    S[s].gpick = 0;
    if (tk[S[s].len] != was) S[s].draft = 0; // the draft followed the turn end
}
int lisa_next(int s) {
    if (s < 0 || s >= ns || !S[s].live || !S[s].len) return -1;
    gpu_idle(); // the queue runs in order: the last submission done, the one that made the pick is
    int waited = 1;
    settle_pick(s, NULL, &waited);
    return q4_tokens(s)[S[s].len];
}
// One step for n sessions; tokens[len] of each is its pending pick.
// Sessions without a draft run that row and draft from it: one token. Sessions with a draft draft d - 1 more (all in
// the same MTP passes), verify their d + 1 rows in one target forward, keep the accepted rows (never past a turn end),
// roll the rest back, and run the MTP block over the kept rows, which drafts again: 1 to d + 1 tokens.
int lisa_decode(int n, const int *sess, const lisa_sampler *smp, int *out, int *nout) {
    if (n < 1 || n > MAXS) return fail("1 to %d sessions in one step", MAXS);
    double t = now(); // the wall since the previous step is that step's cost, when this one repeats its group
    if (n_last == n && t - t_last < 1) { // the first wall of a shape also builds its pipelines: not a measurement
        float *c = &cost[n][d_last], x = (float)(t - t_last);
        int k = seen[n][d_last]++;
        *c = k == 1 ? x : k > 1 ? 0.8f * *c + 0.2f * x : 0;
    }
    int waited = 0;
    for (int i = 0; i < n; i++) settle_pick(sess[i], smp, &waited);
    int exact = 0;
    for (int i = 0; i < n; i++) exact |= S[sess[i]].exact, smp_gpu(sess[i]);
    if (q4_dflash) { // a lone session drafts by blocks, a few by a lane each of one cycle; an exact one runs plain steps
        if (n == 1 && !exact && S[sess[0]].len + 2 * Q4_VROWS + 4 <= q4_ctx) { n_last = -1; return dflash(sess[0], out, nout); }
        // a few sessions draft together, a lane each of one cycle; more of them leave each lane too few rows for its
        // draft's block to pay
        int lanes = n >= 2 && n <= LANES && !exact;
        for (int i = 0; i < n && lanes; i++) lanes = S[sess[i]].len + 2 * Q4_VROWS + Q4_DBLOCK + 4 <= q4_ctx;
        if (lanes) { n_last = -1; dd_last = 0; drop(); lg_none(); return dflash_gpu(n, sess, out, nout, t); }
        dd_last = 0;
        // more sessions than a cycle's lanes: MTP's verify, as without a draft (its kept rows feed the draft's context)
        if (n == 1 || exact) return plain(n, sess, out, nout, t);
    }
    int d = exact ? 0 : depth(n, sess), sf[MAXS], pf[MAXS], nf = 0, sm[MAXS], im[MAXS], m = 0, p[MAXS];
    if (!d) return plain(n, sess, out, nout, t);
    settle();
    lg_none();
    for (int i = 0; i < n; i++) {
        int s = sess[i];
        if (S[s].len + d + 4 > q4_ctx) return fail("context full (%d of %d tokens)", S[s].len, q4_ctx);
        out[i * LISA_STEP] = q4_tokens(s)[S[s].len]; nout[i] = 1;
        if (d && S[s].draft) { sm[m] = s; im[m++] = i; }
        else { sf[nf] = s; pf[nf++] = S[s].len; }
    }
    if (nf) { // sessions without a draft (nf <= LANES): one row each and a draft from it
        int ids[VROWS];
        gpu_begin(); rows(nf, sf, pf); q4_forward(nf, 2);
        if (q4_dflash) q4_commit(nf, 0); // every row is kept: the draft's context
        for (int i = 0; i < nf; i++) { pf[i]++; ids[i] = i; }
        rows(nf, sf, pf); q4_mtp(nf, q4_h(0, 0), 2); q4_hcopy(nf, 1, q4_h(1, 0), q4_hm(), ids);
        gpu_submit();
        for (int i = 0; i < nf; i++) { S[sf[i]].len++; S[sf[i]].draft = 1; S[sf[i]].gpick = 1; }
    }
    // only steps whose every session verifies drafts time depth d
    t_last = t; n_last = m == n ? n : -1; d_last = d;
    if (!m) return 0;
    // drafts 2..d: row j of session i is (s, len + j - 1), its token the previous draft
    gpu_begin();
    if (d > 1) {
        for (int i = 0; i < m; i++) p[i] = S[sm[i]].len + 1;
        rows(m, sm, p); q4_hcopy(m, 2, q4_hm(), q4_rowbuf(0), NULL);
        uint64_t h = q4_rowbuf(0);
        for (int j = 2; j <= d; j++) {
            for (int i = 0; i < m; i++) p[i] = S[sm[i]].len + j - 1;
            rows(m, sm, p); q4_spec = 1; q4_mtp(m, h, 2); q4_spec = 0; h = q4_h(1, 0);
        }
    }
    if (d > 1) { gpu_submit(); gpu_begin(); } // the GPU runs the drafts while the verify forward is encoded
    // verify: rows len .. len + d of every session, in one forward
    int vs[VROWS], vp[VROWS], R = 0;
    for (int i = 0; i < m; i++) for (int k = 0; k <= d; k++) { vs[R] = sm[i]; vp[R++] = S[sm[i]].len + k; }
    rows(R, vs, vp); q4_verifying = 1; q4_forward(R, 3); q4_verifying = 0;
    gpu_wait(gpu_submit());
    int *vo = q4_picks(), keep[MAXS], ids[VROWS], C = 0, cs[VROWS], cp[VROWS], last[MAXS];
    // row k picked tokens[len + 1 + k] by its session's sampler (pick, on the GPU)
    for (int i = 0; i < m; i++) {
        int s = sm[i], len = S[s].len, *tk = q4_tokens(s), b = i * (d + 1), a = 0, k;
        while (a < d && tk[len + 1 + a] == vo[b + a]) a++;
        for (int j = 0; j <= a && j < d; j++) { // acceptance statistics, decayed
            S[s].acc[j] = 0.98f * S[s].acc[j] + (j < a); S[s].tries[j] = 0.98f * S[s].tries[j] + 1;
        }
        for (k = 0; k < a && !lisa_eog(tk[len + k]); k++) {} // rows 0..k are consumed
        keep[i] = k;
        for (int j = 0; j <= k; j++) out[im[i] * LISA_STEP + j] = tk[len + j];
        nout[im[i]] = k + 1;
        tk[len + k + 1] = vo[b + k];
        for (int j = 0; j <= k; j++) { ids[C] = b + j; cs[C] = s; cp[C++] = len + 1 + j; } // catch-up rows
        last[i] = C - 1;
    }
    // roll back, then the MTP block over the kept rows; its head on each session's last row drafts again
    gpu_begin();
    for (int i = 0; i < m; i++) if (keep[i] < d) q4_restore(sm[i], i * (d + 1) + keep[i]);
    q4_kv_commit();
    if (q4_dflash) { // the kept rows, at their own positions, into the draft's context
        int own[VROWS];
        for (int i = 0; i < C; i++) own[i] = cp[i] - 1;
        rows(C, cs, own); q4_dkeep_rows(C, ids);
    }
    rows(C, cs, cp); q4_hcopy(C, 0, q4_h(0, 0), q4_rowbuf(0), ids);
    q4_mtp(C, q4_rowbuf(0), 0);
    int ls[MAXS], lp[MAXS];
    for (int i = 0; i < m; i++) { ls[i] = sm[i]; lp[i] = S[sm[i]].len + 1 + keep[i]; }
    rows(m, ls, lp); q4_hcopy(m, 0, q4_h(1, 0), q4_rowbuf(1), last);
    q4_mtp_head(m, q4_rowbuf(1));
    int seq[MAXS];
    for (int i = 0; i < m; i++) seq[i] = i;
    q4_hcopy(m, 1, q4_rowbuf(1), q4_hm(), seq);
    gpu_submit();
    for (int i = 0; i < m; i++) S[sm[i]].len += keep[i] + 1, S[sm[i]].gpick = 1;
    return 0;
}
