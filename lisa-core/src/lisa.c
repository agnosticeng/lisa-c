// lisa-core as a library (include/lisa.h): sessions over the Qwen 4 model, incremental prefill, and MTP decode for one
// session or several together: every session keeps its pending draft (its token and the MTP residual row that made
// it), the drafts of all sessions are made in the same MTP passes, and all their verify rows go through one target
// forward. Greedy or sampled (lisa_sample), drafts either way; nothing is printed.
#include "models/qwen4/qwen4.h"
#include "tokenizer/tokenizer.h"
#include <unistd.h>
#include <limits.h>
#include <math.h>

enum { MAXS = 64, DEPTH = 3, VROWS = 8 }; // sessions, MTP drafts per verify, most verify rows in one forward (exact matvecs)
// draft: tokens[len + 1] and the session's q4_hm row hold a draft; acc, tries: decayed counts of draft index i accepted
// given every earlier index was
// until: no turn end at a position below it; smp: the session's sampler (temperature 0: greedy); ver: the version of
// until and smp, gver: the version the GPU's last picks followed; gpick: the pending pick is the GPU's, to be made
// again from the kept logits if ver has moved since; upto: the length the session's client stops at (lisa_max_len)
static struct { int live, len, draft, exact, lg, until, upto, gpick, ver, gver; lisa_sampler smp; float acc[DEPTH], tries[DEPTH]; } S[MAXS]; // lg: logits row, -1 none
static int lg_ticket = -1; // the submission that writes the logits rows
static int ns, mtp; // mtp: drafts per verify, 0 auto
// Auto depth: the measured wall of a step of n sessions at depth d (seconds, smoothed; 0 unmeasured) and its samples.
static float cost[MAXS + 1][DEPTH + 1]; static int seen[MAXS + 1][DEPTH + 1];
static double t_last; static int n_last = -1, d_last;
static char err[256];

static int fail(const char *f, ...) { va_list v; va_start(v, f); vsnprintf(err, sizeof err, f, v); va_end(v); return -1; }
// A step without drafts encodes the next one and holds it: the next lisa_decode of the same sessions queues it at once,
// so the GPU does not wait for its encoding; any other use of the GPU drops it first.
static struct { int on, n, s[MAXS], len[MAXS]; } nx;
static void drop(void) { if (nx.on) gpu_release(0), nx.on = 0; }
// A verify submitted ahead of the host (q4_dverify), for session pend.s at pend.len: the next cycle finishes it, any
// other call first waits for it and drops it.
static struct { int on, s, len, ver, n, tic; } pend;
static void pend_drop(void) { if (pend.on) gpu_wait(pend.tic), pend.on = 0; }
static void lg_none(void) { for (int s = 0; s < MAXS; s++) S[s].lg = -1; }
static void settle(void) { drop(); gpu_begin(); gpu_wait(gpu_submit()); } // the queue runs in order: everything before is done

const lisa_chat *lisa_info(void) { return &q4_chat; }
const char *lisa_error(void) { return err; }
int lisa_ctx(void) { return q4_ctx; }

int lisa_load(const lisa_config *c) {
    static int loaded;
    if (loaded) return fail("a model is already loaded");
    ns = c->sessions > 0 ? c->sessions : 1;
    if (ns > MAXS) return fail("at most %d sessions", MAXS);
    if (c->kv && c->kv != 16 && c->kv != 8 && c->kv != 4) return fail("kv is 16, 8 or 4 bits");
    if (c->kv) q4_kv = c->kv;
    if (c->mtp < -1 || c->mtp > DEPTH) return fail("mtp is -1 to %d", DEPTH);
    mtp = c->mtp < 0 ? -1 : c->mtp;
    jmp_buf jb;
    if (setjmp(jb)) { die_jmp = NULL; return fail("%s", die_msg); } // the process should exit: the load is half done
    die_jmp = &jb;
    q4_load(c->model ? c->model : "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", ns, c->ctx, c->draft);
    die_jmp = NULL;
    loaded = 1;
    return 0;
}

int lisa_session(void) {
    pend_drop();
    for (int s = 0; s < ns; s++) if (!S[s].live) {
        S[s].live = 1; S[s].len = 0; S[s].draft = 0; S[s].exact = 0; S[s].lg = -1; S[s].until = 0; S[s].upto = INT_MAX; S[s].gpick = 0; S[s].ver++;
        S[s].smp = (lisa_sampler){0};
        for (int i = 0; i < DEPTH; i++) S[s].acc[i] = 0.7f * 4, S[s].tries[i] = 4; // prior: 70 % per index
        settle(); q4_clear(s);
        return s;
    }
    return fail("no free session (%d allocated)", ns);
}
void lisa_free(int s) { if (s >= 0 && s < ns) S[s].live = 0; }
int lisa_len(int s) { return S[s].len; }

// The whole session block: tokens, recurrent states, PLE history, QSA keys, key/value caches.
int lisa_fork(int s) {
    pend_drop();
    int d = lisa_session();
    if (d < 0) return -1;
    settle(); // the GPU may still be writing the source's draft
    lg_none();
    q4_copy(d, s, S[s].len); // what its length uses: a long context's empty cells stay behind
    S[d].len = S[s].len; S[d].draft = S[s].draft;
    memcpy(S[d].acc, S[s].acc, sizeof S[d].acc); memcpy(S[d].tries, S[s].tries, sizeof S[d].tries);
    return d;
}

// Snapshots: a header (magic, the model identity, the length, the draft flag and the acceptance statistics), then the
// session's memory for its tokens (q4_snapshot), whose first part is the tokens themselves.
typedef struct { char magic[8], id[120]; int len, draft; float acc[DEPTH], tries[DEPTH]; } Snap;
static FILE *snap_open(const char *path, Snap *h) {
    FILE *f = fopen(path, "rb");
    if (!f) { fail("cannot open %s", path); return NULL; }
    if (fread(h, sizeof *h, 1, f) != 1 || memcmp(h->magic, "LISASNP1", 8) || strncmp(h->id, q4_identity(), sizeof h->id)) {
        fclose(f); fail("%s: not a snapshot of this model and cache format", path); return NULL;
    }
    return f;
}
int lisa_save(int s, const char *path) {
    pend_drop();
    if (s < 0 || s >= ns || !S[s].live) return fail("no session %d", s);
    settle(); // the GPU may still be writing the session
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return fail("cannot write %s", tmp);
    Snap h = {.magic = "LISASNP1", .len = S[s].len, .draft = S[s].draft};
    snprintf(h.id, sizeof h.id, "%s", q4_identity());
    memcpy(h.acc, S[s].acc, sizeof h.acc); memcpy(h.tries, S[s].tries, sizeof h.tries);
    int bad = fwrite(&h, sizeof h, 1, f) != 1 || q4_snapshot(s, S[s].len, f, 1);
    bad |= fclose(f) != 0;
    if (bad || rename(tmp, path)) { unlink(tmp); return fail("cannot write %s", path); }
    return 0;
}
int lisa_peek(const char *path, int *tok, int cap) {
    Snap h; FILE *f = snap_open(path, &h);
    if (!f) return -1;
    int n = h.len < cap ? h.len : cap, ok = fread(tok, sizeof(int), (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok ? h.len : fail("%s: truncated", path);
}
int lisa_restore(int s, const char *path) {
    pend_drop();
    if (s < 0 || s >= ns || !S[s].live) return fail("no session %d", s);
    Snap h; FILE *f = snap_open(path, &h);
    if (!f) return -1;
    if (h.len + DEPTH + 4 > q4_ctx) { fclose(f); return fail("%s: %d tokens do not fit the context (%d)", path, h.len, q4_ctx); }
    settle();
    lg_none();
    int bad = q4_snapshot(s, h.len, f, 0);
    fclose(f);
    if (bad) { q4_clear(s); S[s].len = 0; S[s].draft = 0; return fail("%s: truncated", path); }
    S[s].len = h.len; S[s].draft = h.draft; S[s].gpick = 0;
    memcpy(S[s].acc, h.acc, sizeof h.acc); memcpy(S[s].tries, h.tries, sizeof h.tries);
    return 0;
}

int lisa_tokenize(const char *text, int len, int special, int *out, int cap) {
    int *t = malloc(sizeof(int) * ((size_t)len + 1)), n = tokenize(text, len, special, t);
    memcpy(out, t, sizeof(int) * (size_t)(n < cap ? n : cap));
    free(t);
    return n;
}
int lisa_piece(int tok, char *buf, int cap) { return tok_piece(tok, buf, cap); }
int lisa_eog(int tok) { return tok == Q4_EOS || tok == Q4_EOT; }

// A turn end the session may not take yet, at tokens[pos], replaced by the best other token of its logits row.
static int sampled(int s) { return S[s].smp.temperature > 0 && !S[s].exact; }
// The session's sampler and turn-end floor into the GPU's table, before a forward that picks for it.
static void smp_gpu(int s) {
    const lisa_sampler *p = &S[s].smp;
    if (sampled(s)) q4_sampler(s, p->temperature, p->top_k, p->top_p, p->min_p, p->seed, S[s].until);
    else q4_sampler(s, 0, 0, 0, 0, 0, S[s].until);
    S[s].gver = S[s].ver;
}
static void no_end(int s, int pos, int *tok, int row) {
    if (pos >= S[s].until || !lisa_eog(*tok) || row < 0) return;
    const float *lg = q4_logits(row);
    int b = -1, nv = q4_vocab();
    for (int t = 0; t < nv; t++) if (!lisa_eog(t) && (b < 0 || lg[t] > lg[b])) b = t;
    *tok = b;
}

// The sampled token at tokens[pos] from a logits row: temperature, then top_k, min_p and top_p over the best tokens,
// then inverse-CDF with one uniform from the seed and the position, so the pick is a function of the distribution, the
// seed and the position alone. A turn end the session may not take yet weighs nothing.
typedef struct { float l; int t; } Cand;
static uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static void sift(Cand *h, int n, int i) { // min-heap by logit
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && h[l].l < h[m].l) m = l;
        if (r < n && h[r].l < h[m].l) m = r;
        if (m == i) return;
        Cand t = h[i]; h[i] = h[m]; h[m] = t; i = m;
    }
}
static int cand_cmp(const void *a, const void *b) { float x = ((const Cand *)a)->l, y = ((const Cand *)b)->l; return x < y ? 1 : x > y ? -1 : 0; }
#define ENDS(t) ((t) == Q4_EOS || (t) == Q4_EOT)
static int top(const float *lg, int nv, int noend, int k, Cand *h) { // the k best tokens, best first
    int n = 0;
    for (int t = 0; t < nv; t++) {
        if (n == k && lg[t] <= h[0].l) continue;
        if (noend && ENDS(t)) continue;
        if (n < k) { h[n++] = (Cand){lg[t], t}; if (n == k) for (int i = k / 2 - 1; i >= 0; i--) sift(h, k, i); }
        else { h[0] = (Cand){lg[t], t}; sift(h, k, 0); }
    }
    qsort(h, (size_t)n, sizeof *h, cand_cmp);
    return n;
}
// The cuts over the best m tokens (best first), then the pick: z is the normalizer relative to the best token, 0 for
// the sum of the m.
static int pick_prefix(const Cand *c, int m, const lisa_sampler *sp, float z, double u, float inv) {
    static float *w;
    if (!w) w = malloc(sizeof(float) * (size_t)q4_vocab());
    float tot = 0, cum = 0, kept = 0;
    for (int i = 0; i < m; i++) tot += w[i] = expf((c[i].l - c[0].l) * inv);
    if (z <= 0) z = tot;
    for (int i = 0; i < m; i++) { // probabilities in descending order: the cuts keep a prefix
        if (i && sp->min_p > 0 && w[i] < sp->min_p) { m = i; break; }
        cum += w[i] / z;
        if (sp->top_p > 0 && sp->top_p < 1 && cum >= sp->top_p) { m = i + 1; break; }
    }
    for (int i = 0; i < m; i++) kept += w[i];
    float acc = 0, want = (float)u * kept;
    for (int i = 0; i < m; i++) if ((acc += w[i]) >= want) return c[i].t;
    return c[m - 1].t;
}

// Order as everywhere else: top_k, then min_p and top_p over what top_k kept, renormalized; without top_k, over the
// whole vocabulary.
static int sample_at(int s, int pos, int row) {
    static Cand *c;
    int nv = q4_vocab(), noend = pos < S[s].until;
    if (!c) c = malloc(sizeof(Cand) * (size_t)nv);
    const lisa_sampler *sp = &S[s].smp;
    const float *lg = q4_logits(row);
    float T = sp->temperature, inv = 1 / T;
    double u = ((mix64(sp->seed ^ mix64((uint64_t)pos)) >> 11) + 0.5) * 0x1.0p-53;
    int topp = sp->top_p > 0 && sp->top_p < 1, m;
    if (sp->top_k > 0) m = top(lg, nv, noend, sp->top_k, c);
    else {
        float mx = -INFINITY;
        for (int t = 0; t < nv; t++) mx = lg[t] > mx ? lg[t] : mx;
        if (noend && (lg[Q4_EOS] == mx || lg[Q4_EOT] == mx)) { mx = -INFINITY; for (int t = 0; t < nv; t++) if (!ENDS(t) && lg[t] > mx) mx = lg[t]; }
        float z = 0;
        for (int t = 0; t < nv; t++) z += expf((lg[t] - mx) * inv);
        if (noend) z -= expf((lg[Q4_EOS] - mx) * inv) + expf((lg[Q4_EOT] - mx) * inv);
        if (!topp && sp->min_p <= 0) { // the whole vocabulary, in token order
            float acc = 0, want = (float)u * z;
            int last = 0;
            for (int t = 0; t < nv; t++) {
                if (noend && ENDS(t)) continue;
                last = t;
                if ((acc += expf((lg[t] - mx) * inv)) >= want) return t;
            }
            return last;
        }
        // the best k tokens, k growing until the cuts fall inside them: top_p's mass, min_p's floor
        for (int k = 64;; k *= 4) {
            m = top(lg, nv, noend, k < nv ? k : nv, c);
            if (m < k) break;
            float cum = 0;
            for (int i = 0; topp && i < m; i++) cum += expf((c[i].l - mx) * inv) / z;
            int more = (topp && cum < sp->top_p) || (sp->min_p > 0 && expf((c[m - 1].l - mx) * inv) >= sp->min_p);
            if (!more) break;
        }
        return pick_prefix(c, m, sp, z, u, inv); // probabilities over the whole vocabulary
    }
    return pick_prefix(c, m, sp, 0, u, inv); // over what top_k kept, renormalized
}

// Rows [len, len + n) of session s in chunks; the MTP block reads every row too. After the last row the target's
// pick waits at tokens[len + n] and the MTP block's draft at tokens[len + n + 1].
int lisa_append(int s, const int *tok, int n) {
    pend_drop();
    int len = S[s].len, *tk = q4_tokens(s), prev = -1, T = 0;
    if (n <= 0) return 0;
    if (len + n + DEPTH + 4 > q4_ctx) return fail("context full (%d + %d of %d tokens)", len, n, q4_ctx);
    settle(); // the GPU may still be writing this session's draft
    lg_none();
    memcpy(tk + len, tok, sizeof(int) * (size_t)n);
    smp_gpu(s);
    for (int i = 0; i < n; i += Q4_ROWS) {
        T = n - i < Q4_ROWS ? n - i : Q4_ROWS;
        int last = i + T == n;
        gpu_begin();
        rows_seq(T, s, len + i); q4_forward(T, last);
        if (q4_dflash) { // the draft's context: the prompt's last Q4_DRING rows
            int r0 = len + n - Q4_DRING - (len + i);
            q4_commit(T, r0 > 0 ? r0 : 0);
        } else {
            // an exact session keeps the target's logits, for the pick its client makes: the MTP block catches up but
            // drafts nothing (its head would overwrite them)
            int keep = S[s].exact;
            rows_seq(T, s, len + i + 1); q4_mtp(T, q4_h(0, 0), last && !keep);
            if (last && !keep) { int r = T - 1; rows_seq(1, s, 0); q4_hcopy(1, 1, q4_h(1, 0), q4_hm(), &r); }
        }
        int cb = gpu_submit();
        if (prev >= 0) gpu_wait(prev);
        prev = cb;
    }
    // no wait at the end: the GPU runs the queue in order, and every step or append starts with a sync
    // the head ran on the last row alone; with a DFlash2 draft, the first step drafts
    S[s].len = len + n; S[s].draft = !S[s].exact && !q4_dflash; S[s].lg = S[s].exact || q4_dflash ? 0 : -1; S[s].gpick = 1; lg_ticket = prev;
    return 0;
}

// Drafts per session when n decode together: their verify rows, n * (d + 1), fit one forward of exact matvecs.
// Auto: the depth with the most expected tokens per second, sum over sessions of 1 + c0 + c0 c1 + ... (c_i the
// session's acceptance of index i) over the step's measured wall; a depth with fewer than 3 measurements is tried first.
static int depth(int n, const int *sess) {
    int top = mtp < 0 ? 0 : mtp ? mtp : DEPTH;
    while (top && n * (top + 1) > VROWS) top--;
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

// Without drafts: each session's pending pick is returned and its row runs, VROWS rows per forward, all in one
// submission; the GPU writes each row's pick after it. The same step for the next positions is encoded and held.
static int last_step = -1;
static void encode_plain(int n, const int *sess) {
    int p[MAXS];
    for (int i = 0; i < n; i++) p[i] = S[sess[i]].len;
    gpu_begin();
    for (int c = 0; c < n; c += VROWS) {
        int k = n - c < VROWS ? n - c : VROWS;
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
        if (i >= (n - 1) / VROWS * VROWS) S[s].lg = i % VROWS; // the last forward's rows keep their logits
        S[s].gpick = 1;
        out[i * LISA_STEP] = q4_tokens(s)[S[s].len]; nout[i] = 1;
        S[s].len++; S[s].draft = 0;
        room &= S[s].len + 5 <= q4_ctx;
    }
    if (room && !gpu_prof) { // the next step, held
        encode_plain(n, sess); gpu_hold();
        nx.on = 1; nx.n = n;
        for (int i = 0; i < n; i++) nx.s[i] = sess[i], nx.len[i] = S[sess[i]].len;
    }
    t_last = t; n_last = n; d_last = 0;
    return 0;
}

// One step for n sessions; tokens[len] of each is its pending pick.
// Sessions without a draft run that row and draft from it: one token. Sessions with a draft draft d - 1 more (all in
// the same MTP passes), verify their d + 1 rows in one target forward, keep the accepted rows (never past a turn end),
// roll the rest back, and run the MTP block over the kept rows, which drafts again: 1 to d + 1 tokens.
// lisa_decode's sampler for a session without its own; always 1 (a condition's convenience)
static int smp_own(int s, const lisa_sampler *smp) {
    if (smp && smp->temperature > 0 && !sampled(s) && !S[s].exact) S[s].smp = *smp, S[s].ver++;
    return 1;
}

// DFlash2 verify depth: the drafts verified with the pending pick, 1 to Q4_DBLOCK - 1, each cycle the one with the most
// expected tokens per second: 1 + q1 + q1 q2 + ... (q_i the draft's probability of proposal i) over the cycle's wall,
// measured per depth (dwall, smoothed; dseen its samples) and, for a depth not measured yet, scaled from the measured
// ones by 1 + 0.3 d.
static float dwall[Q4_VROWS]; static int dseen[Q4_VROWS]; // by rows - 1
static double dstat[3]; // tree steps: tokens kept, tokens expected, steps (LISA_DSTAT prints them at exit)
static int dsize[17]; static double dgpu[17], denc[17];
static void dstat_print(void) {
    if (!dstat[2]) return;
    fprintf(stderr, "tree: %.2f tokens a step, %.2f expected; rows (steps, ms):", dstat[0] / dstat[2], dstat[1] / dstat[2]);
    for (int n = 2; n <= Q4_VROWS; n++) if (dsize[n]) fprintf(stderr, " %d (%d, %.1f, gpu %.1f, encode %.2f)", n, dsize[n], 1000 * dwall[n - 1], 1000 * dgpu[n] / dsize[n], 1000 * denc[n] / dsize[n]);
    fprintf(stderr, "\n");
}
static double dt_last; static int dd_last;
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

// The draft proposes from the narrow tokens while the session's last 64 lie in them (Splash's rule), else the wide ones.
static int dwide(int s, int p) {
    const int *tk = q4_tokens(s);
    for (int i = p > 63 ? p - 63 : 0; i <= p; i++) if (tk[i] >= Q4_DNARROW && tk[i] < Q4_DSPECIAL) return 1;
    return 0;
}

// A whole cycle on the GPU (q4_dcycle, as Splash runs one): the host picks its rows before it runs, from the gains of
// the last cycle's tree and the measured wall of each size (Splash: nothing from the cycle's own draft), then waits
// once, for the kept tokens.
static float dgain[17] = {0, 1, 1.9f, 2.6f, 3.1f, 3.5f, 3.8f, 4, 4.2f, 4.3f, 4.4f, 4.5f, 4.6f, 4.6f, 4.7f, 4.7f, 4.8f};
// A cycle of n rows gives at most n tokens: no more rows than the session's client still takes (Splash sizes a lane's
// tree by its request's tokens left), at least 2.
static int choose_rows(int left) {
    double best = 0; int n = 2;
    for (int k = 2; k <= Q4_VROWS; k++) if (dgain[k] / dcost(k - 1) > best) best = dgain[k] / dcost(k - 1), n = k;
    n = getenv("LISA_TREEN") ? atoi(getenv("LISA_TREEN")) : n;
    return left < n ? (left > 2 ? left : 2) : n;
}
static int notree(void) { static int v = -1; if (v < 0) v = getenv("LISA_NOTREE") != NULL; return v; }
static int dflash_gpu(int s, int *out, int *nout, double t) {
    const int len = S[s].len;
    static int reg, ahead = -1;
    if (!reg++ && getenv("LISA_DSTAT")) atexit(dstat_print);
    if (ahead < 0) ahead = getenv("LISA_NOAHEAD") == NULL;
    if (pend.on && (pend.s != s || pend.len != len || pend.ver != S[s].ver || !S[s].draft)) pend_drop();
    int n, vt; // vt: the verify's submission
    if (pend.on) n = pend.n, vt = pend.tic, pend.on = 0;
    else {
        n = choose_rows(S[s].upto - len);
        gpu_begin();
        if (!S[s].draft) q4_draft(s, len, dwide(s, len));
        q4_dbase(len); q4_dverify(s, len, n);
        vt = gpu_submit();
    }
    gpu_begin();
    q4_dfinish(s, len, n, dwide(s, len), notree() || len + Q4_VROWS + 2 * Q4_VROWS + Q4_DBLOCK + 4 > q4_ctx);
    const double te = now();
    const int tic = gpu_submit();
    int n2 = 0;
    // the next cycle's verify, from where this one ends if it keeps every row; not past the session's last token (Splash
    // submits nothing ahead: a request that ends leaves the GPU idle for the next one)
    if (ahead && len + n < S[s].upto && len + n + 2 * Q4_VROWS + Q4_DBLOCK + 4 <= q4_ctx) {
        n2 = choose_rows(S[s].upto - len - n);
        gpu_begin(); q4_dverify(s, len + n, n2);
        pend = (typeof(pend)){1, s, -1, S[s].ver, n2, gpu_submit()};
    }
    gpu_wait(tic);
    dgpu[n] += gpu_time(tic) + gpu_time(vt); denc[n] += te - t; // the cycle's GPU time: its verify and its finish
    const int *o = q4_dcycle_out(), kept = o[0];
    for (int k = 0; k < kept; k++) out[k] = o[1 + k];
    *nout = kept;
    S[s].len = len + kept; S[s].gpick = 1; S[s].draft = 1;
    if (pend.on) pend.len = S[s].len;
    memcpy(dgain, q4_dcycle_gain(), sizeof dgain);
    dt_last = t; dd_last = n - 1;
    dstat[0] += kept; dstat[1] += dgain[n]; dstat[2] += 1; dsize[n]++;
    return 0;
}

// A DFlash2 step of a lone session: its draft block (unless it holds one), then the verify of its pending pick and the
// depth's proposals in one target forward; then (queued, not waited for) the rollback, the kept rows into the draft's
// context and the next block, from the new pending pick: 1 to depth + 1 tokens.
static int dflash(int s, int *out, int *nout) {
    int len = S[s].len, *tk = q4_tokens(s);
    double t = now(); // the wall since the previous step is that step's cost, when this one follows it at once
    if (dd_last && t - dt_last < 1) {
        float *c = &dwall[dd_last], x = (float)(t - dt_last);
        int k = dseen[dd_last]++;
        *c = k == 1 ? x : k > 1 ? 0.9f * *c + 0.1f * x : 0; // the first wall of a depth also builds its pipelines
    }
    drop(); lg_none();
    if (!notree() && S[s].len + 2 * Q4_VROWS + Q4_DBLOCK + 4 <= q4_ctx) return dflash_gpu(s, out, nout, t);
    // the greedy chain (LISA_NOTREE, or near the context's end): the block's probabilities choose the depth
    if (!S[s].draft) { gpu_begin(); q4_draft(s, len, dwide(s, len)); gpu_submit(); }
    gpu_begin(); gpu_wait(gpu_submit());
    const int d = getenv("LISA_TREEN") ? atoi(getenv("LISA_TREEN")) - 1 : ddepth(q4_dprob());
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
    rows_seq(k + 1, s, len); q4_commit(k + 1, 0);
    S[s].len = len + k + 1; S[s].gpick = 1; S[s].draft = 0;
    if (S[s].len + 2 * Q4_VROWS + 4 <= q4_ctx) q4_draft(s, S[s].len, dwide(s, S[s].len)), S[s].draft = 1;
    gpu_submit();
    dt_last = t; dd_last = d;
    return 0;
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
    gpu_begin(); gpu_wait(gpu_submit()); // the queue runs in order: the submission that made the pick is done
    int waited = 1;
    settle_pick(s, NULL, &waited);
    return q4_tokens(s)[S[s].len];
}
int lisa_decode(int n, const int *sess, const lisa_sampler *smp, int *out, int *nout) {
    if (n < 1 || n > MAXS) return fail("1 to %d sessions in one step", MAXS);
    double t = now(); // the wall since the previous step is that step's cost, when this one repeats its group
    if (n_last == n && t - t_last < 1) { // the first wall of a shape also builds its pipelines: not a measurement
        float *c = &cost[n][d_last], x = (float)(t - t_last);
        int k = seen[n][d_last]++;
        *c = k == 1 ? x : k > 1 ? 0.8f * *c + 0.2f * x : 0;
    }
    if (pend.on && !(n == 1 && sess[0] == pend.s && S[pend.s].len == pend.len)) pend_drop();
    int waited = 0;
    for (int i = 0; i < n; i++) settle_pick(sess[i], smp, &waited);
    int exact = 0;
    for (int i = 0; i < n; i++) exact |= S[sess[i]].exact, smp_gpu(sess[i]);
    if (q4_dflash) { // a lone session drafts by blocks; several, or an exact one, run plain steps that feed the draft
        if (n == 1 && !exact && S[sess[0]].len + 2 * Q4_VROWS + 4 <= q4_ctx) { n_last = -1; return dflash(sess[0], out, nout); }
        dd_last = 0;
        return plain(n, sess, out, nout, t);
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
    if (nf) { // sessions without a draft (nf <= VROWS): one row each and a draft from it
        int ids[VROWS];
        gpu_begin(); rows(nf, sf, pf); q4_forward(nf, 2);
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
            rows(m, sm, p); q4_mtp(m, h, 2); h = q4_h(1, 0);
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

int lisa_vocab(void) { return q4_vocab(); }
void lisa_exact(int s, int on) { if (s >= 0 && s < ns) S[s].exact = on, S[s].ver++; }
void lisa_min_len(int s, int len) { if (s >= 0 && s < ns) S[s].until = len, S[s].ver++; }
void lisa_max_len(int s, int len) { if (s >= 0 && s < ns) S[s].upto = len > 0 ? len : INT_MAX; }
void lisa_sample(int s, const lisa_sampler *smp) { if (s >= 0 && s < ns) S[s].smp = smp ? *smp : (lisa_sampler){0}, S[s].ver++; }
const float *lisa_logits(int s) {
    pend_drop();
    if (s < 0 || s >= ns || !S[s].exact || S[s].lg < 0) return NULL;
    if (lg_ticket >= 0) gpu_wait(lg_ticket); // unified memory: the rows are readable once their submission is done
    return q4_logits(S[s].lg);
}
// The pick sits at tokens[len]; the GPU wrote it before lisa_logits returned. A held next step reads it when it runs.
void lisa_pick(int s, int tok) { pend_drop(); if (s >= 0 && s < ns) q4_tokens(s)[S[s].len] = tok, S[s].draft = 0, S[s].gpick = 0; }
