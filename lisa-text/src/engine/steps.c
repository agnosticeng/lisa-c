// lisa-text: the rows of a draft cycle: what each costs (tables measured at the start) and the choice they make.
#include "engine.h"
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>

// A cycle's step (Splash's StepCosts): the rows with the most expected accepted tokens per cost. A lane count's table
// is measured at the start by forced cycles of lanes of its own (Runtime::measureDecodeSteps): a point is the most rows
// of a class that runs the same kernels (ops::ExecutionPlans::decodeRowClasses); where a class spans several rows its
// first is a point too, and a step between them costs the line between (a MoE target's class rises with its rows). A
// step also costs history_cost times its passes over history (a pass a draft's block of rows, times the history in
// thousands of tokens): the least-squares slope through the origin of the cycles' walls less their price, each cycle
// weighing a 64th less than the next, a stall counted at twice the prediction.
enum { POINTS = 40, REPLAYS = 3 };
static struct Table { int on, n; struct Point { int rows, cap, rises; double ms; } p[POINTS]; } table[LANES + 1]; // by lanes; cap: the most rows a lane of the step takes
struct Forced forced;
double history_cost;
static void points(int n) {
    static const uint8_t starts[] = {1, 2, 3, 9, 16, 17, 25, 26, 27, 33, 41, 49, 65, 97}; // the classes' first rows
    const int most = n * WIDE, narrow = n * NARROW; // past a draft's block a lane, lanes may take more: the wide cap
    struct Table *t = &table[n];
    t->n = 0;
    for (int first = n, last; first <= most; first = last + 1) {
        for (last = first; last < most && last != narrow && !memchr(starts, last + 1, sizeof starts); last++) {}
        if (last == n) continue; // the anchors alone
        const int cap = last <= narrow ? NARROW : WIDE;
        if (first < last) t->p[t->n++] = (struct Point){first, cap, 0, 0};
        t->p[t->n++] = (struct Point){last, cap, first < last, 0};
        if (n > 1 && last == narrow) t->p[t->n++] = (struct Point){last, WIDE, 0, 0}; // what the wide cap adds
    }
}
// The price of `rows` rows over n lanes at a lane cap (StepCosts::price); the wide cap in a narrow class costs what it
// adds at a draft's block a lane
double step_price(int n, int rows, int cap) {
    const struct Table *t = &table[n];
    const struct Point *p = t->p, *end = p + t->n;
    double wider = 0;
    if (!t->on) return 0;
    if (rows <= n) return p->ms;
    for (const struct Point *q = p + 1; q < end; q++) if (q->rows == q[-1].rows) wider = fmax(0, q->ms - q[-1].ms);
    while (p + 1 < end && p->rows < rows) p++;
    const double ms = p->rises ? p[-1].ms + (p->ms - p[-1].ms) * (rows - p[-1].rows) / (double)(p->rows - p[-1].rows) : p->ms;
    return ms + (cap > p->cap ? wider : 0);
}
// A cycle's wall (StepCosts::observeContext); passes: the sum of its lanes' passes over their histories
static double excess, square;
void observe_wall(int n, int total, int cap, double passes, double ms) {
    if (!table[n].on) return;
    const double price = step_price(n, total, cap), decay = 1 - 1.0 / 64;
    excess = decay * excess + passes * (fmin(ms, 2 * (price + history_cost * passes)) - price);
    square = decay * square + passes * passes;
    history_cost = square > 0 && excess > 0 ? excess / square : 0;
}

// A session's chances of its next cycle's rows (Splash's keepChances): the estimates of its last tree's draft rows past
// the anchor, those on its lookup chain's path apart. n -1 before its request's first tree: a draft's block of ones.
static struct { int n, joined; float own[16], chain[16]; } chances[MAXS];
void steps_reset(void) { memset(table, 0, sizeof table); memset(chances, 0, sizeof chances); memset(&forced, 0, sizeof forced); history_cost = excess = square = 0; }
void chances_reset(int s) { chances[s].n = -1; chances[s].joined = 0; }
void chances_keep(int s, int lane) {
    const int *o = q4_dcycle_labels(lane), n = o[83];
    if (n) chances[s].n = chances[s].joined = 0; // a tree of no draft row leaves them as they were
    for (int i = 0; i < n; i++) {
        const float e = ((const float *)o)[84 + i];
        if (o[100 + i]) chances[s].chain[chances[s].joined++] = e; else chances[s].own[chances[s].n++] = e;
    }
}
// The session's lookup chain on the host (Splash's proposeLookup), as dlook finds it on the GPU: the tokens after the
// latest earlier occurrence of the longest suffix (3 to 64 tokens) that ends at its pending pick, at most `most`; their
// chances the running products of the lookup rates, for an unknown agreement.
static int chain(int s, int most, float *c) {
    const int *tk = sess_tokens(s), len = S[s].len;
    int at = -1, match = 2, n = 0; float p = 1;
    for (int j = len - 1; j >= 0; j--) {
        int m = 0;
        while (m < 64 && m <= j && tk[j - m] == tk[len - m]) m++;
        if (m > match) match = m, at = j;
    }
    for (; at >= 0 && n < most && at + n < len && tk[at + 1 + n] >= 0; n++) c[n] = p *= (float)lookup_rate(sampled(s), match, n, 3);
    return n;
}
typedef struct { float c; int lane; } Chance;
static int likelier(const void *a, const void *b) { const Chance *x = a, *y = b; return x->c != y->c ? (x->c < y->c ? 1 : -1) : x->lane - y->lane; }
// A lane's chances (laneCurve), best first, at most the rows it may take past its anchor
static int lane_chances(int s, int lane, Chance *out) {
    const int left = S[s].upto - S[s].len, most = left < 1 ? 0 : (left < WIDE ? left : WIDE) - 1;
    Chance c[16 + 16]; float ch[16]; int m = 0;
    const int n = chain(s, most, ch);
    if (chances[s].n < 0) for (; m < NARROW - 1; m++) c[m].c = 1;
    for (int i = 0; i < chances[s].n; i++) c[m++].c = chances[s].own[i];
    for (int i = 0; i < (n ? n : chances[s].joined); i++) c[m++].c = n ? ch[i] : chances[s].chain[i];
    for (int i = 0; i < m; i++) c[i].lane = lane, c[i].c = fminf(fmaxf(c[i].c, 0), 1);
    qsort(c, m, sizeof *c, likelier);
    m = m < most ? m : most;
    memcpy(out, c, sizeof *c * m);
    return m;
}
// A cycle's rows (StepCosts::choose over the lanes' pooled chances): every lane its anchor, then the pool's best chances
// a row each, whichever lane holds them, as far as the step with the most expected tokens per millisecond goes, among
// equals the fewest rows; before the table is measured, a draft's block a lane. rows: each lane's; returns the expected tokens.
double choose_rows(int n, const int *sess, int *rows) {
    Chance pool[LANES * WIDE];
    int m = 0, taken[LANES], cap = NARROW, total = n;
    double expect = n, best = n, price, passes = 0;
    for (int i = 0; i < n; i++) {
        taken[i] = 1; passes += S[sess[i]].len / 1000.0;
        rows[i] = forced.rows ? forced.rows / n + (i < forced.rows % n) : checks.rows ? (checks.rows < 2 ? 2 : checks.rows > WIDE ? WIDE : checks.rows) : 1;
        m += lane_chances(sess[i], i, pool + m);
    }
    if (forced.rows || checks.rows) return 0;
    qsort(pool, m, sizeof *pool, likelier);
    price = step_price(n, total, cap) + history_cost * passes;
    for (int k = 0; k < m; k++) {
        const int l = pool[k].lane;
        if (taken[l] == (table[n].on ? WIDE : NARROW)) continue;
        if (++taken[l] == NARROW + 1) passes += S[sess[l]].len / 1000.0, cap = WIDE; // its second pass over its history
        expect += pool[k].c;
        const double ms = step_price(n, ++total, cap) + history_cost * passes;
        if (!table[n].on || expect / ms > best / price) best = expect, price = ms, memcpy(rows, taken, sizeof(int) * n);
    }
    return best;
}

// n lanes' points timed REPLAYS times (or point `only` alone), each from the prompts anew, a replay starting a share of
// the points further along: lanes on a prompt of one token, which ignore the turn ends, run a cycle of each point's rows.
static int replay(int n, int only, double ms[REPLAYS][POINTS]) {
    const struct Table *t = &table[n];
    for (int r = 0; r < REPLAYS; r++) {
        int ss[LANES], out[LANES * LISA_STEP], nout[LANES];
        for (int i = 0; i < n; i++) if ((ss[i] = lisa_session()) < 0 || lisa_append(ss[i], &i, 1)) return -1;
        gpu_idle(); // the prompts are done before the first cycle is timed
        // each lane goes on from its prompt's token again (Splash's prepareWarmupDecode), so the steps run over the same
        // tokens, and the experts they route, whatever the model would have picked
        for (int i = 0; i < n; i++) lisa_pick(ss[i], i);
        // a lane's first cycle after its prompt costs more: a point replayed alone follows one that is not timed
        for (int i = only < 0 ? 0 : -1; i < (only < 0 ? t->n : 1); i++) {
            const int p = only < 0 ? (i + r * t->n / REPLAYS) % t->n : only;
            forced.rows = t->p[p].rows; forced.cap = t->p[p].cap;
            const double t0 = now();
            const int bad = lisa_decode(n, ss, NULL, out, nout);
            ms[r][p] = 1000 * (now() - t0);
            forced.rows = 0;
            if (bad) return -1;
        }
        for (int i = 0; i < n; i++) lisa_free(ss[i]);
    }
    return 0;
}
static double median(double ms[REPLAYS][POINTS], int p) { const double a = ms[0][p], b = ms[1][p], c = ms[2][p]; return fmax(fmin(a, b), fmin(fmax(a, b), c)); }

// The tables on disk, for later starts of this model, draft and context on this Mac (Splash's rememberStepCosts):
// ~/.cache/lisa/steps-<hash>.txt, a line a lane count, "lanes rows:cap:ms ...". A line of other points is not read.
static void recall(const char *path, int most) {
    FILE *f = fopen(path, "r");
    char line[2048];
    while (f && fgets(line, sizeof line, f)) {
        int used = 0, n = 0, k = 0;
        if (sscanf(line, "%d%n", &n, &used) != 1 || n < 1 || n > most) continue;
        struct Table t = table[n];
        for (const char *c = line + used; k < t.n; k++, c += used) {
            int rows, cap;
            if (sscanf(c, " %d:%d:%lf%n", &rows, &cap, &t.p[k].ms, &used) != 3 || rows != t.p[k].rows || cap != t.p[k].cap || !(t.p[k].ms > 0)) break;
        }
        if (k == t.n) t.on = 1, table[n] = t;
    }
    if (f) fclose(f);
}
static void print(FILE *f, int most) {
    for (int n = 1; n <= most; n++) {
        fprintf(f, "%d", n);
        for (int p = 0; p < table[n].n; p++) fprintf(f, " %d:%d:%.6f", table[n].p[p].rows, table[n].p[p].cap, table[n].p[p].ms);
        fprintf(f, "\n");
    }
}
static void remember(char *path, int most) {
    char tmp[720];
    for (char *c = path + 1; (c = strchr(c, '/')); *c++ = '/') *c = 0, mkdir(path, 0755);
    snprintf(tmp, sizeof tmp, "%s.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    print(f, most);
    if (fclose(f) || rename(tmp, path)) unlink(tmp);
}
int measure_steps(const char *model, const char *draft) {
    const int most = ns < LANES ? ns : LANES;
    double ms[REPLAYS][POINTS];
    char path[700] = "", key[1200];
    for (int n = 1; n <= LANES; n++) points(n);
    if (!q4_dflash || checks.notable) return 0; // without tables a cycle takes a draft's block a lane
    uint64_t h = 1469598103934665603ull;
    snprintf(key, sizeof key, "%s|%s|kv8|ctx%d", model, draft, sess_ctx);
    for (const char *c = key; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
    const char *home = checks.nostepcache ? NULL : getenv("HOME");
    if (home) snprintf(path, sizeof path, "%s/.cache/lisa/steps-%016llx.txt", home, (unsigned long long)h), recall(path, most);
    int kept = 1;
    for (int n = 1; n <= most; n++) kept &= table[n].on;
    if (kept) { // their level, checked once (StepCosts::level): a table more than a fifth above the one-lane table's largest step now was measured on a busier Mac
        const int p = table[1].n - 1;
        if (replay(1, p, ms) || replay(1, p, ms)) return -1; // the first replays create the step's pipelines and touch its pages
        kept = table[1].p[p].ms <= 1.2 * median(ms, p);
    }
    for (int n = 1; n <= most && !kept; n++) {
        table[n].on = 0;
        if (replay(n, -1, ms)) return -1;
        for (int p = 0; p < table[n].n; p++) table[n].p[p].ms = median(ms, p);
        table[n].on = 1;
    }
    if (!kept && *path) remember(path, most);
    if (checks.stat) fprintf(stderr, "decode step costs (%s):\n", kept ? "kept" : "measured"), print(stderr, most);
    cycle_clear();
    return 0;
}
