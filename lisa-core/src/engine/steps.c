// lisa-core: the rows of a draft cycle: what each costs (tables measured at the start) and the choice they make.
#include "engine.h"
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>

// A cycle's step (Splash's StepCosts, runtime/model/StepCosts.cpp, at one lane): the rows with the most expected
// accepted tokens per cost. The costs are a table of points, measured when the model loads by forced cycles of a lane
// of its own (Runtime::measureDecodeSteps): each point the median of kReplays passes over every point, each pass from
// the prompt anew and starting its points a pass's share further along. The points follow the step's kernel classes
// (ops::ExecutionPlans::decodeRowClasses; on this target and one lane they start at 1, 2, 3, 4 and 16 rows, as Splash's
// start logs its table: 2:8 3:8 4:8 8:8 9:16 15:16 16:16) and the narrow cap's end at a draft's block, 8 rows; a MoE
// target's class rises with its rows, so a class of more than one row count is measured at its first and last rows and
// a step inside it costs the line between them. A step also costs k times its passes over history (a pass a draft's
// block of rows, times the history in thousands of tokens), k the least-squares slope through the origin of the
// cycles' walls less their price (each cycle weighing a 64th less than the next; a stall counted at twice the
// prediction).
static const double SC_DECAY = 1.0 - 1.0 / 64.0;
// A lane count's table (StepCosts' tables_[lanes - 1]): Splash measures one for each lane count at its start, as a
// step of as many rows costs more over more lanes (their drafts, their trees, their recurrent states)
static struct { int first, last, rises, cap; double ms; } scp[LANES + 1][SC_MAXP]; // cap: the most rows a lane of the step takes
static int scn[LANES + 1]; int sc_on[LANES + 1]; // by lanes: points; measured
static double sc_pte, sc_psq; double sc_k; // decayed passes x excess, passes squared, k
int sc_forced, sc_fcap; // a forced step's rows over its lanes (the measurement), or 0; its lane cap
int sc_warm;   // the start's warmup cycles, on prompts of one token
// The points of n lanes' steps (StepCosts' constructor), of n rows to 16 n: the classes are Splash's decodeRowClasses on
// this target (its measured tables' points), and one starts past a draft's block a lane, where a lane may take more
// rows than its draft's block (the wide cap). A class of the anchors alone has no point. From two lanes, the narrow
// cap's last step is measured at the wide cap too: what the wide cap adds (sc_price).
static void sc_points(int n) {
    static const int classes[] = {1, 2, 3, 9, 16, 17, 25, 26, 27, 33, 41, 49, 65, 97};
    const int most = n * SC_WIDE, narrow = n * SC_NARROW;
    int st[20], m = 0;
    for (unsigned i = 0; i < sizeof classes / sizeof *classes; i++) st[m++] = classes[i];
    st[m++] = narrow + 1;
    for (int i = 1; i < m; i++) for (int j = i; j > 0 && st[j] < st[j - 1]; j--) { int t = st[j]; st[j] = st[j - 1]; st[j - 1] = t; }
    int u = 0;
    for (int i = 0; i < m; i++) if (!u || st[i] != st[u - 1]) st[u++] = st[i];
    scn[n] = 0;
    for (int i = 0; i < u; i++) {
        const int first = st[i] > n ? st[i] : n, last = i + 1 < u && st[i + 1] - 1 < most ? st[i + 1] - 1 : most;
        if (first > last || last == n) continue;
        const int cap = last <= narrow ? SC_NARROW : SC_WIDE;
        if (first < last) {
            scp[n][scn[n]++] = (typeof(scp[0][0])){first, first, 0, cap, 0};
            scp[n][scn[n]++] = (typeof(scp[0][0])){first + 1, last, 1, cap, 0};
        } else scp[n][scn[n]++] = (typeof(scp[0][0])){first, last, 0, cap, 0};
        if (n > 1 && last == narrow) scp[n][scn[n]++] = (typeof(scp[0][0])){last, last, 0, SC_WIDE, 0};
    }
}
int passes_of(int rows) { return (rows + SC_NARROW - 1) / SC_NARROW; }
// The table's price of a step of `rows` rows over n lanes at a lane cap (StepCosts::price): a step at the wide cap in a
// narrow class costs what the wide cap adds at a draft's block a lane more, never less than nothing.
double sc_price(int n, int rows, int cap) {
    const typeof(scp[0][0]) *t = scp[n];
    int p = 0;
    double wider = 0;
    if (rows <= n) return t[0].ms;
    for (int i = 1; i < scn[n]; i++) if (t[i].last == t[i - 1].last && t[i].ms > t[i - 1].ms) wider = t[i].ms - t[i - 1].ms;
    while (p < scn[n] && t[p].last < rows) p++;
    if (p == scn[n]) p = scn[n] - 1;
    const double ms = t[p].rises && p ? t[p - 1].ms + (t[p].ms - t[p - 1].ms) * (rows - t[p - 1].last) / (double)(t[p].last - t[p - 1].last) : t[p].ms;
    return ms + (cap > t[p].cap ? wider : 0);
}
// A session's chances of its next cycle's rows (Splash's keepChances and laneCurve): the estimates of its last tree's
// draft rows past the anchor, best first, those on its lookup chain's path apart (n: -1 before its request's first
// tree, every row's chance 1 then); a tree of no draft row leaves them as they were.
static struct { int n, nj; float d[16], j[16]; } dch[MAXS];
void dch_reset(int s) { dch[s].n = -1; dch[s].nj = 0; }
static int fdesc(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x < y) - (x > y); }
void dkeep(int s, int lane) {
    const int *o = q4_dcycle_labels(lane), n = o[83];
    if (!n) return;
    dch[s].n = dch[s].nj = 0;
    for (int i = 0; i < n; i++) {
        const float e = ((const float *)o)[84 + i];
        if (o[100 + i]) dch[s].j[dch[s].nj++] = e; else dch[s].d[dch[s].n++] = e;
    }
    qsort(dch[s].d, dch[s].n, sizeof(float), fdesc); qsort(dch[s].j, dch[s].nj, sizeof(float), fdesc);
}
// The session's lookup chain on the host, before its rows are chosen (Splash's proposeLookup over its LookupIndex): the
// tokens after the latest earlier occurrence of the longest suffix (3 to 64 tokens) that ends at its anchor tk[len], at
// most `count`; their chances the cumulative products of the lookup rates at the match's length and each depth, for an
// unknown agreement (the host knows none). dtree's dlook finds the same chain on the GPU.
static int host_chain(int s, int len, int count, float *chance) {
    const int *tk = q4_tokens(s);
    int best = -1, bm = 0;
    for (int j = len - 1; j >= 0; j--) {
        if (tk[j] != tk[len]) continue;
        int m = 1;
        while (m < 64 && j - m >= 0 && tk[j - m] == tk[len - m]) m++;
        if (m > bm) bm = m, best = j; // the latest occurrence of the longest match
    }
    if (bm < 3) return 0;
    const float *cal = dcal_rates(s);
    const int l = lk_lbucket(bm);
    int n = 0; float c = 1;
    for (; n < count && best + 1 + n <= len; n++) chance[n] = c *= cal[(l * 6 + lk_dbucket(n)) * 4 + 3];
    return n;
}
// The lane's chances (Splash's laneCurve), best first, at most the rows it may take past its anchor; returns their count
static int lane_curve(int s, int left, float *c) {
    float ch[16]; int m = 0;
    const int depth = (left < Q4_VROWS ? left : Q4_VROWS) - 1;
    // the lane's chances (laneCurve): its last tree's draft rows (before its first tree, a draft's block of ones),
    // merged with its host chain's, or where it proposes none, those of its last chain's path its draft joined
    const int nc = depth > 0 ? host_chain(s, S[s].len, depth < Q4_VROWS - 1 ? depth : Q4_VROWS - 1, ch) : 0;
    if (dch[s].n < 0) for (; m < SC_NARROW - 1; m++) c[m] = 1;
    else for (int i = 0; i < dch[s].n; i++) c[m++] = dch[s].d[i];
    if (nc) for (int i = 0; i < nc; i++) c[m++] = ch[i];
    else if (dch[s].n >= 0) for (int i = 0; i < dch[s].nj; i++) c[m++] = dch[s].j[i];
    qsort(c, m, sizeof(float), fdesc);
    if (m > depth) m = depth > 0 ? depth : 0;
    if (m > Q4_VROWS - 1) m = Q4_VROWS - 1;
    return m;
}
// A cycle's rows (StepCosts::choose at one lane) from the lane's chances, best first, as far as they go (at most the
// tokens left past the anchor): of every step they fill, the one with the most expected tokens (1 plus the chances it
// holds, each clamped to [0, 1]) per price plus k times its passes, among equals the fewest rows; before the table is
// measured, a draft's block at the narrow cap as far as the chances fill it. *expect: its expected tokens.
int choose_rows(int s, int left, double *expect) {
    float c[48];
    const int m = lane_curve(s, left, c);
    *expect = 0;
    if (sc_forced) return sc_forced;
    if (checks.rows) return checks.rows;
    const double h = S[s].len / 1000.0;
    double e[SC_WIDE + 1], ps[SC_WIDE + 1]; // by rows
    e[1] = 1; ps[1] = h;
    const int cap = sc_on[1] ? SC_WIDE : SC_NARROW, most = cap < m + 1 ? cap : m + 1;
    for (int r = 2; r <= most; r++) {
        e[r] = e[r - 1] + (c[r - 2] < 0 ? 0 : c[r - 2] > 1 ? 1 : c[r - 2]);
        ps[r] = ps[r - 1] + (passes_of(r) - passes_of(r - 1)) * h;
    }
    if (!sc_on[1]) { *expect = e[most]; return most; }
    int best = 1; double bt = sc_price(1, 1, SC_NARROW) + sc_k * ps[1];
    for (int r = 2; r <= most; r++) {
        const double ms = sc_price(1, r, r > SC_NARROW ? SC_WIDE : SC_NARROW) + sc_k * ps[r];
        if (e[r] / ms > e[best] / bt) best = r, bt = ms;
    }
    *expect = e[best];
    return best;
}
// A cycle of n lanes that laid `total` rows, `ms` from its plan to its results (StepCosts::observeContext), `passes`
// the sum over its lanes of each lane's passes over its history in thousands of tokens: its wall, at most twice its
// predicted cost, less the table's price on its passes teaches k.
void sc_observe(int n, int total, int cap, double passes, double ms) {
    if (!sc_on[n]) return;
    const double table = sc_price(n, total, cap);
    const double wall = ms < 2 * (table + sc_k * passes) ? ms : 2 * (table + sc_k * passes);
    sc_pte = SC_DECAY * sc_pte + passes * (wall - table);
    sc_psq = SC_DECAY * sc_psq + passes * passes;
    sc_k = sc_psq > 0 && sc_pte > 0 ? sc_pte / sc_psq : 0;
}
// A cycle of n lanes (StepCosts::choose over the lanes' pooled chances): every lane its anchor and one row, then the
// pool's best chances a row each, whichever lane holds them (a lane 16 rows at most), as far as the step with the most
// expected tokens per millisecond goes, by the lane count's table. rows: each lane's; returns the expected tokens.
double choose_lanes(int n, const int *sess, int *rows) {
    struct { float c; int l; } pool[LANES * 16], t;
    int np = 0, total = 0, cnt[LANES], cap = SC_NARROW; double e = n, hl[LANES], ps = 0;
    for (int i = 0; i < n; i++) {
        float c[48];
        const int s = sess[i], left = S[s].upto - S[s].len, m = lane_curve(s, left, c);
        cnt[i] = rows[i] = 1; total++; hl[i] = S[s].len / 1000.0; ps += hl[i];
        for (int k = 0; k < m; k++) pool[np].c = c[k], pool[np++].l = i;
    }
    for (int a = 1; a < np; a++) { t = pool[a]; int b = a; while (b && pool[b - 1].c < t.c) pool[b] = pool[b - 1], b--; pool[b] = t; }
    if (sc_forced) { // the measurement: the step's rows over lanes whose chances are all one, a row each in turn
        for (int i = 0; i < n; i++) rows[i] = sc_forced / n + (i < sc_forced % n);
        return 0;
    }
    if (checks.rows) {
        const int r = checks.rows < Q4_VROWS ? checks.rows : Q4_VROWS;
        for (int i = 0; i < n; i++) rows[i] = r < 2 ? 2 : r;
        return 0;
    }
    const int on = sc_on[n];
    double be = e, bt = on ? sc_price(n, total, cap) + sc_k * ps : 1;
    for (int k = 0; k < np; k++) {
        const int l = pool[k].l;
        if (cnt[l] == Q4_VROWS) continue;
        if (++cnt[l] == SC_NARROW + 1) ps += hl[l], cap = SC_WIDE; // its second pass over its history
        total++;
        e += pool[k].c < 0 ? 0 : pool[k].c > 1 ? 1 : pool[k].c;
        // before the table is measured, a draft's block a lane as far as the chances fill it
        const double ms = on ? sc_price(n, total, cap) + sc_k * ps : 1;
        if (on ? e / ms > be / bt : cnt[l] <= SC_NARROW) { be = e; bt = ms; memcpy(rows, cnt, sizeof(int) * n); }
    }
    return be;
}

// The tables' points measured (Runtime::measureDecodeSteps, a lane count after another up to the sessions the engine
// serves): lanes of their own on a prompt of one token, which ignore the stop tokens, run a cycle of each point's rows
// forced, timed from its plan to its results; kReplays passes, each from the prompts anew, pass r starting at point
// r * points / kReplays; a point costs the median of its replays.
// Replays of n lanes' points (every point, or point `only` alone, from the prompts anew each replay) into rep
static int sc_replay(int n, int only, double rep[SC_REPLAYS][SC_MAXP]) {
    for (int r = 0; r < SC_REPLAYS; r++) {
        int ss[LANES], out[LANES * LISA_STEP], nout[LANES];
        for (int i = 0; i < n; i++) {
            const int tok = i;
            if ((ss[i] = lisa_session()) < 0 || lisa_append(ss[i], &tok, 1)) return -1;
        }
        gpu_idle(); // the prompts are done before the first cycle is timed
        // each lane goes on from its prompt's token again, not from the prompt's pick (Splash's prepareWarmupDecode), so
        // the steps run over the same tokens, and the experts they route, whatever the model would have picked
        for (int i = 0; i < n; i++) lisa_pick(ss[i], i);
        // a lane's first cycle after its prompt costs more: every point is the first in one replay at most, and a
        // point replayed alone follows a cycle that is not timed
        for (int i = only < 0 ? 0 : -1; i < (only < 0 ? scn[n] : 1); i++) {
            const int p = only < 0 ? (i + r * scn[n] / SC_REPLAYS) % scn[n] : only;
            sc_forced = scp[n][p].last; sc_fcap = scp[n][p].cap;
            const double t0 = now();
            if (lisa_decode(n, ss, NULL, out, nout)) return -1;
            rep[r][p] = 1000 * (now() - t0);
        }
        sc_forced = 0;
        for (int i = 0; i < n; i++) lisa_free(ss[i]);
    }
    return 0;
}
static double median3(double a, double b, double c) {
    double t;
    if (a > b) t = a, a = b, b = t;
    if (b > c) t = b, b = c, c = t;
    if (a > b) t = a, a = b, b = t;
    return b;
}
// The tables on disk, for later starts of this model, draft and key/value format on this Mac (Splash's
// rememberStepCosts and recallStepCosts): ~/.cache/lisa/steps-<hash>.txt, a line a lane count, "lanes rows:cap:ms ...".
// A line that does not name the lane count's points leaves it unmeasured (another build's classes).
static char sc_path[700];
static void sc_file(const char *model, const char *draft) {
    uint64_t h = 1469598103934665603ull;
    char key[1200]; snprintf(key, sizeof key, "%s|%s|kv%d|ctx%d", model, draft, q4_kv, q4_ctx);
    for (const char *c = key; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
    const char *home = getenv("HOME");
    if (!home || checks.nostepcache) { sc_path[0] = 0; return; }
    snprintf(sc_path, sizeof sc_path, "%s/.cache/lisa/steps-%016llx.txt", home, (unsigned long long)h);
}
static void sc_recall(int most) {
    FILE *f = sc_path[0] ? fopen(sc_path, "r") : NULL;
    if (!f) return;
    char line[2048];
    while (fgets(line, sizeof line, f)) {
        char *c = line; int used = 0, n = 0, ok = 1; double ms[SC_MAXP];
        if (sscanf(c, "%d%n", &n, &used) != 1 || n < 1 || n > most) continue;
        c += used;
        for (int p = 0; p < scn[n] && ok; p++) {
            int last = 0, cap = 0;
            ok = sscanf(c, " %d:%d:%lf%n", &last, &cap, &ms[p], &used) == 3 && last == scp[n][p].last && cap == scp[n][p].cap && ms[p] > 0 && isfinite(ms[p]);
            c += used;
        }
        while (ok && (*c == ' ' || *c == '\n')) c++;
        if (!ok || *c) continue;
        for (int p = 0; p < scn[n]; p++) scp[n][p].ms = ms[p];
        sc_on[n] = 1;
    }
    fclose(f);
}
static void sc_remember(int most) {
    if (!sc_path[0]) return;
    char dir[700], tmp[720];
    snprintf(dir, sizeof dir, "%s", sc_path);
    for (char *c = dir + 1; *c; c++) if (*c == '/') { *c = 0; mkdir(dir, 0755); *c = '/'; }
    snprintf(tmp, sizeof tmp, "%s.%d", sc_path, (int)getpid());
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    for (int n = 1; n <= most; n++) {
        fprintf(f, "%d", n);
        for (int p = 0; p < scn[n]; p++) fprintf(f, " %d:%d:%.6f", scp[n][p].last, scp[n][p].cap, scp[n][p].ms);
        fprintf(f, "\n");
    }
    if (fclose(f) || rename(tmp, sc_path)) unlink(tmp);
}
int sc_measure(const char *model, const char *draft) {
    const int most = ns < LANES ? ns : LANES;
    const int say = checks.stat;
    double rep[SC_REPLAYS][SC_MAXP];
    for (int n = 1; n <= LANES; n++) sc_points(n);
    if (!q4_dflash || checks.notable) return 0; // without tables a cycle takes a draft's block a lane
    sc_file(model, draft);
    sc_recall(most);
    int kept = 1;
    for (int n = 1; n <= most; n++) kept = kept && sc_on[n];
    // Kept tables' level, checked once (StepCosts::level): the one-lane table's largest step, timed now; a table more
    // than a fifth above its median was measured on a busier Mac, or this Mac or build changed: all are measured again
    if (kept) {
        const int p = scn[1] - 1;
        const double table = scp[1][p].ms;
        if (sc_replay(1, p, rep) || sc_replay(1, p, rep)) return -1; // the first replays create the step's pipelines and touch its pages
        const double m = median3(rep[0][p], rep[1][p], rep[2][p]);
        if (say) fprintf(stderr, "decode step costs as an earlier start measured them, checked: a step of %d rows over 1 lane takes %.2f %.2f %.2f ms, the table's %.2f ms\n", scp[1][p].last, rep[0][p], rep[1][p], rep[2][p], table);
        if (table > 1.2 * m) kept = 0;
    }
    if (!kept) {
        for (int n = 1; n <= most; n++) { // the first a start measures replaces the kept set
            sc_on[n] = 0;
            if (sc_replay(n, -1, rep)) return -1;
            for (int p = 0; p < scn[n]; p++) scp[n][p].ms = median3(rep[0][p], rep[1][p], rep[2][p]);
            sc_on[n] = 1;
        }
        sc_remember(most);
    }
    if (say) for (int n = 1; n <= most; n++) {
        fprintf(stderr, "decode step costs of %d lane%s%s:", n, n > 1 ? "s" : "", kept ? " as an earlier start measured them" : "");
        for (int p = 0; p < scn[n]; p++) fprintf(stderr, " %d:%d:%.3f", scp[n][p].last, scp[n][p].cap, scp[n][p].ms);
        fprintf(stderr, "\n");
    }
    dstat_clear();
    return 0;
}
