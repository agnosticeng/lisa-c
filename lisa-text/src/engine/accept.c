// lisa-text: how likely the target keeps a draft's token: a model fitted as cycles go, and lookup rates.
#include "engine.h"
#include <math.h>

// Splash's acceptance model (VerifyBudget) and lookup rates (LookupAcceptance), greedy sessions' and sampled ones' apart,
// which dtree's estimates read (q4_dlane's cal). The model: a draft step of probability q at proposal position p is
// accepted with probability sigmoid(slope logit(q) + intercept[p]), from a prior refitted every 64 cycles to the last
// 4096 labels (a maximum a posteriori fit by damped Newton steps); a label whose cap bounds its chance is the cap's.
// The rates: a lookup token's chance by the match's length, its depth and its agreement with the draft, a fitted table
// that counts of the cycles' own outcomes, decayed by half every 4096 labels, move.
enum { POSITIONS = 7, TERMS = 1 + POSITIONS, LABELS = 4096, REFIT = 64 };
typedef struct { float feature, cap; int position, accepted; } Label;
#define PRIOR {0.7, 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45}
static const double prior[TERMS] = PRIOR;
static float terms[2][TERMS] = {PRIOR, PRIOR};
static struct Policy { int n, next; Label label[LABELS]; double count[6][6][4][2]; } policy[2]; // count: accepted, labels
void accept_reset(void) { for (int p = 0; p < 2; p++) for (int i = 0; i < TERMS; i++) terms[p][i] = (float)prior[i]; memset(policy, 0, sizeof policy); }

static double inside(double p) { return p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p; }
static double precision(int i) { return i ? 4.0 : 50.0; }
static int capped(const Label *l, double z) { const double c = inside(l->cap); return l->cap < 1 && z > log(c / (1 - c)); }
static double objective(const struct Policy *m, const double *t) {
    double v = 0;
    for (const Label *l = m->label; l < m->label + m->n; l++) {
        const double z = t[0] * l->feature + t[1 + l->position], c = inside(l->cap), a = l->accepted ? z : -z;
        v += capped(l, z) ? -(l->accepted ? log(c) : log1p(-c)) : a > 0 ? log1p(exp(-a)) : -a + log1p(exp(a));
    }
    for (int i = 0; i < TERMS; i++) v += 0.5 * precision(i) * (t[i] - prior[i]) * (t[i] - prior[i]);
    return v;
}
static void fit(const struct Policy *m, float *out) {
    double t[TERMS], at;
    for (int i = 0; i < TERMS; i++) t[i] = out[i];
    at = objective(m, t);
    for (int it = 0; it < 16; it++) {
        // the gradient, and the curvature: every term's own, and the slope's with each intercept (the intercepts share none)
        double g[TERMS], own[TERMS], cross[TERMS] = {0}, step[TERMS], to[TERMS], v = at, scale = 1, most = 0;
        for (int i = 0; i < TERMS; i++) own[i] = precision(i), g[i] = own[i] * (t[i] - prior[i]);
        for (const Label *l = m->label; l < m->label + m->n; l++) {
            const int b = 1 + l->position;
            const double z = t[0] * l->feature + t[b], p = 1 / (1 + exp(-z)), miss = p - l->accepted, w = p * (1 - p);
            if (capped(l, z)) continue;
            g[0] += miss * l->feature; g[b] += miss;
            own[0] += w * l->feature * l->feature; own[b] += w; cross[b] += w * l->feature;
        }
        for (int i = 1; i < TERMS; i++) g[0] -= cross[i] / own[i] * g[i], own[0] -= cross[i] / own[i] * cross[i];
        step[0] = g[0] / own[0];
        for (int i = 1; i < TERMS; i++) step[i] = (g[i] - cross[i] * step[0]) / own[i];
        int halved = 0;
        do {
            for (int i = 0; i < TERMS; i++) to[i] = t[i] - scale * step[i];
            v = objective(m, to); scale *= 0.5;
        } while (!(v <= at) && ++halved < 30);
        if (halved == 30) break;
        for (int i = 0; i < TERMS; i++) most = fmax(most, fabs(to[i] - t[i])), t[i] = to[i];
        at = v;
        if (most < 1e-9) break;
    }
    for (int i = 0; i < TERMS; i++) out[i] = (float)t[i];
}

// Splash's fitted table, in thousandths: [match length 3, 4-7, 8-15, 16-31, 32-63, 64][depth 0, 1, 2-3, 4-7, 8-15, 16+]
// [agreement: the draft's top candidate, another candidate, none, unknown]
static const short table[6][6][4] = {
    {{966, 214, 125, 648}, {973, 307, 232, 709}, {980, 516, 559, 787}, {979, 652, 732, 830}, {973, 569, 551, 856}, {979, 634, 617, 911}},
    {{975, 249, 153, 749}, {980, 349, 276, 798}, {985, 564, 614, 857}, {984, 694, 775, 888}, {980, 616, 607, 906}, {984, 678, 670, 943}},
    {{981, 307, 163, 812}, {985, 419, 292, 851}, {989, 634, 633, 897}, {988, 753, 789, 920}, {985, 682, 626, 933}, {989, 738, 688, 960}},
    {{987, 327, 220, 867}, {990, 441, 374, 896}, {992, 655, 714, 929}, {992, 770, 844, 946}, {990, 702, 708, 955}, {992, 756, 761, 973}},
    {{995, 648, 439, 935}, {996, 750, 624, 950}, {997, 878, 874, 967}, {997, 927, 937, 975}, {996, 899, 871, 979}, {997, 921, 898, 988}},
    {{999, 955, 859, 993}, {1000, 972, 928, 995}, {1000, 988, 982, 997}, {1000, 993, 992, 997}, {1000, 990, 981, 998}, {1000, 993, 986, 999}},
};
static int bits(int x) { return x ? 32 - __builtin_clz((unsigned)x) : 0; }
static int bucket(int b) { return b < 5 ? b : 5; }
static double rate(const struct Policy *m, int l, int d, int a) { const double *c = m->count[l][d][a]; return (c[0] + 4 * (float)(table[l][d][a] / 1000.0)) / (c[1] + 4); }
double lookup_rate(int smp, int match, int depth, int agreement) { return rate(&policy[smp], bucket(bits(match) - 2), bucket(bits(depth)), agreement); }
static void observe_lookup(struct Policy *m, int match, const int *agreement, int verified, int took) {
    const int n = took + 1 < verified ? took + 1 : verified;
    const double decay = exp2(-(double)n / LABELS);
    for (int i = 0; i < 6 * 6 * 4 * 2; i++) (&m->count[0][0][0][0])[i] *= decay;
    for (int d = 0; d < n; d++) {
        double (*c)[2] = m->count[bucket(bits(match) - 2)][bucket(bits(d))];
        c[agreement[d]][0] += d < took; c[agreement[d]][1] += 1;
        if (agreement[d] != 3) c[3][0] += d < took, c[3][1] += 1;
    }
}

uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// dtree's estimates for a session: the model's terms, the rates, then a sampled session's temperature and its cycle's
// noise, which draws its tree's children (Splash's cycleNoise)
const float *estimates(int s) {
    static struct { float terms[TERMS], rate[6][6][4], temperature; uint32_t noise[2]; } e;
    static uint64_t cycles;
    _Static_assert(sizeof e == Q4_DCAL * 4, "dtree's layout");
    const int smp = sampled(s);
    const uint64_t noise = smp ? mix64(S[s].smp.seed ^ mix64(++cycles)) : 0;
    memcpy(e.terms, terms[smp], sizeof e.terms);
    for (int l = 0; l < 6; l++) for (int d = 0; d < 6; d++) for (int a = 0; a < 4; a++) e.rate[l][d][a] = (float)rate(&policy[smp], l, d, a);
    e.temperature = smp ? S[s].smp.temperature : 0;
    memcpy(e.noise, &noise, sizeof noise);
    return (const float *)&e;
}
// A finished cycle's labels (q4_dcycle_labels) into the model and the rates
void observe_labels(int s, int lane) {
    static long cycles;
    const int *o = q4_dcycle_labels(lane);
    struct Policy *m = &policy[sampled(s)];
    const struct { int position; float feature; int accepted; float cap; } *from = (const void *)(o + 1);
    for (int k = 0; k < o[0]; k++) {
        const Label l = {from[k].feature, from[k].cap, from[k].position, from[k].accepted != 0};
        if (l.position < 0 || l.position >= POSITIONS || !isfinite(l.feature) || !(l.cap >= 0 && l.cap <= 1)) continue;
        m->label[m->next] = l; m->next = (m->next + 1) % LABELS; m->n += m->n < LABELS;
    }
    if (o[65] > 0 && o[64] >= 3) observe_lookup(m, o[64], o + 67, o[65], o[66]);
    if (++cycles % REFIT) return;
    for (int p = 0; p < 2; p++) if (policy[p].n) fit(&policy[p], terms[p]);
}
