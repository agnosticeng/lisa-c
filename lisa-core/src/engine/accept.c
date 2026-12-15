// lisa-core: how likely the target keeps a draft's token: a model fitted as cycles go, and lookup rates.
#include "engine.h"
#include <math.h>

// Splash's acceptance model (VerifyBudget) and lookup rates (LookupAcceptance), greedy sessions' and sampled ones' apart,
// which dtree's estimates read (q4_dverify's cal). The model: a draft step of probability q at proposal position p is
// accepted with probability sigmoid(slope logit(q) + intercept[p]), from a prior refitted every 64 cycles to the last
// 4096 labels (a maximum a posteriori fit by damped Newton steps); a label whose cap bounds its chance is the cap's.
// The rates: a lookup token's chance by the match's length, its depth and its agreement with the draft, a fitted table
// that counts of the cycles' own outcomes, decayed by half every 4096 labels, move.
enum { VB_POS = 7, VB_PAR = 1 + VB_POS, VB_LABELS = 4096, VB_REFIT = 64 };
typedef struct { float feature, cap; int position, accepted; } vb_label;
static const double vb_prior[VB_PAR] = {0.7, 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45};
static float vb_acc[2][VB_PAR] = {{0.7f, 0.0f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f},
                                  {0.7f, 0.0f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f}};
static vb_label vb_lab[2][VB_LABELS];
static int vb_n[2], vb_next[2];
static long vb_cycles;
static double vb_logit(double p) { p = p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p; return log(p / (1 - p)); }
static double vb_prec(int i) { return i ? 4.0 : 50.0; }
static int vb_capped(const vb_label *l, double z) { return l->cap < 1 && z > vb_logit(l->cap); }
static double vb_objective(const vb_label *L, int n, const double *th) {
    double v = 0;
    for (int k = 0; k < n; k++) {
        const vb_label *l = &L[k];
        const double z = th[0] * l->feature + th[1 + l->position];
        if (vb_capped(l, z)) {
            const double c = l->cap < 1e-6 ? 1e-6 : l->cap > 1 - 1e-6 ? 1 - 1e-6 : l->cap;
            v -= l->accepted ? log(c) : log1p(-c);
            continue;
        }
        const double m = l->accepted ? z : -z;
        v += m > 0 ? log1p(exp(-m)) : -m + log1p(exp(m));
    }
    for (int i = 0; i < VB_PAR; i++) v += 0.5 * vb_prec(i) * (th[i] - vb_prior[i]) * (th[i] - vb_prior[i]);
    return v;
}
// x with h x = g, by Gaussian elimination with partial pivoting
static void vb_solve(double h[VB_PAR][VB_PAR], double *g, double *x) {
    for (int c = 0; c < VB_PAR; c++) {
        int p = c;
        for (int r = c + 1; r < VB_PAR; r++) if (fabs(h[r][c]) > fabs(h[p][c])) p = r;
        for (int k = 0; k < VB_PAR; k++) { const double t = h[c][k]; h[c][k] = h[p][k]; h[p][k] = t; }
        { const double t = g[c]; g[c] = g[p]; g[p] = t; }
        for (int r = c + 1; r < VB_PAR; r++) {
            const double f = h[r][c] / h[c][c];
            for (int k = c; k < VB_PAR; k++) h[r][k] -= f * h[c][k];
            g[r] -= f * g[c];
        }
    }
    for (int r = VB_PAR - 1; r >= 0; r--) {
        double s = g[r];
        for (int k = r + 1; k < VB_PAR; k++) s -= h[r][k] * x[k];
        x[r] = s / h[r][r];
    }
}
static void vb_fit(int smp) {
    const vb_label *L = vb_lab[smp];
    const int n = vb_n[smp];
    double th[VB_PAR];
    for (int i = 0; i < VB_PAR; i++) th[i] = vb_acc[smp][i];
    double cur = vb_objective(L, n, th);
    for (int it = 0; it < 16; it++) {
        double g[VB_PAR] = {0}, h[VB_PAR][VB_PAR] = {{0}}, step[VB_PAR], nx[VB_PAR], val = cur, sc = 1;
        for (int k = 0; k < n; k++) {
            const vb_label *l = &L[k];
            const int b = 1 + l->position;
            const double z = th[0] * l->feature + th[b];
            if (vb_capped(l, z)) continue;
            const double p = 1 / (1 + exp(-z)), res = p - (l->accepted ? 1 : 0), w = p * (1 - p);
            g[0] += res * l->feature; g[b] += res;
            h[0][0] += w * l->feature * l->feature; h[0][b] += w * l->feature; h[b][0] += w * l->feature; h[b][b] += w;
        }
        for (int i = 0; i < VB_PAR; i++) g[i] += vb_prec(i) * (th[i] - vb_prior[i]), h[i][i] += vb_prec(i);
        vb_solve(h, g, step);
        int moved = 0;
        for (int hv = 0; hv < 30 && !moved; hv++, sc *= 0.5) {
            for (int i = 0; i < VB_PAR; i++) nx[i] = th[i] - sc * step[i];
            val = vb_objective(L, n, nx);
            moved = val <= cur;
        }
        if (!moved) break;
        double big = 0;
        for (int i = 0; i < VB_PAR; i++) big = fmax(big, fabs(nx[i] - th[i])), th[i] = nx[i];
        cur = val;
        if (big < 1e-9) break;
    }
    for (int i = 0; i < VB_PAR; i++) vb_acc[smp][i] = (float)th[i];
}
// [match length 3, 4-7, 8-15, 16-31, 32-63, 64][depth 0, 1, 2-3, 4-7, 8-15, 16+][agreement: the draft's top candidate,
// another candidate, none, unknown], Splash's fitted table
static const float lk_prior[6][6][4] = {
    {{0.966f, 0.214f, 0.125f, 0.648f}, {0.973f, 0.307f, 0.232f, 0.709f}, {0.980f, 0.516f, 0.559f, 0.787f},
     {0.979f, 0.652f, 0.732f, 0.830f}, {0.973f, 0.569f, 0.551f, 0.856f}, {0.979f, 0.634f, 0.617f, 0.911f}},
    {{0.975f, 0.249f, 0.153f, 0.749f}, {0.980f, 0.349f, 0.276f, 0.798f}, {0.985f, 0.564f, 0.614f, 0.857f},
     {0.984f, 0.694f, 0.775f, 0.888f}, {0.980f, 0.616f, 0.607f, 0.906f}, {0.984f, 0.678f, 0.670f, 0.943f}},
    {{0.981f, 0.307f, 0.163f, 0.812f}, {0.985f, 0.419f, 0.292f, 0.851f}, {0.989f, 0.634f, 0.633f, 0.897f},
     {0.988f, 0.753f, 0.789f, 0.920f}, {0.985f, 0.682f, 0.626f, 0.933f}, {0.989f, 0.738f, 0.688f, 0.960f}},
    {{0.987f, 0.327f, 0.220f, 0.867f}, {0.990f, 0.441f, 0.374f, 0.896f}, {0.992f, 0.655f, 0.714f, 0.929f},
     {0.992f, 0.770f, 0.844f, 0.946f}, {0.990f, 0.702f, 0.708f, 0.955f}, {0.992f, 0.756f, 0.761f, 0.973f}},
    {{0.995f, 0.648f, 0.439f, 0.935f}, {0.996f, 0.750f, 0.624f, 0.950f}, {0.997f, 0.878f, 0.874f, 0.967f},
     {0.997f, 0.927f, 0.937f, 0.975f}, {0.996f, 0.899f, 0.871f, 0.979f}, {0.997f, 0.921f, 0.898f, 0.988f}},
    {{0.999f, 0.955f, 0.859f, 0.993f}, {1.000f, 0.972f, 0.928f, 0.995f}, {1.000f, 0.988f, 0.982f, 0.997f},
     {1.000f, 0.993f, 0.992f, 0.997f}, {1.000f, 0.990f, 0.981f, 0.998f}, {1.000f, 0.993f, 0.986f, 0.999f}},
};
static double lk_cnt[2][6][6][4][2]; // accepted, labels
int lk_dbucket(int d) { const int b = d ? 32 - __builtin_clz((unsigned)d) : 0; return b < 5 ? b : 5; }
int lk_lbucket(int m) { const int b = 32 - __builtin_clz((unsigned)m) - 2; return b < 5 ? b : 5; }
static void lk_observe(int smp, int len, const int *agr, int ver, int took) {
    const int l = lk_lbucket(len), nl = took + 1 < ver ? took + 1 : ver;
    const double decay = exp2(-(double)nl / 4096);
    for (int i = 0; i < 6 * 6 * 4 * 2; i++) (&lk_cnt[smp][0][0][0][0])[i] *= decay;
    for (int d = 0; d < nl; d++) {
        double *c = lk_cnt[smp][l][lk_dbucket(d)][agr[d]], *u = lk_cnt[smp][l][lk_dbucket(d)][3];
        const double y = d < took;
        c[0] += y; c[1] += 1;
        if (agr[d] != 3) u[0] += y, u[1] += 1;
    }
}
// The lookup rates of a session's policy: [length][depth][agreement], as dcal passes them
const float *dcal_rates(int s) {
    static float r[6 * 6 * 4];
    const int smp = sampled(s);
    for (int l = 0; l < 6; l++) for (int d = 0; d < 6; d++) for (int a = 0; a < 4; a++) {
        const double *c = lk_cnt[smp][l][d][a];
        r[(l * 6 + d) * 4 + a] = (float)((c[0] + 4 * lk_prior[l][d][a]) / (c[1] + 4));
    }
    return r;
}
// dtree's estimates for a session (q4_dverify's cal)
const float *dcal(int s) {
    static float cal[Q4_DCAL];
    const int smp = sampled(s);
    for (int i = 0; i < VB_PAR; i++) cal[i] = vb_acc[smp][i];
    for (int l = 0; l < 6; l++) for (int d = 0; d < 6; d++) for (int a = 0; a < 4; a++) {
        const double *c = lk_cnt[smp][l][d][a];
        cal[8 + (l * 6 + d) * 4 + a] = (float)((c[0] + 4 * lk_prior[l][d][a]) / (c[1] + 4));
    }
    // a sampled session's temperature and its cycle's noise, which draws its tree's children (Splash's cycleNoise)
    static uint64_t cycle;
    const uint64_t noise = smp ? mix64(S[s].smp.seed ^ mix64(++cycle)) : 0;
    const uint32_t lo = (uint32_t)noise, hi = (uint32_t)(noise >> 32);
    cal[152] = smp ? S[s].smp.temperature : 0;
    memcpy(&cal[153], &lo, 4); memcpy(&cal[154], &hi, 4);
    return cal;
}
// A finished cycle's labels (q4_dcycle_labels) into the model and the rates
void dobserve(int s, int lane) {
    const int *o = q4_dcycle_labels(lane), smp = sampled(s);
    const float *of = (const float *)o;
    for (int k = 0; k < o[0]; k++) {
        const vb_label l = {of[1 + 4 * k + 1], of[1 + 4 * k + 3], o[1 + 4 * k], o[1 + 4 * k + 2]};
        if (l.position < 0 || l.position >= VB_POS || !isfinite(l.feature) || !(l.cap >= 0 && l.cap <= 1)) continue;
        if (vb_n[smp] < VB_LABELS) vb_lab[smp][vb_n[smp]++] = l;
        else vb_lab[smp][vb_next[smp]] = l, vb_next[smp] = (vb_next[smp] + 1) % VB_LABELS;
    }
    if (o[65] > 0 && o[64] >= 3) lk_observe(smp, o[64], o + 67, o[65], o[66]);
    if (++vb_cycles % VB_REFIT == 0) for (int m = 0; m < 2; m++) if (vb_n[m]) {
        vb_fit(m);
        if (checks.stat) {
            fprintf(stderr, "acceptance (%s, %d labels): slope %.3f, intercepts", m ? "sampled" : "greedy", vb_n[m], vb_acc[m][0]);
            for (int i = 1; i < VB_PAR; i++) fprintf(stderr, " %.3f", vb_acc[m][i]);
            fprintf(stderr, "\n");
        }
    }
}
