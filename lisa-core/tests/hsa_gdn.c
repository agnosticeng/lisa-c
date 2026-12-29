// The recurrent layers' prompt kernels (prefill_gdn_prepare, _scan) on the AMD card against the same steps in fp64.
#include "../src/core/ops.h"
#include "../src/core/util.h"
uint8_t *fmap[4]; size_t fsz[4], fdat[4]; // what the engine's loader defines
enum { KH = 16, VH = 32, HD = 128, W = 12544, C = 8192 };
static float un(uint16_t b) { const uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t bf(double v) { float f = (float)v; uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + (u >> 16 & 1); return (uint16_t)(u >> 16); }
static double rnd(double a) { return a * (2.0 * rand() / RAND_MAX - 1); }
static double silu(double x) { return x / (1 + exp(-x)); }
static int bad;
static void bfs(const char *what, uint64_t got, const double *want, size_t n, double most) {
    const uint16_t *g = gpu_host(got); double e = 0, big = 0; size_t at = 0;
    for (size_t i = 0; i < n; i++) { const double d = fabs(un(g[i]) - want[i]); big = fmax(big, fabs(want[i])); if (!(d <= e)) e = d, at = i; }
    const int ok = e <= most * big; bad += !ok; printf("  %-8s %s  error %.3g of %.3g at %zu\n", what, ok ? "ok" : "WRONG", e, big, at);
}
static void fps(const char *what, uint64_t got, const double *want, size_t n, double most) {
    const float *g = gpu_host(got); double e = 0, big = 0; size_t at = 0;
    for (size_t i = 0; i < n; i++) { const double d = fabs(g[i] - want[i]); big = fmax(big, fabs(want[i])); if (!(d <= e)) e = d, at = i; }
    const int ok = e <= most * big; bad += !ok; printf("  %-8s %s  error %.3g of %.3g at %zu\n", what, ok ? "ok" : "WRONG", e, big, at);
}
int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0); srand(3);
    enum { M = 40 };
    alloc_base(gpu_init(NULL, NULL, 0, 64 << 20));
    const uint64_t pk = alloc(M * W * 2), cw = alloc(C * 8), si = alloc(3 * C * 2), so = alloc(3 * C * 2), q = alloc(M * 4096), k = alloc(M * 4096), v = alloc(M * 8192),
                   as = alloc(128), dt = alloc(64), dc = alloc(M * 128), be = alloc(M * 64), ri = alloc(VH * HD * HD * 4), ro = alloc(VH * HD * HD * 4), o = alloc(M * 8192);
    uint16_t *hp = malloc(M * W * 2), *hc = malloc(C * 8), *hs = malloc(3 * C * 2), hd[VH]; float ha[VH], *hr = malloc(VH * HD * HD * 4);
    for (int i = 0; i < M * W; i++) hp[i] = bf(rnd(2));
    for (int i = 0; i < C * 4; i++) hc[i] = bf(rnd(1));
    for (int i = 0; i < 3 * C; i++) hs[i] = bf(rnd(2));
    for (int i = 0; i < VH; i++) hd[i] = bf(rnd(1)), ha[i] = (float)-(.1 + fabs(rnd(1)));
    for (int i = 0; i < VH * HD * HD; i++) hr[i] = (float)rnd(.05);
    memcpy(gpu_host(pk), hp, M * W * 2); memcpy(gpu_host(cw), hc, C * 8); memcpy(gpu_host(si), hs, 3 * C * 2); memcpy(gpu_host(as), ha, sizeof ha); memcpy(gpu_host(dt), hd, sizeof hd);
    memcpy(gpu_host(ri), hr, VH * HD * HD * 4);
    static const int sizes[] = {1, 5, 16, 19, 40};
    double *wq = malloc(M * 2048 * 8), *wk = malloc(M * 2048 * 8), *wv = malloc(M * 4096 * 8), *wd = malloc(M * 32 * 8), *wb = malloc(M * 32 * 8), *wo = malloc(M * 4096 * 8), *S = malloc(VH * HD * HD * 8), *wc = malloc(3 * C * 8);
    for (int z = 0; z < 5; z++) {
        const uint32_t T = (uint32_t)sizes[z]; printf("%u rows\n", T);
        for (int t = 0; t < (int)T; t++) {
            static double x[C];
            for (int c = 0; c < C; c++) { double s = 0; for (int i = 0; i < 4; i++) { const int r = t + i - 3; s += (double)un(r < 0 ? hs[(r + 3) * C + c] : hp[r * W + c]) * un(hc[c * 4 + i]); } x[c] = silu(s); }
            for (int h = 0; h < KH; h++) for (int p = 0; p < 2; p++) {
                double s = 0; const double *y = x + p * 2048 + h * HD; for (int i = 0; i < HD; i++) s += y[i] * y[i];
                for (int i = 0; i < HD; i++) (p ? wk : wq)[t * 2048 + h * HD + i] = y[i] / sqrt(s / HD + 1e-6) * (p ? .08838834765 : .0078125);
            }
            for (int i = 0; i < 4096; i++) wv[t * 4096 + i] = x[4096 + i];
            for (int h = 0; h < VH; h++) wb[t * VH + h] = 1 / (1 + exp(-un(hp[t * W + 12288 + h]))), wd[t * VH + h] = exp(ha[h] * log1p(exp(un(hp[t * W + 12320 + h]) + un(hd[h]))));
        }
        for (int r = 0; r < 3; r++) for (int c = 0; c < C; c++) { const int t = (int)T + r - 3; wc[r * C + c] = un(t < 0 ? hs[(t + 3) * C + c] : hp[t * W + c]); }
        gpu_begin(); SP("prefill_gdn_prepare_vh32", GRID((int)T * 16, 1, 1, 128), T, pk, cw, si, so, q, k, v, as, dt, dc, be); gpu_wait(gpu_submit());
        bfs("q", q, wq, T * 2048, .02); bfs("k", k, wk, T * 2048, .02); bfs("v", v, wv, T * 4096, .02); bfs("beta", be, wb, T * 32, .01); fps("decay", dc, wd, T * 32, .02); bfs("carry", so, wc, 3 * C, 0);
        // the scan, from the reference's rows rounded to the kernel's types
        for (int i = 0; i < (int)T * 2048; i++) wq[i] = un(((uint16_t *)gpu_host(q))[i] = bf(wq[i])), wk[i] = un(((uint16_t *)gpu_host(k))[i] = bf(wk[i]));
        for (int i = 0; i < (int)T * 4096; i++) wv[i] = un(((uint16_t *)gpu_host(v))[i] = bf(wv[i]));
        for (int i = 0; i < (int)T * 32; i++) wb[i] = un(((uint16_t *)gpu_host(be))[i] = bf(wb[i])), wd[i] = ((float *)gpu_host(dc))[i] = (float)wd[i];
        for (int i = 0; i < VH * HD * HD; i++) S[i] = hr[i];
        for (int t = 0; t < (int)T; t++) for (int h = 0; h < VH; h++) for (int r = 0; r < HD; r++) {
            double *s = S + (h * HD + r) * HD, m = 0, y = 0; const double *kk = wk + t * 2048 + h / 2 * HD, *qq = wq + t * 2048 + h / 2 * HD;
            for (int c = 0; c < HD; c++) s[c] *= wd[t * VH + h], m += s[c] * kk[c];
            m = (wv[t * 4096 + h * HD + r] - m) * wb[t * VH + h];
            for (int c = 0; c < HD; c++) s[c] += kk[c] * m, y += s[c] * qq[c];
            wo[t * 4096 + h * HD + r] = y;
        }
        gpu_begin(); SP("prefill_gdn_scan_vh32", GRID(32 * 128 / 16, 1, 1, 128), T, q, k, v, dc, be, ri, ro, o); gpu_wait(gpu_submit());
        bfs("output", o, wo, T * 4096, .01); fps("state", ro, S, VH * HD * HD, 1e-3);
    }
    gpu_reset(); printf(bad ? "%d WRONG\n" : "all right\n", bad);
    return bad != 0;
}
