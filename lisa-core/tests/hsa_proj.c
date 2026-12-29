// The quantized projections on the card against double sums on the host: every format of the models (the experts' alone, IQ1 to IQ3, on the column tile alone), 1 to 512 rows,
// random blocks. An error is counted in the roundings allowed: bf16's of the result, fp16's of the weights.
#include "../src/core/ops.h"
#include "../src/core/util.h"
#define QUANT_CONSTANT static constexpr
#include "../../lisa-text/src/kernels/amd/abi/QuantTables.h"
uint8_t *fmap[4]; size_t fsz[4], fdat[4];
static int bad;
static double f16(const uint8_t *p) { _Float16 h; memcpy(&h, p, 2); return h; }
static float bf(const uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + (u >> 16 & 1)) >> 16); }
static float rnd(void) { return (float)rand() / RAND_MAX * 2 - 1; }
static void scale(uint8_t *p, float most) { const _Float16 h = (_Float16)(most * (.5f + .5f * fabsf(rnd()))); memcpy(p, &h, 2); }
static int block_of(int ty) { return ty == 8 ? 34 : ty == 12 ? 144 : ty == 13 ? 176 : ty == 14 ? 210 : ty == 16 ? 66 : ty == 17 ? 74 : ty == 18 ? 98 : ty == 21 ? 110 : ty == 22 ? 82 : ty == 29 ? 56 : 136; }
static void make(uint8_t *w, int ty, size_t bytes, int block) {
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t)(rand() >> 7);
    if (ty == 29) for (size_t b = 0; b < bytes; b += (size_t)block) { // the scale's bits in the high nibbles of four halfwords
        uint8_t h[2]; scale(h, 5e-4f);
        for (int k = 0; k < 4; k++) w[b + 49 + 2 * k] = (w[b + 49 + 2 * k] & 15) | (uint8_t)((h[k / 2] >> (k % 2 * 4) & 15) << 4);
    }
    if (ty == 29) return;
    for (size_t b = 0; b < bytes; b += (size_t)block) {
        if (ty == 14) scale(w + b + 208, 1e-4f); else scale(w + b, ty == 8 ? 1e-3f : ty == 23 ? 1e-4f : 5e-4f);
        if (ty == 12 || ty == 13) scale(w + b + 2, 3e-3f);
    }
}
static int signs7(int s) { return s | (__builtin_popcount((unsigned)s) & 1) << 7; }
static double grid(const uint8_t *b, int ty, int v) { // element v of a block of 256 of llama.cpp's IQ1 to IQ3 formats
    const int j = v / 32, e = v % 32, l = e / 8, i = e % 8; const uint8_t *q = b + 2; const uint16_t *h = (const uint16_t *)b;
    uint32_t s; int at, sg, sc;
    switch (ty) {
        case 16: memcpy(&s, q + 8 * j + 4, 4); at = q[8 * j + l]; sg = signs7(s >> (7 * l) & 127); return f16(b) * (2 * (s >> 28) + 1) / 8 * (kIQ2XXSGrid[at] >> (8 * i) & 255) * (sg >> i & 1 ? -1 : 1);
        case 17: at = h[1 + 4 * j + l]; sg = signs7(at >> 9); sc = b[66 + j] >> (e / 16 * 4) & 15; return f16(b) * (2 * sc + 1) / 8 * (kIQ2XSGrid[at & 511] >> (8 * i) & 255) * (sg >> i & 1 ? -1 : 1);
        case 22: at = b[2 + 4 * j + l] | (b[66 + j] >> (2 * l) & 3) << 8; sg = b[34 + 4 * j + l]; sc = b[74 + j] >> (e / 16 * 4) & 15; return f16(b) * (2 * sc + 1) / 8 * (kIQ2SGrid[at] >> (8 * i) & 255) * (sg >> i & 1 ? -1 : 1);
        case 18: memcpy(&s, b + 66 + 4 * j, 4); at = q[8 * j + e / 4]; sg = signs7(s >> (7 * l) & 127); return f16(b) * (2 * (s >> 28) + 1) / 4 * (kIQ3XXSGrid[at] >> (8 * (e % 4)) & 255) * (sg >> i & 1 ? -1 : 1);
        case 21: at = q[8 * j + e / 4] | (b[66 + j] >> (e / 4) & 1) << 8; sg = b[74 + 4 * j + l]; sc = b[106 + j / 2] >> (j % 2 * 4) & 15; return f16(b) * (2 * sc + 1) * (kIQ3SGrid[at] >> (8 * (e % 4)) & 255) * (sg >> i & 1 ? -1 : 1);
    }
    uint8_t d[2] = {(uint8_t)(b[49] >> 4 | (b[51] & 0xF0)), (uint8_t)(b[53] >> 4 | (b[55] & 0xF0))}; // IQ1_M
    const int n = b[32 + 2 * j + l / 2] >> (l % 2 * 4) & 15, k = j / 2;
    at = b[4 * j + l] | (n & 7) << 8; sc = h[24 + k] >> (6 * (j % 2) + 3 * (e / 16)) & 7;
    return f16(d) * (2 * sc + 1) * ((double)(kIQ1SGrid[at] >> (i < 4 ? 8 * i : 8 * (i - 4) + 4) & 15) - 1 + (n & 8 ? -.125 : .125));
}
static void row(const uint8_t *w, int ty, int K, double *o) {
    if (block_of(ty) < 136 && ty != 8) { for (int i = 0; i < K; i++) o[i] = grid(w + i / 256 * block_of(ty), ty, i % 256); return; }
    static const double cb[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int i = 0; i < K; i++) {
        if (ty == 8) { const uint8_t *b = w + i / 32 * 34; o[i] = f16(b) * (int8_t)b[2 + i % 32]; continue; }
        const uint8_t *b = w + i / 256 * (ty == 12 ? 144 : ty == 13 ? 176 : ty == 14 ? 210 : 136); const int v = i % 256, j = v / 32, l = v % 32;
        if (ty == 14) {
            const int h = v / 128, t = v % 128 / 32, q = (b[64 * h + 32 * (t & 1) + l] >> (4 * (t >> 1)) & 15) | (b[128 + 32 * h + l] >> (2 * t) & 3) << 4;
            o[i] = f16(b + 208) * (int8_t)b[192 + v / 16] * (q - 32);
        } else if (ty == 23) {
            uint32_t sl; memcpy(&sl, b + 4, 4); const int ls = (sl >> (4 * j) & 15) | ((b[2] | b[3] << 8) >> (2 * j) & 3) << 4;
            o[i] = f16(b) * (ls - 32) * cb[b[8 + 16 * j + l % 16] >> (l / 16 * 4) & 15];
        } else {
            const uint8_t *s = b + 4; int sc, m, q = b[(ty == 12 ? 16 : 48) + j / 2 * 32 + l] >> (j % 2 * 4) & 15;
            if (j < 4) sc = s[j] & 63, m = s[4 + j] & 63; else sc = (s[4 + j] & 15) | s[j - 4] >> 6 << 4, m = s[4 + j] >> 4 | s[j] >> 6 << 4;
            if (ty == 13) q |= (b[16 + l] >> j & 1) << 4;
            o[i] = f16(b) * sc * q - f16(b + 2) * m;
        }
    }
}
static double silu(double x) { return x / (1 + exp(-x)); }
static double sigmoid(double x) { return 1 / (1 + exp(-x)); }

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0); srand(1);
    enum { ROWS = 512 };
    alloc_base(gpu_init(NULL, NULL, 0, 1200ull << 20)); ops_init(ROWS, 0);
    static const struct { int ty; const char *name; } fm[] = {{8, "Q8_0"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {23, "IQ4_XS"}, {16, "IQ2_XXS"}, {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {21, "IQ3_S"}, {22, "IQ2_S"}, {29, "IQ1_M"}};
    static const struct { int K, N; const char *kinds; } sh[] = {{2048, 512, "af"}, {512, 2048, "a"}, {8192, 256, "l"}, {256, 8192, "u"}};
    static const int Ts[] = {1, 2, 3, 8, 20, 64, 65, 130, 512};
    const uint64_t x = alloc(ROWS * 8192 * 2), y = alloc(ROWS * 8192 * 4), aux = alloc(ROWS * 8192 * 2), w = alloc(8192 * 2048 * 2), img = alloc(8192 * 2048 * 2);
    float *hx = malloc(ROWS * 8192 * 4), *ha = malloc(ROWS * 8192 * 4); double *d = malloc(8192ull * 256 * 8 > 2048ull * 512 * 8 ? 8192ull * 256 * 8 : 2048ull * 512 * 8);
    for (int i = 0; i < ROWS * 8192; i++) { const uint16_t b = tobf(rnd() * 3), c = tobf(rnd() * 3); hx[i] = bf(b); ha[i] = bf(c); ((uint16_t *)gpu_host(x))[i] = b; ((uint16_t *)gpu_host(aux))[i] = c; }
    for (int f = 0; f < 11; f++) for (int s = 0; s < 4; s++) {
        const int K = sh[s].K, N = sh[s].N;
        if ((argc > 1 && strcmp(argv[1], fm[f].name)) || (argc > 2 && atoi(argv[2]) != K)) continue; // [format [inputs]]
        Ten t = {0}; t.ty = fm[f].ty; t.ne[0] = K; t.ne[1] = N; t.ne[2] = 1; t.f = -1; t.off = w; t.img = img;
        const size_t rb = (size_t)rowb(&t); uint8_t *hw = malloc(rb * N); make(hw, t.ty, rb * N, block_of(t.ty));
        memcpy(gpu_host(w), hw, rb * N); for (int n = 0; n < N; n++) row(hw + rb * n, t.ty, K, d + (size_t)n * K);
        gpu_begin(); img_make(&t); gpu_wait(gpu_submit());
        for (const char *kind = f < 5 ? sh[s].kinds : s == 0 ? "f" : s == 2 ? "l" : ""; *kind; kind++) {
            printf("%-7s %4d x %4d %c ", fm[f].name, K, N, *kind);
            for (size_t c = 0; c < sizeof Ts / sizeof *Ts; c++) {
                const int T = Ts[c], out = *kind == 'u' ? 2048 : N;
                if ((*kind == 'l' || *kind == 'f') && T > 64) continue; // the prefill tile has neither
                memset(gpu_host(y), 0xFF, (size_t)ROWS * out * 4);
                double best = 1e9;
                for (int r = 0; r < 4; r++) { gpu_begin(); proj(*kind, &t, T, x, y, *kind == 'a' || *kind == 'f' || *kind == 'l' ? 0 : aux, N, 0); const int k = gpu_submit(); gpu_wait(k); best = fmin(best, gpu_time(k)); }
                double worst = 0; const void *o = gpu_host(y); const int step = T > 20 ? T / 7 : 1;
                for (int r = 0; r < T; r += r + step < T || r == T - 1 ? step : T - 1 - r) for (int n = 0; n < out; n += 1 + (T > 8) * 6) {
                    double v[4], a[4];
                    for (int m = 0; m < (*kind == 'u' ? 4 : 1); m++) { v[m] = a[m] = 0; const double *dw = d + (size_t)(n + m * 2048) * K; const float *xr = hx + (size_t)r * K; for (int i = 0; i < K; i++) v[m] += dw[i] * xr[i], a[m] += fabs(dw[i] * xr[i]); }
                    double want = v[0], room = a[0] / 2048;
                    if (*kind == 'l') want = silu(v[0] / 4), room = (room + fabs(v[0]) / 256) * .3;
                    if (*kind == 'u') { want = 0; room = 0; for (int m = 0; m < 4; m++) { const double z = ha[(size_t)r * N + n + m * 2048]; want += z * sigmoid(v[m]) / 4; room += fabs(z) * (a[m] / 2048 + fabs(v[m]) / 256) / 16; } }
                    const double got = *kind == 'f' ? ((const float *)o)[(size_t)r * out + n] : bf(((const uint16_t *)o)[(size_t)r * out + n]);
                    const double e = fabs(got - want) / (room + fabs(want) / 256 * (*kind != 'f') + 1e-7);
                    if (!(e <= worst)) worst = e == e ? e : 1e9;
                }
                bad += worst > 1; printf(" %d:%s%.2f/%.0fus", T, worst > 1 ? "WRONG " : "", worst, best * 1e6);
            }
            printf("\n");
        }
        free(hw);
    }
    gpu_reset(); printf(bad ? "%d WRONG\n" : "all right\n", bad);
    return bad != 0;
}
