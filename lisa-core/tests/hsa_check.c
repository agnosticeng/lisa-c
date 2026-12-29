// The AMD backend on the card, through gpu.h: lisa's own kernels against the same sums on the host.
#include "../src/core/ops.h"
#include "../src/core/util.h"
uint8_t *fmap[4]; size_t fsz[4], fdat[4]; // what the engine's loader defines
static int bad;
static void check(const char *what, double err, double most) { const int ok = err <= most; bad += !ok; printf("%-34s %s (error %.2g)\n", what, ok ? "ok" : "WRONG", err); }
int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    enum { T = 8, D = 2048 };
    alloc_base(gpu_init(NULL, NULL, 0, 64 << 20));
    const uint64_t x = alloc(T * D * 4), y = alloc(T * D * 4), w = alloc(D * 4), ids = alloc(T * 4), z = alloc(T * D * 4), bf = alloc(T * D * 2), q = alloc(T * 1152), e = alloc(T * 8192 * 4), tk = alloc(4096);
    sess_stride = 0; uint64_t tab = alloc(8192) + 4096; row_table = tab;
    float *hx = malloc(T * D * 4), *hw = malloc(D * 4); srand(1);
    for (int i = 0; i < T * D; i++) hx[i] = (float)rand() / RAND_MAX * 4 - 2;
    for (int i = 0; i < D; i++) hw[i] = (float)rand() / RAND_MAX + .5f;
    memcpy(gpu_host(x), hx, T * D * 4); memcpy(gpu_host(w), hw, D * 4);
    int hid[T]; for (int i = 0; i < T; i++) hid[i] = (i * 3 + 1) % T;
    memcpy(gpu_host(ids), hid, sizeof hid);
    uint8_t *hq = malloc(T * 1152); static const float kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int i = 0; i < T * 1152; i++) hq[i] = (uint8_t)rand();
    for (int i = 0; i < T * 64; i++) { hq[i * 18] = 0; hq[i * 18 + 1] = 0x20 + i % 8; }
    memcpy(gpu_host(q), hq, T * 1152);
    int *r = gpu_host(tab); for (int t = 0; t < T; t++) r[2 * t] = 0, r[2 * t + 1] = t;
    int htok[T]; for (int t = 0; t < T; t++) htok[t] = (t * 5 + 2) % T;
    memcpy(gpu_host(tk), htok, sizeof htok);
    gpu_begin();
    RUN("rms", T, 1, 128, .p = {(uint64_t)x, y, w}, .i = {D, 1, D}, .f = {1e-6f});
    RUN("rowcopy", T, 1, 256, .p = {y, z, ids}, .i = {D});            // reads what rms wrote
    RUN("tobf", T, 1, 256, .p = {x, bf}, .i = {D, D, T});
    RUN("embed 20", T, 1, 64, .p = {q, tk, e}, .i = {0, 1152});
    const int t = gpu_submit(); gpu_wait(t);
    float *gy = malloc(T * D * 4), *gz = malloc(T * D * 4), *ge = malloc(T * 8192 * 4); uint16_t *gb = malloc(T * D * 2);
    memcpy(gy, gpu_host(y), T * D * 4); memcpy(gz, gpu_host(z), T * D * 4); memcpy(gb, gpu_host(bf), T * D * 2); memcpy(ge, gpu_host(e), T * 8192 * 4);
    double er = 0, ec = 0, eb = 0, ee = 0;
    for (int n = 0; n < T; n++) {
        double s = 0; for (int i = 0; i < D; i++) s += (double)hx[n * D + i] * hx[n * D + i];
        const double k = 1 / sqrt(s / D + 1e-6);
        for (int i = 0; i < D; i++) {
            er = fmax(er, fabs(gy[n * D + i] - hx[n * D + i] * k * hw[i])); ec = fmax(ec, fabs(gz[n * D + i] - gy[hid[n] * D + i]));
            uint32_t u = (uint32_t)gb[n * D + i] << 16; float f; memcpy(&f, &u, 4); eb = fmax(eb, fabs(f - hx[n * D + i]) / fmax(fabs(hx[n * D + i]), 1e-3));
        }
        for (int i = 0; i < 8192; i++) { // IQ4_NL
            const int v = i % 2048, c = v / 32, j = v % 32; const uint8_t *b = hq + htok[n] * 1152 + c * 18; const int code = j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4;
            const double d = ldexp(1 + 0 / 1024.0, (((b[1] << 8 | b[0]) >> 10) & 31) - 15) * (1 + ((b[1] << 8 | b[0]) & 1023) / 1024.0);
            ee = fmax(ee, fabs(ge[n * 8192 + i] - d * kv[code]));
        }
    }
    check("rms norm", er, 2e-5); check("row gather after it", ec, 0); check("bf16 rounding", eb, 1.0 / 256); check("IQ4_NL embedding", ee, 1e-6);
    gpu_begin(); gpu_hold(); check("a dropped submission", gpu_release(0) == -1 ? 0 : 1, 0);
    for (int i = 0; i < 40; i++) { gpu_begin(); RUN("rowcopy", T, 1, 256, .p = {i % 2 ? z : y, i % 2 ? y : z, ids}, .i = {D}); gpu_submit(); }
    gpu_idle(); printf("40 submissions in a row              ok\nGPU time of the last: %.1f us; compiling: %.2f s\n", 0.0 + gpu_time(gpu_last()) * 1e6, gpu_compile_s);
    gpu_reset(); printf(bad ? "%d WRONG\n" : "all right\n", bad);
    return bad != 0;
}
