// lisa-image: dispatches both models' transformers share, and the checks of their stages.
#include "image.h"

Gpu zeros;
// Splash's dense projection, by the tile its thresholds pick (lisa-text's vision.c)
void affine(Gpu w, Gpu bias, int out, int in, Gpu x, Gpu y, int rows, const char *then) {
    const int halves = 2 * ((rows + 63) / 64) * (out / 64), wide = in >= 4096 && out % 128 == 0 && halves >= 12 * gpu_cores(), eight = rows <= 64 || halves < 8 * gpu_cores();
    const uint32_t p[4] = {(uint32_t)rows, (uint32_t)out, (uint32_t)in, 0};
    SP(key("dense_linear_%s%s", wide ? "m64n128s4" : eight ? "m64n64s8" : "m64n64s4", then), GRID((rows + 63) / 64, out / (wide ? 128 : 64), 1, !wide && eight ? 256 : 128), p, x, w, bias, y);
}
void dense(Gpu w, int out, int in, Gpu x, Gpu y, int rows, const char *then) { affine(w, zeros, out, in, x, y, rows, then); }
void norm(int kind, Gpu w, Gpu x, Gpu y, int rows, int width) {
    const struct { uint32_t width; float epsilon; } p = {(uint32_t)width, 1e-6f};
    SP(key("im_norm %d", kind), GRID(rows, 1, 1, 256), p, x, w, y);
}
void heads(int kind, Gpu x, Gpu w, Gpu turn, Gpu y, int rows, int n, int first, int stride, int row) {
    const struct { uint32_t heads, first, stride, row; float epsilon; } p = {(uint32_t)n, (uint32_t)first, (uint32_t)stride * IM_HD, (uint32_t)row, 1e-6f};
    SP(key("im_heads %d", kind), GRID(rows, n, 1, 32), p, x, w ? w : zeros, turn ? turn : zeros, y);
}
// The keys go in blocks that stay in the GPU's cache, where every group of rows reads them all: 16,384 rows took 1.7 times
// as long in one pass on an M5 Max.
void attend(const Attention *a) {
    enum { BLOCK = 4096 };
    const uint32_t n = (uint32_t)a->heads, out = a->out_row ? (uint32_t)a->out_row : n * IM_HD;
    for (int from = 0; from < a->keys; from += BLOCK) {
        const int once = a->causal || !a->state, to = once || a->keys - from <= BLOCK ? a->keys : from + BLOCK;
        const struct { uint32_t rows, keys, key_size, causal, share; float scale; uint32_t head[4], row[4], from, to, state_head, heads; } p = {
            (uint32_t)a->rows, (uint32_t)a->keys, IM_HD, (uint32_t)a->causal, (uint32_t)a->share, 1 / sqrtf(IM_HD),
            {(uint32_t)a->q_stride * IM_HD, (uint32_t)a->k_stride * IM_HD, (uint32_t)a->k_stride * IM_HD, IM_HD}, {IM_HD, IM_HD, IM_HD, out},
            (uint32_t)from, (uint32_t)to, (uint32_t)a->q_stride, n};
        SP("im_attention", GRID((a->rows + 31) / 32, n, 1, 128), p, a->q, a->k, a->v, a->out, a->state ? a->state : zeros);
        if (to == a->keys) break;
    }
}
void swiglu(Gpu gate, Gpu up, int rows, int width) { // rows: in whole tiles of 64, so that they hold whole groups of 1024 values
    const uint32_t none = 0;
    SP("im_swiglu", GRID((int)((size_t)rows * width / 1024), 1, 1, 256), none, gate, up);
}
void clear_rows(Gpu at, int n, int stride, int from, int to) {
    for (int h = 0; h < n; h++) memset((char *)host(at) + ((size_t)h * stride + from) * IM_HD * 2, 0, (size_t)(to - from) * IM_HD * 2);
}
void to_f32(int add, Gpu x, Gpu y, int rows, int width) { // rows * width: in whole 1024s
    const uint32_t none = 0;
    SP(key("im_to_f32 %d", add), GRID((int)((size_t)rows * width / 1024), 1, 1, 256), none, x, y);
}
void dump_host(const char *name, const void *v, size_t bytes) {
#ifdef LISA_CHECKS
    const char *dir = getenv("LISA_IMAGE_DUMP"); char path[1100];
    if (!dir) return;
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(v, 1, bytes, f) != bytes) fatal("cannot write %s", path);
    fclose(f);
#else
    (void)name; (void)v; (void)bytes;
#endif
}
void dump(const char *name, Gpu at, size_t bytes) { dump_host(name, host(at), bytes); }
int feed(const char *name, void *v, size_t bytes) {
#ifdef LISA_CHECKS
    const char *dir = getenv("LISA_IMAGE_FEED"); char path[1100]; FILE *f;
    if (!dir) return 0;
    snprintf(path, sizeof path, "%s/%s", dir, name);
    if (!(f = fopen(path, "rb"))) return 0;
    if (fread(v, 1, bytes, f) != bytes) fatal("%s is too short", path);
    fclose(f);
    return 1;
#else
    (void)name; (void)v; (void)bytes;
    return 0;
#endif
}
void poison(Gpu from, Gpu to) {
#ifdef LISA_CHECKS
    if (getenv("LISA_IMAGE_POISON")) memset(host(from), 0xff, to - from);
#else
    (void)from; (void)to;
#endif
}
uint16_t bf16(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)((u + 0x7fffu + (u >> 16 & 1u)) >> 16); }
float f32(uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
