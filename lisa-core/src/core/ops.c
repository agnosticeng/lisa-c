// lisa-core: dispatch helpers.
#include "ops.h"

jmp_buf *fatal_jmp;
char fatal_msg[256];
_Noreturn void fatal(const char *f, ...) {
    va_list v; va_start(v, f); vsnprintf(fatal_msg, sizeof fatal_msg, f, v); va_end(v);
    if (fatal_jmp) longjmp(*fatal_jmp, 1);
    fprintf(stderr, "%s\n", fatal_msg); exit(1);
}

static uint64_t base, top;
void alloc_base(uint64_t b) { base = b; top = 0; }
uint64_t alloc(size_t n) { const uint64_t a = base + top; top += (n + 255) & ~255ull; return a; }
size_t alloc_used(void) { return top; }

// The tensor types lisa runs: a block's values and bytes, then the planes of its image: bytes a group of 32 values in
// planes 0 and 1, a meta unit's bytes and its groups (no plane 0: no image); its id and name in Splash's kernels
// (GGUF_FMT_*, quant_formats.h). Type 40 is af4g64 (not a GGUF type: Splash's 4-bit draft, load.c af4): per 64 values a
// half scale, a half bias and 32 code bytes (byte l: value l in the low nibble, value 32 + l in the high one).
typedef struct { uint8_t ty, id, p0, p1, mb, mg; uint16_t vals, bytes; char name[8]; } Fmt;
static const Fmt fmts[] = {
    {0, 0, 0, 0, 0, 1, 1, 4, "f32"},           {1, 42, 0, 0, 0, 1, 1, 2, "f16"},           {8, 6, 32, 0, 2, 1, 32, 34, "q80"},
    {12, 0, 16, 0, 16, 8, 256, 144, "q4k"},    {13, 3, 16, 4, 16, 8, 256, 176, "q5k"},     {14, 4, 16, 8, 20, 8, 256, 210, "q6k"},
    {20, 2, 0, 0, 0, 1, 32, 18, "iq4nl"},      {23, 1, 16, 0, 8, 8, 256, 136, "iq4xs"},    {30, 41, 64, 0, 4, 8, 1, 2, "bf16"},
    {40, 26, 16, 0, 4, 2, 64, 36, "af4g64"},
    {16, 10, 8, 0, 2, 8, 256, 66, "iq2xxs"},   {17, 11, 8, 1, 2, 8, 256, 74, "iq2xs"},     {18, 9, 12, 0, 2, 8, 256, 98, "iq3xxs"}, // the routed experts' alone
    {21, 7, 12, 2, 2, 8, 256, 110, "iq3s"},    {22, 12, 8, 2, 2, 8, 256, 82, "iq2s"},      {29, 14, 4, 2, 8, 8, 256, 56, "iq1m"},
};
static const Fmt *fmt(const Ten *t) {
    for (size_t i = 0; i < sizeof fmts / sizeof *fmts; i++) if (fmts[i].ty == t->ty) return &fmts[i];
    fatal("%s: unsupported tensor type %d", t->name, t->ty);
}
unsigned fmt_id(const Ten *w) { return fmt(w)->id; }
int fmt_set(unsigned *f, int n) {
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && f[j] < f[j - 1]; j--) { const unsigned t = f[j]; f[j] = f[j - 1]; f[j - 1] = t; }
    int d = 1;
    for (int i = 1; i < n; i++) if (f[i] != f[d - 1]) f[d++] = f[i];
    for (int i = d; i < n; i++) f[i] = f[d - 1];
    return d;
}
int rowb(const Ten *t) { const Fmt *f = fmt(t); return (int)(t->ne[0] / f->vals * f->bytes); }
const void *data(const Ten *t) { return t->f < 0 ? host(t->off) : fmap[t->f] + fdat[t->f] + t->off; }
uint64_t ga(const Ten *t) { return t->f < 0 ? t->off : gpu_file(t->f) + fdat[t->f] + t->off; }

const char *key(const char *f, ...) {
    static char k[96];
    va_list v; va_start(v, f); vsnprintf(k, sizeof k, f, v); va_end(v);
    return k;
}
uint64_t sess_stride, row_table;
void run(const char *k, A a, Grid g) { a.p[10] = sess_stride; a.p[11] = row_table; gpu_run(k, NULL, 0, &a, sizeof a, g); }

// The row tables, and Splash's split partials [split][rows][stride] and arrival counters (each kernel resets its own)
static uint64_t tables, part, arrived; static int table_bytes;
void ops_init(int max_rows, size_t partials) {
    table_bytes = max_rows * 8 + ROWS_HDR;
    tables = alloc((size_t)64 * table_bytes);
    const size_t least = (size_t)8 * 128 * 16384;
    part = alloc(4 * (partials > least ? partials : least)); arrived = alloc(65536);
}
uint64_t rows_next(void) { // a slot is used again only after the submissions that read it have completed
    static int slot;
    row_table = tables + (uint64_t)(slot++ & 63) * table_bytes + ROWS_HDR;
    *(int *)((char *)host(row_table) - ROWS_HDR) = 0;
    return row_table;
}
void rows(int T, const int *s, const int *p) { int *r = host(rows_next()); for (int t = 0; t < T; t++) r[2 * t] = s[t], r[2 * t + 1] = p[t]; }
void rows_seq(int T, int s, int pos) { int *r = host(rows_next()); for (int t = 0; t < T; t++) r[2 * t] = s, r[2 * t + 1] = pos + t; }

size_t img_bytes(const Ten *w) {
    const Fmt *f = fmt(w);
    if (!f->p0 || w->ne[0] % 256) return 0;
    const size_t G = w->ne[0] / 32, R = (w->ne[1] * w->ne[2] + 63) & ~63ull;
    return R * G * (f->p0 + f->p1) + R * (G / f->mg) * f->mb;
}
void img_make(Ten *w) {
    const int G = (int)w->ne[0] / 32, R = (int)(w->ne[1] * w->ne[2]);
    w->irp = (R + 63) & ~63;
    RUN(key("repack %d", w->ty), (int)(((long)G * R + 255) / 256), 1, 256, .p = {ga(w), w->img}, .i = {G, R, rowb(w), w->perm});
}
void img_planes(const Ten *w, uint64_t pl[3]) {
    const Fmt *f = fmt(w);
    const uint64_t G = (uint64_t)w->ne[0] / 32, R = (uint64_t)w->irp, r = (uint64_t)w->ir0; // r: a view's first row ([rows / 64][G][64][bytes] a plane)
    pl[0] = w->img + r * G * f->p0;
    pl[2] = w->img + R * G * (f->p0 + f->p1) + r * (G / f->mg) * f->mb;
    pl[1] = f->p1 ? w->img + R * G * f->p0 + r * G * f->p1 : pl[2];
}

void split_buffers(uint64_t b[2]) { b[0] = part; b[1] = arrived; }

// Splash's K splits of a decode tile's projections of K inputs to N columns, `bytes` of weights (KernelSelection.cpp
// bf16Projection): the column tile's (up to 2 rows, columnSplits by kColumnLaw: while the grid's sixteenths of a bit per
// weight stay under 72 a core) or the matrix tile's (matrixSplits by kMatrixLaw: while the grid's bytes in flight stay
// under 600 ns of the class's memory rate, classMemoryBytesPerSecond on Apple10: the listed count at or below the cores
// scaled to them, at most the next listed count's rate), each split at least 512 inputs, at most 8.
#ifdef __linux__
enum { COLUMN_ROWS = 4 }; // the most rows of the column tile (GGUF_COLUMN_ROWS): on a RX 9070 XT 4 take 15 us where the prefill tile takes 36
#else
enum { COLUMN_ROWS = 2 };
#endif
static int splits(int T, int N, int K, long bytes) {
    static const struct { int cores; long rate; } mem[] = {{16, 290677085356L}, {20, 290677085356L}, {32, 450935564252L}};
    const int cores = gpu_cores(), i = cores >= 32 ? 2 : cores >= 20;
    long rate = (long)((__int128)mem[i].rate * cores / mem[i].cores);
    if (i < 2 && cores >= 16 && mem[i + 1].rate < rate) rate = mem[i + 1].rate;
    const long bits16 = bytes * 128 / ((long)N * K), grid = N / 32;
    const long unit = T <= COLUMN_ROWS ? grid * bits16 : grid * (256L * 4 * 8 * bits16 / 128), most = T <= COLUMN_ROWS ? 72L * cores : rate / 1000000 * 600 / 1000;
    int s = 1;
    while (s < 8 && s * unit < most && K / (2 * s) >= 512 && (K / 32) % (2 * s) == 0) s *= 2;
    return s;
}

// Splash's prefill tile (LinearGguf.cpp addGgufPrefill, kernels/metal/linear/gguf_linear.metal): one dispatch per format over
// the column tiles of its segments in order (gguf_prefill_<format>_a, 128-row tiles, 128 threads), on the narrow
// 32-column tile where the 64-column grid holds fewer than narrowPrefillWaves threadgroups a core (prefillColumns: 2 on
// Apple10's 32 cores or more, never on fewer), and always on a GPU of 6 cores or fewer: on an A17 Pro's the narrow tile
// took 2 to 6% less time at every shape of FLUX.2 klein and LFM3 (1.70 against 1.67 TFLOPS at 1536 rows, 1.66 against
// 1.56 at 512), the same bits.
static void proj_prefill(int n, const Ten *const *w, int T, uint64_t x, uint64_t y, int stride, const int *off) {
    const int K = (int)w[0]->ne[0], cores = gpu_cores(), waves = cores >= 32 ? 2 : 0, tiles = (T + 127) / 128, few = cores <= 6;
    for (int s = 0, done = 0; s < n; s++) {
        if (done >> s & 1) continue;
        const Fmt *f = fmt(w[s]);
        struct { uint32_t input_size, rows, out_stride, cols[3], offset[3]; } p = {K, T, stride, {0}, {0}};
        uint64_t b[11] = {x, [10] = y};
        int k = 0, columns = 0;
        for (int t = s; t < n; t++) {
            if (fmt(w[t]) != f) continue;
            done |= 1 << t;
            p.cols[k] = (uint32_t)w[t]->ne[1]; p.offset[k] = off[t]; columns += p.cols[k];
            for (int j = k++; j < 3; j++) img_planes(w[t], b + 1 + 3 * j); // the last again in the free places
        }
        const int tile = K % 128 == 0 && (few || tiles * (columns / 64) < waves * cores) ? 32 : 64;
        gpu_run(key("gguf_prefill_%s_a%s", f->name, tile == 32 ? "_n32" : ""), b, 11, &p, sizeof p, GRID(tiles, columns / tile, 1, 128));
    }
}

// Splash's decode projections (kernels/metal/linear/linear_gguf_matrix.metal, linear/linear_gguf_column.metal), past 64 rows of a
// prompt the prefill tile. kind 'a' (bf16 out), 'f' (F32 out), 'l' (hyper low), 'u' (hyper mix of the normalized streams
// aux), 'g' (bf16(v) silu(aux)); the prefill tile has 'a' and 'u' alone. Up to 2 rows take the column tile, 3 to 16 a row
// group the matrix tile (Splash's choice on this GPU): one group of the plan's rows in 16-row fragments
// (matrixRowGroups: _m16 to _m64), two past 64 rows; the hyper mix's of 16 rows each, unsplit. A GPU without the matrix
// tile (gpu_matrix) takes the prefill and column tiles for these rows.
int decoding;
void proj(char kind, const Ten *w, int T, uint64_t x, uint64_t y, uint64_t aux, int stride, int off) {
    const int K = (int)w->ne[0], N = (int)w->ne[1], mix = kind == 'u', prompt = T > 64 && !decoding;
    if (prompt && !mix) { proj_prefill(1, &w, T, x, y, stride, &off); return; }
    if (T > COLUMN_ROWS && !gpu_matrix() && !mix) { // the prefill tile, or for the kinds it lacks the column tile, a few rows at a time
        if (kind == 'a') { proj_prefill(1, &w, T, x, y, stride, &off); return; }
        const uint64_t to = (uint64_t)stride * (kind == 'f' ? 4 : 2);
        for (int r = 0; r < T; r += COLUMN_ROWS) proj(kind, w, T - r < COLUMN_ROWS ? T - r : COLUMN_ROWS, x + (uint64_t)r * K * 2, y + r * to, aux ? aux + (uint64_t)r * stride * 2 : 0, stride, off);
        return;
    }
    const unsigned f = fmt_id(w);
    const struct { uint32_t rows, input_size, out_stride, out_offset, format, splits; } p = {T, K, mix ? N : stride, off, f, mix ? 1 : splits(T, N, K, (long)rowb(w) * N)};
    const int aux_in = mix || kind == 'g', two = T > 64;
    uint64_t b[8] = {x, 0, 0, 0, y, aux_in ? aux : part, aux_in ? part : arrived, aux_in ? arrived : 0};
    img_planes(w, b + 1);
    const char e[2] = {kind}; char tile[8] = "";
    if (T > COLUMN_ROWS) snprintf(tile, sizeof tile, "_m%d", mix ? 16 : ((two ? (T + 1) / 2 : T) + 15) / 16 * 16);
    if (prompt || (T > COLUMN_ROWS && !gpu_matrix())) gpu_run(key("gguf_prefill_u %u %u %u", f, f, f), b, 6, &p, sizeof p, GRID((T + 127) / 128, N / 64, 1, 128));
    else gpu_run(key("gguf_%s_%s%s %u %u %u", T > COLUMN_ROWS ? "matrix" : "column", kind == 'f' ? "a_f32" : e, tile, f, f, f), b, 8, &p, sizeof p,
                 GRID((mix ? N / 4 : N) / 32, p.splits, T <= COLUMN_ROWS ? 1 : mix ? (T + 15) / 16 : 1 + two, 256));
}
void proj_fused(int n, Ten *const *w, int T, uint64_t x, uint64_t y, int stride, const int *off) {
    if (T > 64) { // no fused kernel of two row groups: a decode step's segments go apart
        if (!decoding) proj_prefill(n, (const Ten *const *)w, T, x, y, stride, off);
        else for (int s = 0; s < n; s++) proj('a', w[s], T, x, y, 0, stride, off[s]);
        return;
    }
#ifndef __linux__
    if (T > 2 && T <= 4 && !gpu_matrix()) { // two rows at a time of the column tile take less than the prefill tile's launch a format
        const uint64_t K = (uint64_t)w[0]->ne[0];
        for (int r = 0; r < T; r += 2) proj_fused(n, w, T - r < 2 ? 1 : 2, x + (uint64_t)r * K * 2, y + (uint64_t)r * (uint64_t)stride * 2, stride, off);
        return;
    }
#endif
    if (T > COLUMN_ROWS && !gpu_matrix()) { proj_prefill(n, (const Ten *const *)w, T, x, y, stride, off); return; }
    int o[3] = {0, 1, 2}, N = 0; long bytes = 0; // the segments in Splash's tile order: the most bits a weight first, stably
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && rowb(w[o[j]]) > rowb(w[o[j - 1]]); j--) { const int t = o[j]; o[j] = o[j - 1]; o[j - 1] = t; }
    struct { uint32_t rows, input_size, out_stride, cols[3], fmt[3], offset[3], splits; } p = {T, (uint32_t)w[0]->ne[0], stride, {0}, {0}, {0}, 0};
    uint64_t b[13] = {x, [10] = y, part, arrived};
    unsigned f[3];
    for (int i = 0; i < 3; i++) { // the last again in the free places
        const int s = o[i < n ? i : n - 1];
        img_planes(w[s], b + 1 + 3 * i); f[i] = fmt_id(w[s]);
        if (i < n) p.cols[i] = (uint32_t)w[s]->ne[1], p.fmt[i] = f[i], p.offset[i] = off[s], N += p.cols[i], bytes += (long)rowb(w[s]) * p.cols[i];
    }
    fmt_set(f, 3);
    p.splits = splits(T, N, p.input_size, bytes);
    char tile[8] = "";
    if (T > COLUMN_ROWS) snprintf(tile, sizeof tile, "_m%d", (T + 15) / 16 * 16);
    gpu_run(key("gguf_%s_fused%s %u %u %u", T > COLUMN_ROWS ? "matrix" : "column", tile, f[0], f[1], f[2]), b, 13, &p, sizeof p, GRID(N / 32, p.splits, 1, 256));
}
