// lisa-core: dispatch helpers.
#include "ops.h"

int dbg, rows_max; long pbytes; uint64_t sess_stride;
jmp_buf *die_jmp;
char die_msg[256];
int sp_step;
static uint64_t sp_part, sp_cnt; // Splash's split partials [split][rows][stride] and arrival counters (each kernel resets its own)
static uint64_t sbase, stop, rtab; static int rmax, rslot;
uint64_t alloc(size_t n) { uint64_t a = sbase + stop; stop += (n + 255) & ~255ull; return a; }
size_t alloc_used(void) { return stop; }
uint64_t ga(Ten *t) { return t->f < 0 ? t->off : gpu_file(t->f) + fdat[t->f] + t->off; } // f -1: off is a scratch address
// type 40: af4g64 (not a GGUF type: Splash's 4-bit draft, see qwen4.c bf16_af4): per 64 values a half scale, a half
// bias and 32 code bytes (byte l: value l in the low nibble, value 32 + l in the high one)
static const int qbs[41] = {[0] = 1, [1] = 1, [8] = 32, [12] = 256, [13] = 256, [14] = 256, [20] = 32, [23] = 256, [30] = 1, [40] = 64};
static const int qbb[41] = {[0] = 4, [1] = 2, [8] = 34, [12] = 144, [13] = 176, [14] = 210, [20] = 18, [23] = 136, [30] = 2, [40] = 36};
int rowb(Ten *t) { return (int)(t->ne[0] / qbs[t->ty] * qbb[t->ty]); }
void ops_init(uint64_t scratch, int max_rows) {
    sbase = scratch; rmax = max_rows; rtab = alloc((size_t)64 * (max_rows * 8 + ROWS_HDR));
    sp_part = alloc((size_t)8 * 128 * 16384 * 4); sp_cnt = alloc(65536); memset(host(sp_cnt), 0, 65536);
}
// The split partials for projections of more rows by wider outputs than a decode step's (a draft batch's head rows
// over the vocabulary): [4 splits, the most a 2048-wide input takes][rows][stride] floats.
void sp_part_reserve(size_t floats) { if (floats * 4 > (size_t)8 * 128 * 16384 * 4) sp_part = alloc(floats * 4); }
// Row tables rotate through 64 slots: a slot is reused only after the submissions that read it have completed.
static uint64_t cur_rows;
// Each slot: the tree header (ROWS_HDR bytes, see TON in prelude.h), then the rows.
static int *slot_next(void) {
    cur_rows = rtab + (uint64_t)(rslot++ & 63) * (rmax * 8 + ROWS_HDR) + ROWS_HDR;
    int *r = host(cur_rows);
    r[-ROWS_HDR / 4] = 0;
    return r;
}
void rows(int T, const int *s, const int *p) {
    int *r = slot_next();
    rows_max = 0;
    for (int t = 0; t < T; t++) { r[2 * t] = s[t]; r[2 * t + 1] = p[t]; if (p[t] > rows_max) rows_max = p[t]; }
}
void rows_use(uint64_t rt, int maxpos) { cur_rows = rt; rows_max = maxpos; }
uint64_t rows_addr(void) { return cur_rows; }
uint64_t rows_gpu(int maxpos) {
    slot_next();
    rows_max = maxpos;
    return cur_rows;
}
void rows_seq(int T, int s, int pos) {
    int *r = slot_next();
    for (int t = 0; t < T; t++) { r[2 * t] = s; r[2 * t + 1] = pos + t; }
    rows_max = pos + T - 1;
}
void dispatch(const char *fn, int ty, A a, int gx, int gy, int th) {
    a.p[10] = sess_stride; a.p[11] = cur_rows;
    gpu_run(fn, ty, a, gx, gy, th, pbytes); pbytes = 0;
}
// A weight image's planes by GGUF type: bytes a group of 32 in each plane (p0, p1), a meta unit's bytes (mb) and its
// groups (mg); 0 for a type with no image
static int img_unit(int ty, int *p0, int *p1, int *mb, int *mg) {
    *p0 = ty == 8 ? 32 : ty == 30 ? 64 : 16; *p1 = ty == 13 ? 4 : ty == 14 ? 8 : 0; *mb = ty == 8 ? 2 : ty == 23 ? 8 : ty == 14 ? 20 : ty == 40 || ty == 30 ? 4 : 16; *mg = ty == 8 ? 1 : ty == 40 ? 2 : 8;
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23 || ty == 30 || ty == 40;
}
// Splash's decode projections (src/kernels/linear/linear_gguf_matrix.metal, linear_gguf_column.metal):
// its format ids, a weight image's planes (w0, w1 or meta where the format has no plane 1, meta), and the dispatches.
unsigned sp_fmt(int ty) {
    switch (ty) { case 8: return 6; case 12: return 0; case 13: return 3; case 14: return 4; case 20: return 2; case 23: return 1; case 30: return 41; case 40: return 26; }
    fprintf(stderr, "lisa: no Splash format for type %d\n", ty); exit(1);
}
void sp_planes(Ten *w, uint64_t pl[3]) {
    int P0, P1, mb, mg; img_unit(w->ty, &P0, &P1, &mb, &mg);
    const uint64_t G = (uint64_t)w->ne[0] / 32, Rp = (uint64_t)w->irp;
    const uint64_t r0 = (uint64_t)w->ir0; // a view from a whole plane tile on ([N / 64][G][64][P] a plane)
    pl[0] = w->img + r0 * G * P0; pl[2] = w->img + Rp * G * (P0 + P1) + r0 * (G / mg) * mb;
    pl[1] = P1 ? w->img + Rp * G * P0 + r0 * G * P1 : pl[2];
}
typedef struct { uint32_t rows, input_size, out_stride, out_offset, format, splits; } SpCol;
typedef struct { uint32_t rows, input_size, out_stride, cols[3], fmt[3], offset[3], splits; } SpFused;
// kind 'a' (bf16 out), 'f' (F32 out: _a_f32), 'l' (hyper low), 'u' (hyper mix of normalized aux), 'g' (bf16(v) silu(aux));
// rows <= 2 take the column tile, 3 to 16 the matrix tile (Splash's choice on this GPU)
// Splash's K splits of a decode-tile plan (KernelSelection.cpp bf16Projection): the column tile's (up to 2 rows,
// columnSplits by kColumnLaw: while the grid's sixteenths of a bit per weight stay under 72 a core) or the matrix
// tile's (matrixSplits by kMatrixLaw: while the grid's bytes in flight stay under 600 ns of the class's memory rate,
// Apple10 450.9 GB/s at 32 cores, scaled by its cores), each split at least 512 inputs, at most 8; bits16 the unit's
// sixteenths of a bit per weight.
static int sp_splits(int T, int N, int K, long bits16) {
    const int cores = gpu_cores() ? gpu_cores() : 40, col = T <= 2;
    // classMemoryBytesPerSecond on Apple10: the listed count at or below the cores (16, 20, 32; the least below them
    // all) scaled to them, at most the next listed count's rate
    static const long lc[3] = {16, 20, 32}, lr[3] = {290677085356L, 290677085356L, 450935564252L};
    int bi = 0; while (bi < 2 && lc[bi + 1] <= cores) bi++;
    long rate = (long)((__int128)lr[bi] * cores / lc[bi]);
    if (bi < 2 && lc[bi] <= cores && lr[bi + 1] < rate) rate = lr[bi + 1];
    const long grid = N / 32;
    const long need = rate / 1000000 * 600 / 1000, inflight = 256L * 4 * 8 * bits16 / (16 * 8);
    int s = 1;
    while (s < 8 && (col ? grid * s * bits16 < 72L * cores : grid * s * inflight < need) && K / (2 * s) >= 512 && (K / 32) % (2 * s) == 0) s *= 2;
    return s;
}
// Splash's format names, by format id (GGUF_FMT_*, quant_formats.h's QUANT_FORMATS order): its kernels' names
static const char *sp_fname(unsigned id) {
    static const char *n[] = {"q4k", "iq4xs", "iq4nl", "q5k", "q6k", "q3k", "q80", "iq3s", "q2k", "iq3xxs", "iq2xxs", "iq2xs",
        "iq2s", "iq1s", "iq1m", "q40", "q41", "mxfp4", "pq20", "af2g32", "af2g64", "af2g128", "af3g32", "af3g64", "af3g128",
        "af4g32", "af4g64", "af4g128", "af5g32", "af5g64", "af5g128", "af6g32", "af6g64", "af6g128", "af8g32", "af8g64",
        "af8g128", "nvfp4", "fp8", "q50", "q51", "bf16", "f16", "q20", "nvfp464", "mxfp8", "bf1664", "f1664"};
    return id < 48 ? n[id] : "q4k";
}
void sp_proj(char kind, Ten *w, int T, uint64_t x, uint64_t y, uint64_t aux, int ostride, int ooff, int splits) {
    const int wide = sp_step && T > 64; // a decode step's 65 to 128 rows: two row groups (matrixRowGroups)
    if (T > 128 && sp_step) { fprintf(stderr, "lisa: a decode step of %d rows\n", T); exit(1); }
    if (!splits && (T <= 64 || wide)) splits = kind == 'u' ? 1 : sp_splits(T, (int)w->ne[1], (int)w->ne[0], (long)rowb(w) * 8 * 16 / w->ne[0]);
    if (T > 64 && !wide) { // a prompt chunk past the decode tiles' rows (prefillDecodeTileRows): the prefill tile
        if (kind == 'a' || kind == 'l') { sp_prefill(1, &w, T, x, y, ostride, &ooff); return; }
        if (kind != 'u') { fprintf(stderr, "lisa: no prefill tile for a '%c' projection\n", kind); exit(1); }
        // the hyper mix's up projection and mix (gguf_prefill_u: tiles of 16 hidden columns of each stream), aux the
        // normalized streams
        uint64_t pl[3]; sp_planes(w, pl);
        const unsigned f = sp_fmt(w->ty), fc[3] = {f, f, f};
        const SpCol p = {(uint32_t)T, (uint32_t)w->ne[0], (uint32_t)w->ne[1], 0, f, 1};
        const uint64_t b[6] = {x, pl[0], pl[1], pl[2], y, aux};
        gpu_sp("gguf_prefill_u", fc, 3, b, 6, &p, sizeof p, 6, (T + 127) / 128, (int)w->ne[1] / 64, 1, 128, (long)rowb(w) * w->ne[1]);
        return;
    }
    char fn[48]; const int col = T <= 2, N = kind == 'u' ? (int)w->ne[1] / 4 : (int)w->ne[1];
    const char *e = kind == 'a' ? "a" : kind == 'f' ? "a_f32" : kind == 'l' ? "l" : kind == 'u' ? "u" : "g";
    // the matrix tile's one row group of the plan's rows in 16-row fragments (matrixRowGroups: _m16 to _m64); the
    // hyper mix's on 16-row groups (gguf_matrix_u_m16, unsplit)
    const int mr = wide ? ((T + 1) / 2 + 15) / 16 * 16 : (T + 15) / 16 * 16, rg = kind == 'u' ? (T + 15) / 16 : wide ? 2 : 1;
    if (col) snprintf(fn, sizeof fn, "gguf_column_%s", e);
    else if (kind == 'u') snprintf(fn, sizeof fn, "gguf_matrix_u_m16");
    else snprintf(fn, sizeof fn, "gguf_matrix_%s_m%d", e, mr);
    uint64_t pl[3]; sp_planes(w, pl);
    const unsigned f = sp_fmt(w->ty), fc[3] = {f, f, f};
    const SpCol p = {(uint32_t)T, (uint32_t)w->ne[0], (uint32_t)(kind == 'u' ? w->ne[1] : ostride), (uint32_t)ooff, f, (uint32_t)splits};
    const int ax = kind == 'u' || kind == 'g';
    const uint64_t b[9] = {x, pl[0], pl[1], pl[2], y, ax ? aux : sp_part, ax ? sp_part : sp_cnt, ax ? sp_cnt : 0};
    gpu_sp(fn, fc, 3, b, ax ? 8 : 7, &p, sizeof p, ax ? 8 : 7, N / 32, kind == 'u' ? 1 : splits, col ? 1 : rg, 256, pbytes); pbytes = 0;
}
// up to three projections of x into one bf16 output (rows of ostride), segment s at column off[s], in Splash's tile
// order (the most bits a weight first, stably)
void sp_fused(int n, Ten **w, int T, uint64_t x, uint64_t y, int ostride, const int *off, int splits) {
    if (T > 64 && sp_step) { // past 64 rows a decode step's segments go apart (no fused bf16 kernel of two row groups)
        for (int s = 0; s < n; s++) sp_proj('a', w[s], T, x, y, 0, ostride, off[s], 0);
        return;
    }
    if (T > 64) { sp_prefill(n, w, T, x, y, ostride, off); return; } // the prefill tile (addGgufPrefill)
    if (!splits) { // the unit's split: its segments' columns, their mean bits a weight
        long bytes = 0; int N = 0;
        for (int s = 0; s < n; s++) { bytes += (long)rowb(w[s]) * w[s]->ne[1]; N += (int)w[s]->ne[1]; }
        splits = sp_splits(T, N, (int)w[0]->ne[0], bytes * 8 * 16 / ((long)N * w[0]->ne[0]));
    }
    int o[3] = {0, 1, 2};
    double bpw[3];
    for (int s = 0; s < n; s++) { // Splash's bitsPerWeight: (plane0 + plane1) 8 / 32 + meta 8 / (32 meta groups)
        int P0, P1, MB, MG; img_unit(w[s]->ty, &P0, &P1, &MB, &MG);
        bpw[s] = (P0 + P1) * 8.0 / 32.0 + MB * 8.0 / (32.0 * MG);
    }
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && bpw[o[j]] > bpw[o[j - 1]]; j--) { int t = o[j]; o[j] = o[j - 1]; o[j - 1] = t; }
    SpFused p = {(uint32_t)T, (uint32_t)w[0]->ne[0], (uint32_t)ostride, {0}, {0}, {0}, (uint32_t)splits};
    uint64_t b[14] = {x};
    unsigned fs[3]; int cols = 0;
    for (int i = 0; i < 3; i++) {
        Ten *s = w[o[i < n ? i : n - 1]];
        if (i < n) { p.cols[i] = (uint32_t)s->ne[1]; p.fmt[i] = sp_fmt(s->ty); p.offset[i] = (uint32_t)off[o[i]]; cols += (int)s->ne[1]; fs[i] = p.fmt[i]; }
        sp_planes(s, b + 1 + 3 * i);
    }
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && fs[j] < fs[j - 1]; j--) { unsigned t = fs[j]; fs[j] = fs[j - 1]; fs[j - 1] = t; }
    int d = 1; for (int i = 1; i < n; i++) if (fs[i] != fs[d - 1]) fs[d++] = fs[i];
    for (int i = d; i < 3; i++) fs[i] = fs[d - 1];
    b[10] = y; b[11] = sp_part; b[12] = sp_cnt;
    char fn[32]; snprintf(fn, sizeof fn, T <= 2 ? "gguf_column_fused" : "gguf_matrix_fused_m%d", (T + 15) / 16 * 16);
    gpu_sp(fn, fs, 3, b, 13, &p, sizeof p, 13, cols / 32, splits, 1, 256, pbytes); pbytes = 0;
}
size_t img_bytes(Ten *w) {
    int p0, p1, mb, mg;
    if (!img_unit(w->ty, &p0, &p1, &mb, &mg) || w->ne[0] % 256) return 0;
    const size_t G = w->ne[0] / 32, R = (size_t)w->ne[1] * (w->ne[2] ? w->ne[2] : 1), Rp = (R + 63) & ~63ull;
    return (Rp * G * (p0 + p1) + Rp * (G / mg) * mb + 255) & ~255ull;
}
void img_make(Ten *w) {
    const size_t n = img_bytes(w);
    if (!n) return;
    const int G = (int)w->ne[0] / 32, R = (int)(w->ne[1] * (w->ne[2] ? w->ne[2] : 1));
    w->img = alloc(n); w->irp = (R + 63) & ~63;
    RUN("repack", w->ty, (int)(((long)G * R + 255) / 256), 1, 256, .p = {ga(w), w->img}, .i = {G, R, rowb(w), w->perm});
}
// Splash's prefill tile (LinearGguf.cpp addGgufPrefill, kernels/linear/gguf_linear.metal): up to three projections
// of the bf16 rows x [T][K] into the bf16 rows y (out_stride ostride, segment s at column off[s]), one dispatch per
// format over the column tiles of its segments in order (gguf_prefill_<format>_a, 128-row tiles, 128 threads), on the
// narrow 32-column tile where the 64-column grid holds fewer than narrowPrefillWaves threadgroups a core
// (prefillColumns: 2 on Apple10's 32 cores or more, never on fewer).
void sp_prefill(int n, Ten **w, int T, uint64_t x, uint64_t y, int ostride, const int *off) {
    const int K = (int)w[0]->ne[0], cores = gpu_cores() ? gpu_cores() : 40, waves = cores >= 32 ? 2 : 0;
    int done = 0;
    for (int s = 0; s < n; s++) {
        if (done >> s & 1) continue;
        const unsigned f = sp_fmt(w[s]->ty);
        struct { uint32_t input_size, rows, out_stride, cols[3], offset[3]; } p = {(uint32_t)K, (uint32_t)T, (uint32_t)ostride, {0}, {0}};
        uint64_t b[11] = {x};
        int k = 0, columns = 0;
        for (int t = s; t < n; t++) {
            if (sp_fmt(w[t]->ty) != f) continue;
            done |= 1 << t;
            p.cols[k] = (uint32_t)w[t]->ne[1]; p.offset[k] = (uint32_t)off[t]; columns += (int)w[t]->ne[1];
            sp_planes(w[t], b + 1 + 3 * k); pbytes += (long)rowb(w[t]) * w[t]->ne[1]; k++;
        }
        for (int t = k; t < 3; t++) { b[1 + 3 * t] = b[1 + 3 * (k - 1)]; b[2 + 3 * t] = b[2 + 3 * (k - 1)]; b[3 + 3 * t] = b[3 + 3 * (k - 1)]; }
        b[10] = y;
        const long groups = (long)((T + 127) / 128) * (columns / 64);
        const int tile = K % 128 == 0 && groups < (long)waves * cores ? 32 : 64;
        char fn[48]; snprintf(fn, sizeof fn, "gguf_prefill_%s_a%s", sp_fname(f), tile == 32 ? "_n32" : "");
        gpu_sp(fn, 0, 0, b, 11, &p, sizeof p, 11, (T + 127) / 128, columns / tile, 1, 128, pbytes); pbytes = 0;
    }
}
void chk(const char *nm, uint64_t a, int n) {
    if (!dbg) return;
    gpu_wait(gpu_submit());
    double s = 0; float *p = host(a); for (int i = 0; i < n; i++) s += p[i];
    fprintf(stderr, "%-12s %14.6f  %10.6f %10.6f\n", nm, s, p[0], p[n - 1]);
    gpu_begin();
}
