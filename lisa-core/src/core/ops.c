// lisa-core: dispatch helpers.
#include "ops.h"

int dbg, rows_max; long pbytes; uint64_t sess_stride;
jmp_buf *die_jmp;
char die_msg[256];
static uint64_t sbase, stop, rtab, qa, qs, qa_src; static int rmax, rslot, qa_rows, qa_k;
// mx's split partials and arrival counters, in slots that successive dispatches rotate through (several may run alongside)
enum { MX_SLOTS = 8, MX_PART = 3 << 20, MX_CNT = 4096 };
static uint64_t mxpart, mxcnt; static int mxslot;
// mxf's segment tables, one a call site: a site's table holds the same addresses at every call, so rewriting it while
// an earlier step's dispatch still reads it changes nothing
enum { MXF_SITES = 256, MXF_SEGS = 4 };
static uint64_t mxftab;
// a short prompt's input in half for mx (rows padded with zeros to whole fragments): which rows of which source it holds
enum { HX_ROWS = 64, HX_K = 16384 };
static uint64_t hx, hx_src; static int hx_rows, hx_k, hx_xs;
uint64_t alloc(size_t n) { uint64_t a = sbase + stop; stop += (n + 255) & ~255ull; return a; }
uint64_t ga(Ten *t) { return t->f < 0 ? t->off : gpu_file(t->f) + fdat[t->f] + t->off; } // f -1: off is a scratch address
// type 40: af4g64 (not a GGUF type: Splash's 4-bit draft, see qwen4.c bf16_af4): per 64 values a half scale, a half
// bias and 32 code bytes (byte l: value l in the low nibble, value 32 + l in the high one)
static const int qbs[41] = {[0] = 1, [1] = 1, [8] = 32, [12] = 256, [13] = 256, [14] = 256, [20] = 32, [23] = 256, [30] = 1, [40] = 64};
static const int qbb[41] = {[0] = 4, [1] = 2, [8] = 34, [12] = 144, [13] = 176, [14] = 210, [20] = 18, [23] = 136, [30] = 2, [40] = 36};
int rowb(Ten *t) { return (int)(t->ne[0] / qbs[t->ty] * qbb[t->ty]); }
void ops_init(uint64_t scratch, int max_rows) {
    sbase = scratch; rmax = max_rows; rtab = alloc((size_t)64 * (max_rows * 8 + 512));
    qa = alloc((size_t)max_rows * 8 * 2048); qs = alloc((size_t)max_rows * 8 * 2048 / 32 * 4); // the prompt path's int8 input
    hx = alloc((size_t)HX_ROWS * HX_K * 2);
    mxftab = alloc((size_t)MXF_SITES * MXF_SEGS * 6 * 8);
    mxpart = alloc((size_t)MX_SLOTS * MX_PART); mxcnt = alloc((size_t)MX_SLOTS * MX_CNT * 4); memset(host(mxcnt), 0, (size_t)MX_SLOTS * MX_CNT * 4);
}
// Row tables rotate through 64 slots: a slot is reused only after the submissions that read it have completed.
static uint64_t cur_rows;
// Each slot: the tree header (512 bytes, see TON in common.metal), then the rows.
static int *slot_next(void) {
    cur_rows = rtab + (uint64_t)(rslot++ & 63) * (rmax * 8 + 512) + 512;
    int *r = host(cur_rows);
    r[-128] = 0;
    return r;
}
void rows(int T, const int *s, const int *p) {
    int *r = slot_next();
    rows_max = 0;
    for (int t = 0; t < T; t++) { r[2 * t] = s[t]; r[2 * t + 1] = p[t]; if (p[t] > rows_max) rows_max = p[t]; }
}
void rows_use(uint64_t rt, int maxpos) { cur_rows = rt; rows_max = maxpos; }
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
void go5(const char *fn, int ty, int md, int nr, int tt, int sk, A a, int gx, int gy, int th) {
    int k[5] = {ty, md, nr, tt, sk};
    a.p[10] = sess_stride; a.p[11] = cur_rows;
    if (strncmp(fn, "mm", 2) && strcmp(fn, "q8pack")) qa_src = 0; // any other kernel (but q8pack, which writes only
    // weight planes) may rewrite the input whose int8 copy qa holds
    if (strcmp(fn, "mx") && strcmp(fn, "tohalf")) hx_src = 0; // and the half copy hx (mx: see mm)
    gpu_run(fn, k, a, gx, gy, th, pbytes); pbytes = 0;
}
// y = W x with an epilogue (see mv in lisa.metal); slots > 1 selects experts through a.p[5].
void mv(Ten *w, int md, int tt, int slots, A a) {
    if (tt > 8) { fprintf(stderr, "lisa: a matvec of %d rows (8 at most): md %d, %lld x %lld, type %d\n", tt, md, (long long)w->ne[0], (long long)w->ne[1], w->ty); exit(1); }
    int K = (int)w->ne[0], N = (int)w->ne[1], U = 32, L = K / U < 32 ? K / U : 32, nr = md == 2 ? 4 : N % 4 ? 1 : 4, sk = 1;
    if (md != 2 && (long)N * (slots > 8 ? 8 : slots) < 8192) nr = N % 2 ? 1 : 2; // choices independent of the verify rows: their sums match serial
    if (md == 1) nr = 4; // the hyper down's threadgroups each norm the streams: fewer of them
    if (slots > 1) nr = 1; // experts: more threadgroups ran faster
    int ng = md == 2 ? N / 4 : (N + nr - 1) / nr;
    while (sk < 4 && (long)(ng + 4 / sk * (32 / L) - 1) / (4 / sk * (32 / L)) * (slots > 8 ? 8 : slots) < 320 && K / U >= L * sk * 2) sk *= 2;
    int per = 4 / sk * (32 / L);
    a.p[0] = ga(w); a.i[0] = K; a.i[1] = N; a.i[2] = rowb(w); a.i[4] = rowb(w) * N;
    pbytes = (long)rowb(w) * N * (slots > 1 ? slots : 1);
    go5("mv", w->ty, md, nr, tt, sk, a, (ng + per - 1) / per, slots, 128);
}

// Up to 16 rows on the matrix units (mx in linear.metal): every row's sums independent of the row count. tiles: grouped
// experts (route's table, at most ntiles tiles of 16 rows). K splits only by shape, so a row sums in the same order at
// every row count.
static int img_ty(int ty) { return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23 || ty == 30 || ty == 40; }
static int img_unit(int ty, int *p0, int *p1, int *mb, int *mg) {
    *p0 = ty == 8 ? 32 : ty == 30 ? 64 : 16; *p1 = ty == 13 ? 4 : ty == 14 ? 8 : 0; *mb = ty == 8 ? 2 : ty == 23 ? 8 : ty == 14 ? 20 : ty == 40 || ty == 30 ? 4 : 16; *mg = ty == 8 ? 1 : ty == 40 ? 2 : 8;
    return img_ty(ty);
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
    go5("repack", w->ty, 0, 1, 1, 1, (A){.p = {ga(w), w->img}, .i = {G, R, rowb(w)}}, (int)(((long)G * R + 255) / 256), 1, 256);
}
// LISA_MXONLY (a test): the matrix tile at every row count, whose rows do not depend on each other, so that verify
// and tree rows equal serial rows
static int mxonly(void) { static int on = -1; if (on < 0) on = getenv("LISA_MXONLY") != NULL; return on; }
int mx_ok(Ten *w) { static int off = -1; if (off < 0) off = getenv("LISA_NOMX") != NULL; return !off && w->img; }
// Routed experts of a decode step (mxe in linear.metal): md 4 gate (w) and up (a.p[4], an image), or 0. s (su: its up)
// or NULL: the shared expert as a slice of the routed experts' width, run by the tiles of expert ne[2] (Splash's shared
// slices), from its own images in its own format (NR).
static int mxe_args(Ten *w, A *a, uint64_t tiles, Ten *s, Ten *su) {
    a->p[0] = w->img; a->p[5] = tiles; a->i[0] = (int)w->ne[0]; a->i[1] = (int)w->ne[1]; a->i[4] = w->irp;
    if (!s) return 1;
    a->p[3] = s->img; a->p[7] = su ? su->img : 0; a->i[8] = s->irp; a->i[9] = (int)w->ne[2];
    return s->ty;
}
void mxe(Ten *w, int md, uint64_t tiles, int ntiles, A a, Ten *s, Ten *su) {
    const int nr = mxe_args(w, &a, tiles, s, su);
    go5("mxe", w->ty, md, nr, 1, 1, a, (int)w->ne[1] / 32, ntiles, md == 4 ? 128 : 64);
}
// The same in 32-row tiles, K whole (mxe32): a prompt's grouped experts, as Splash's m32 passes.
void mxe32(Ten *w, int md, uint64_t tiles, int ntiles, A a, Ten *s, Ten *su) {
    const int nr = mxe_args(w, &a, tiles, s, su);
    go5("mxe32", w->ty, md, nr, 1, 1, a, (int)w->ne[1] / (md == 4 ? 32 : 64), ntiles, 64);
}
// Splash's matrix split law (runtime/ops/KernelSelection.cpp matrixSplits): K splits while the grid's weight bytes in
// flight (each threadgroup's 256 lanes, four columns of a 32-value group each) are under the memory latency's worth,
// 600 ns at about 600 GB/s, each split at least 512 inputs, at most 8.
void mx(Ten *w, int md, int T, uint64_t tiles, int ntiles, A a) {
    const int K = (int)w->ne[0], N = (int)w->ne[1], NO = md == 2 ? N / 4 : N, ct = (NO + 31) / 32, np = md == 4 ? 2 : 1;
    // MD 2 past 16 rows: a threadgroup row (grid y) a group of 16 rows, one fragment each (Splash's gguf_matrix_u_m16)
    const int rg = md == 2 && !tiles && T > 16 ? (T + 15) / 16 : 1;
    const int fr = T > 16 && rg == 1 ? (T + 15) / 16 : 1; // fragments of 16 rows: past one, x in half (i10), one plane, no tiles
    if (fr > 1 && (!a.i[10] || md == 2 || md == 4 || tiles || fr > 4)) { fprintf(stderr, "lisa: mx of %d rows: md %d\n", T, md); exit(1); }
    const long bits16 = (long)rowb(w) * 8 * 16 / K, inflight = 64 * bits16, need = 600000000000l / 1000000 * 600 / 1000;
    int S = 1;
    while (!tiles && md != 2 && S < 8 && (long)ct * S * inflight < need && K / (2 * S) >= 512 && (K / 32) % (2 * S) == 0 && (long)2 * S * np * 16 * fr * NO * 4 <= MX_PART && ct <= MX_CNT) S *= 2;
    const int slot = mxslot++ % MX_SLOTS;
    a.p[0] = w->img; a.p[5] = tiles; a.p[7] = mxpart + (uint64_t)slot * MX_PART; a.p[8] = mxcnt + (uint64_t)slot * MX_CNT * 4;
    a.i[0] = K; a.i[1] = N; a.i[3] = T; a.i[4] = w->irp; a.i[5] = S;
    pbytes = (long)rowb(w) * N * (md == 4 ? 2 : 1);
    // Splash's tile rule: the column tile at 2 rows or fewer, the matrix tile from 3 (TT: see mx)
    const int col = !tiles && T <= 2 && !mxonly(); // any epilogue
    go5("mx", w->ty, md, fr, col ? (a.i[10] ? 3 : 4) : a.i[10] ? 2 : 1, 8, a, ct * S, tiles ? ntiles : rg, 256);
}
// Projections of one input in one dispatch (Splash's gguf_matrix_fused): the column tiles of n weights of one format
// and K in order, each segment's sums stored to its own y. 0 (nothing encoded) where they do not all take mx.
int mxf(int site, int n, Ten **w, const uint64_t *y, const int *ys, int T, uint64_t xh, int K) {
    static int off = -1; if (off < 0) off = getenv("LISA_NOFUSE") != NULL;
    if (off || n < 1 || n > MXF_SEGS || site < 0 || site >= MXF_SITES || (T > 16 && !short_rows(T))) return 0;
    int cols = 0;
    for (int s = 0; s < n; s++)
        if (!mx_ok(w[s]) || w[s]->ty != w[0]->ty || w[s]->ne[0] != K || w[s]->ne[1] % 32 || (w[s]->ne[2] > 1)) return 0;
    uint64_t *tb = (uint64_t *)host(mxftab) + (size_t)site * MXF_SEGS * 6;
    for (int s = 0; s < n; s++) {
        const uint64_t e[6] = {w[s]->img, y[s], (uint64_t)w[s]->ne[1], (uint64_t)ys[s], (uint64_t)w[s]->irp, (uint64_t)(cols / 32)};
        memcpy(tb + 6 * s, e, sizeof e);
        cols += (int)w[s]->ne[1];
    }
    Ten all = *w[0]; // the dispatch's shape: K by every segment's columns (rowb is K's)
    all.ne[1] = cols;
    mx(&all, 0, T, 0, 0, (A){.p[1] = xh, .p[2] = y[0], .p[3] = mxftab + (uint64_t)site * MXF_SEGS * 6 * 8, .i[6] = K, .i[7] = ys[0], .i[9] = n, .i[10] = 1});
    return 1;
}
// Prompt path: Y = X W^T on the matrix units; tiles != 0 selects grouped experts (tiles of MM_ROWS rows).
// A Q8_0 projection on the int8 matrix units; md 0 stores y, 2 mixes a hyper-connection up projection's four streams
// with the normed streams aux into y (q8mix planes). 0 when the weight does not take that path.
static int q8off(void) { static int off = -1; if (off < 0) off = getenv("LISA_NOQ8") != NULL; return off; }
int short_rows(int T) {
    static int off = -1;
    if (off < 0) off = getenv("LISA_NOSHORT") != NULL;
    return !off && T > 16 && T <= HX_ROWS;
}
int mx_short(Ten *w, int T) { return short_rows(T) && w->ne[0] <= HX_K && mx_ok(w); }
int q8_take(Ten *w, int T, uint64_t *codes, uint64_t *scales) {
    if (!w->q8 || q8off() || mx_short(w, T)) return 0;
    *codes = qa; *scales = qs; return 1;
}
void q8_have(uint64_t x, int T, int K) { qa_src = x; qa_rows = T; qa_k = K; }
static int mmq8(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys, int md, uint64_t aux, uint64_t aux2, uint64_t aux3) {
    int K = (int)w->ne[0], N = (int)w->ne[1];
    if (!w->q8 || q8off() || (md == 2 && !w->q8mix) || mx_short(w, T)) return 0;
    {
        if (!w->q8ok) { go5("q8pack", 0, 0, 1, 1, 1, (A){.p = {ga(w), w->q8}, .i = {K, N, rowb(w), w->q8mix}}, N, 1, 128); w->q8ok = 1; }
        if (qa_src != x || qa_rows != T || qa_k != K) { // int8 copy of the input, shared by the projections that read it
            go5("q8act", 0, 0, 1, 1, 1, (A){.p = {x, qa, qs}, .i = {K, xs, T}}, T, 1, 256);
            qa_src = x; qa_rows = T; qa_k = K;
        }
        if (y == qa_src) qa_src = 0;
        pbytes = (long)rowb(w) * N;
        go5("mmq8", 0, 0, 1, 1, 1, (A){.p = {w->q8, qa, y, qs, aux, aux2, aux3}, .i = {K, N, rowb(w), T, [7] = ys, [8] = md}}, 16, ((T + 31) / 32 * ((N + 63) / 64) + 15) / 16, 64);
        return 1;
    }
}
// Routed experts' gate and up in one pass over half precision rows, storing silu(gate) up in half precision, where
// gu_ok: the two weights share format and shape (LISA_NOGU turns it off). mm_h: a grouped projection of half precision rows.
int gu_ok(Ten *g, Ten *u) {
    static int off = -1;
    if (off < 0) off = getenv("LISA_NOGU") != NULL;
    return !off && g->ty == u->ty && g->ne[0] == u->ne[0] && g->ne[1] == u->ne[1] && rowb(g) == rowb(u);
}
void mm_gu(Ten *g, Ten *u, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t tiles, int ntiles) {
    int K = (int)g->ne[0], N = (int)g->ne[1];
    A a = {.p = {ga(g), x, y, ga(u), [5] = tiles}, .i = {K, N, rowb(g), T, rowb(g) * N, [6] = xs, [7] = ys}};
    pbytes = 2L * rowb(g) * N;
    go5("mm64gu", g->ty, 0, 1, 1, 1, a, ntiles, (N + 31) / 32, 128);
}
void mm_h(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t tiles, int ntiles) {
    int K = (int)w->ne[0], N = (int)w->ne[1];
    A a = {.p = {ga(w), x, y, [5] = tiles}, .i = {K, N, rowb(w), T, rowb(w) * N, [6] = xs, [7] = ys}};
    pbytes = (long)rowb(w) * N;
    go5("mm64h", w->ty, 0, 1, 1, 1, a, ntiles, (N + 63) / 64, 128);
}
int mm_mix(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t xn, uint64_t rinv, uint64_t nw) { return mmq8(w, T, x, xs, y, ys, 2, xn, rinv, nw); }
int mm_b16(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys) { return mmq8(w, T, x, xs, y, ys, 4, 0, 0, 0); }
int mix_ok(Ten *w, int T) { return w->q8 && w->q8mix && !q8off() && !mx_short(w, T); }
int mm_add4(Ten *w, int T, uint64_t x, int xs, uint64_t res, uint64_t gates) { return mmq8(w, T, x, xs, res, 4 * (int)w->ne[1], 3, gates, 0, 0); }
void mm(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t tiles, int ntiles) {
    int K = (int)w->ne[0], N = (int)w->ne[1];
    if (!tiles && mmq8(w, T, x, xs, y, ys, 0, 0, 0, 0)) return;
    if (!tiles && mx_short(w, T)) { // x in half once for the projections that read it, then the matrix tile
        const int fr = (T + 15) / 16;
        if (hx_src != x || hx_rows != T || hx_k != K || hx_xs != xs) {
            go5("tohalf", 0, 0, 1, 1, 1, (A){.p = {x, hx}, .i = {K, xs, T}}, 16 * fr, 1, 256);
            hx_src = x; hx_rows = T; hx_k = K; hx_xs = xs;
        }
        if (y < hx_src + (uint64_t)T * xs * 4 && hx_src < y + (uint64_t)T * ys * 4) hx_src = 0; // y overwrites the source
        mx(w, 0, T, 0, 0, (A){.p[1] = hx, .p[2] = y, .i[6] = K, .i[7] = ys, .i[10] = 1});
        return;
    }
    A a = {.p = {ga(w), x, y, [5] = tiles}, .i = {K, N, rowb(w), T, rowb(w) * N, [6] = xs, [7] = ys}};
    pbytes = (long)rowb(w) * N;
    go5(tiles ? "mm64" : "mm128", w->ty, 0, 1, 1, 1, a, tiles ? ntiles : (T + 127) / 128, (N + 63) / 64, 128);
}
// y = W x for T rows: matrix-vector kernels up to 8 rows, matrix units beyond
void lin(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys) {
    if (T <= 16 && mx_ok(w)) mx(w, 0, T, 0, 0, (A){.p[1] = x, .p[2] = y, .i[6] = xs, .i[7] = ys});
    else if (T > 16) mm(w, T, x, xs, y, ys, 0, 0);
    else for (int t = 0; t < T; t += 8) { // a matvec holds 8 rows
        const int n = T - t < 8 ? T - t : 8;
        mv(w, 0, n, 1, (A){.p[1] = x + (uint64_t)t * xs * 4, .p[2] = y + (uint64_t)t * ys * 4, .i[6] = xs, .i[7] = ys});
    }
}
void chk(const char *nm, uint64_t a, int n) {
    if (!dbg) return;
    gpu_wait(gpu_submit());
    double s = 0; float *p = host(a); for (int i = 0; i < n; i++) s += p[i];
    fprintf(stderr, "%-12s %14.6f  %10.6f %10.6f\n", nm, s, p[0], p[n - 1]);
    gpu_begin();
}
