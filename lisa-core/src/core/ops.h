// lisa-core: dispatch helpers over the GPU backend: scratch allocation, row tables, projections.
#pragma once
#include "../gguf/gguf.h"
#include "gpu.h"

extern int dbg;                   // --debug: checksums after named stages
extern int rows_max;              // highest position in the current row table
extern long pbytes;               // weight bytes of the next dispatch, for the profile
extern uint64_t sess_stride;      // bytes between two sessions' buffers
#define host gpu_host
uint64_t alloc(size_t n);         // scratch bytes, 256-byte aligned
uint64_t ga(Ten *t);              // device address of a tensor's data
int rowb(Ten *t);                 // bytes per row of a tensor
// The row table of the next dispatches: row t is (session s[t], position p[t]).
void rows(int T, const int *s, const int *p);
void rows_seq(int T, int s, int pos); // T consecutive positions of one session
// A verify tree of T <= 16 rows of session s from position base (row 0 the anchor): each row's depth and, per row, the
// row of its ancestor at each depth (its own at its depth); rows in preorder, so an ancestor comes first.
// A row table a kernel fills (its rows' device address; the header 512 bytes before), as the current one; positions
// up to maxpos.
uint64_t rows_gpu(int maxpos);
void rows_use(uint64_t rt, int maxpos); // a row table rows_gpu gave, current again
void go5(const char *fn, int ty, int md, int nr, int tt, int sk, A a, int gx, int gy, int th);
#define RUN(fn, ty, gx, gy, th, ...) go5(fn, ty, 0, 1, 1, 1, (A){__VA_ARGS__}, gx, gy, th)
#define EPI(md, n, ...) go5("epi", 0, md, 1, 1, 1, (A){.p = {__VA_ARGS__}, .i = {n}}, ((n) + 255) / 256, 1, 256)
void mv(Ten *w, int md, int tt, int slots, A a);
enum { MM_ROWS = 64 }; // rows of a grouped expert tile (mm64): fewer passes over an expert's weights than 32, less padding than 128
void mm(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t tiles, int ntiles);
void lin(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys);
// Up to 16 rows on the matrix units from the weight's image, each row's sums independent of the row count (mx in
// linear.metal); md as mv's, W2 (a.p[4], md 4) an image too.
// Splash's GGUF image of a weight (bytes, 0 when its format or shape has none), and building it (after ops_init).
size_t img_bytes(Ten *w);
void img_make(Ten *w);
int mx_ok(Ten *w); // w has an image
// A decode step's routed experts in tiles of up to 16 rows (tiles as mx's): md 4 gate and up (a.p[4]: up's image), or 0.
void mxe(Ten *w, int md, uint64_t tiles, int ntiles, A a, Ten *s, Ten *su);
void mxe32(Ten *w, int md, uint64_t tiles, int ntiles, A a, Ten *s, Ten *su);
void mx(Ten *w, int md, int T, uint64_t tiles, int ntiles, A a);
// Up to 4 projections of one input x (half, stride K) in one dispatch, as Splash's fused segments: weight s to y[s]
// (stride ys[s]); site a call site's own number (its table, below 256). 0 (nothing encoded) where they do not all take mx.
int mxf(int site, int n, Ten **w, const uint64_t *y, const int *ys, int T, uint64_t xh, int K);
// A hyper-connection up projection and its mix of the streams in one pass, where the weight allows (Ten.q8mix); else 0.
// A producer that writes the int8 copy of a projection's input itself (as q8act would: codes [rows][K], scales
// [K / 32][rows]): q8_take gives the buffers when weight w takes the int8 path (else 0), q8_have marks them as holding
// input x of T rows and K values, after the producer is encoded.
int q8_take(Ten *w, int T, uint64_t *codes, uint64_t *scales);
void q8_have(uint64_t x, int T, int K);
int gu_ok(Ten *g, Ten *u);
void mm_gu(Ten *g, Ten *u, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t tiles, int ntiles);
void mm_h(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t tiles, int ntiles);
// With rinv, xn is the streams before their norm: the store norms them itself (xn rinv[row * 4 + s] nw[s][c]).
int mm_mix(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys, uint64_t xn, uint64_t rinv, uint64_t nw);
int mix_ok(Ten *w, int T); // whether mm_mix runs for w at T rows
// A short prompt (17 to 64 rows; LISA_NOSHORT=1 off): mm runs w on the matrix tile in fragments of 16 rows, as Splash's
// gguf_matrix _m32, _m48, _m64, rather than on the int8 or half precision prompt tiles, which read the weights at a fraction
// of their rate at so few rows
int short_rows(int T); // T rows are a short prompt's
int mx_short(Ten *w, int T); // and w takes the matrix tile at T rows
// A projection added into the four streams res with the gates (row stride 260) sig-scaled, twice, in one pass; else 0.
int mm_add4(Ten *w, int T, uint64_t x, int xs, uint64_t res, uint64_t gates);
// y = W x in bf16 on the int8 path (0 where w does not take it: nothing written)
int mm_b16(Ten *w, int T, uint64_t x, int xs, uint64_t y, int ys);
void chk(const char *nm, uint64_t a, int n);
void ops_init(uint64_t scratch, int max_rows); // after gpu_init
