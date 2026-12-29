// lisa-core: dispatch helpers over the GPU backend: scratch allocation, row tables, projections.
#pragma once
#include "../gguf/gguf.h"
#include "checks.h"
#include "gpu.h"

#define host gpu_host
// Scratch bytes, 256-byte aligned: device addresses from alloc_base's on. Before the scratch exists the same calls count
// what it must hold (alloc_base(0), then alloc_used).
void alloc_base(uint64_t base);
uint64_t alloc(size_t n);
size_t alloc_used(void);

const void *data(const Ten *t);   // host view of a tensor's data
uint64_t ga(const Ten *t);        // its device address
int rowb(const Ten *t);           // its bytes a row

// A kernel's key (gpu_run) by printf, in one buffer: good until the next call.
const char *key(const char *fmt, ...);
// Run lisa's kernel fn, which reaches its buffers by device address, on gx x gy groups of th threads: RUN takes the
// arguments' fields. The session stride and the current row table are always passed.
typedef struct { uint64_t p[12]; int32_t i[12]; float f[4]; } A;
void run(const char *key, A a, Grid g);
#define RUN(key, gx, gy, th, ...) run(key, (A){__VA_ARGS__}, (Grid){gx, gy, 1, th})
// Run one of Splash's kernels, which bind their buffers: the key, the grid, the parameters (an lvalue), the buffers.
#define SP(key, grid, par, ...) gpu_run(key, (const uint64_t[]){__VA_ARGS__}, sizeof((const uint64_t[]){__VA_ARGS__}) / 8, &(par), sizeof(par), grid)
#define GRID(...) ((Grid){__VA_ARGS__})
extern uint64_t sess_stride;      // bytes between two sessions' buffers

// The row table of the next dispatches: row t is (session s[t], position p[t]). Tables rotate through 64 slots. Before
// the rows, a header of ROWS_HDR bytes (TON in prelude.h): the rows' ancestors at ROWS_ANC, the lanes (SplashLaneRows)
// at ROWS_LANE, the tree rows (SplashTreeRow) at ROWS_TREE, for a decode step's 128 rows.
enum { ROWS_HDR = 4096, ROWS_ANC = 16, ROWS_LANE = 2080, ROWS_TREE = 3072 };
extern uint64_t row_table;        // the current table's device address
uint64_t rows_next(void);         // a fresh table, as the current one, for the host or a kernel to fill
void rows(int T, const int *s, const int *p);
void rows_seq(int T, int s, int pos); // T consecutive positions of one session

// Splash's GGUF image of a weight (its bytes: 0 when its format or shape has none), built on the GPU at w->img.
size_t img_bytes(const Ten *w);
void img_make(Ten *w);
void img_planes(const Ten *w, uint64_t pl[3]); // its planes: w0, w1 (meta where the format has none), meta
unsigned fmt_id(const Ten *w);                 // its format's id in Splash's kernels
int fmt_set(unsigned *f, int n);               // formats as a pass's constants: each once, ascending, the last repeated
// Splash's projections of the bf16 rows x: one weight's (kind: ops.c) into y's rows of `stride` at column off, or up to
// three weights' fused into y's bf16 rows, segment s at column off[s].
void proj(char kind, const Ten *w, int T, uint64_t x, uint64_t y, uint64_t aux, int stride, int off);
void proj_fused(int n, Ten *const *w, int T, uint64_t x, uint64_t y, int stride, const int *off);
void split_buffers(uint64_t b[2]); // the splits' partials and counters, for a kernel that runs a projection among others
extern int decoding;           // the projections are a decode step's: past 64 rows two row groups of the matrix tile, never the prefill tile
void ops_init(int max_rows, size_t partials); // in the scratch: the row tables, and the splits' partials (at least this many floats)
