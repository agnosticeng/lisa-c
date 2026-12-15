// lisa-core: dispatch helpers over the GPU backend: scratch allocation, row tables, projections.
#pragma once
#include "../gguf/gguf.h"
#include "checks.h"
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
uint64_t rows_addr(void);         // the current row table (its header of ROWS_HDR bytes before it)
// A row table a kernel fills (its rows' device address), as the current one; positions up to maxpos.
uint64_t rows_gpu(int maxpos);
void rows_use(uint64_t rt, int maxpos); // a row table rows_gpu gave, current again
// Run lisa's kernel fn, specialized by the GGUF type ty, on gx * gy groups of th threads; RUN takes the arguments' fields.
void dispatch(const char *fn, int ty, A a, int gx, int gy, int th);
#define RUN(fn, ty, gx, gy, th, ...) dispatch(fn, ty, (A){__VA_ARGS__}, gx, gy, th)
// Splash's GGUF image of a weight (bytes, 0 when its format or shape has none), and building it (after ops_init).
size_t img_bytes(Ten *w);
void img_make(Ten *w);
// Splash's decode projections (ops.c): format id, planes of a weight image, one projection, fused segments
unsigned sp_fmt(int ty);
void sp_planes(Ten *w, uint64_t pl[3]);
void sp_proj(char kind, Ten *w, int T, uint64_t x, uint64_t y, uint64_t aux, int ostride, int ooff, int splits);
void sp_fused(int n, Ten **w, int T, uint64_t x, uint64_t y, int ostride, const int *off, int splits);
void sp_prefill(int n, Ten **w, int T, uint64_t x, uint64_t y, int ostride, const int *off);
void chk(const char *nm, uint64_t a, int n);
void ops_init(uint64_t scratch, int max_rows); // after gpu_init
void sp_part_reserve(size_t floats);
// The row table's header: ROWS_HDR bytes before the rows (see TON in prelude.h); the rows' ancestors at ROWS_ANC, the
// lanes (SplashLaneRows) at ROWS_LANE, the tree rows (SplashTreeRow) at ROWS_TREE, for a decode step's 128 rows.
enum { ROWS_HDR = 4096, ROWS_ANC = 16, ROWS_LANE = 2080, ROWS_TREE = 3072 };
extern int sp_step; // the projections are a decode step's: past 64 rows two row groups of the matrix tile, never the prefill tile
size_t alloc_used(void); // the scratch bytes allocated so far
