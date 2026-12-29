#pragma once
#include "kernels/amd/abi/Gguf.h"
#include "kernels/amd/common/gguf_staged.h"

#include "kernels/amd/common/opencl.h"

// The column tile of kernels/experts/moe_gguf.metal and kernels/linear/linear_gguf_column.metal: a GEMV of few rows
// in registers. Lane l of a simdgroup owns output column `column`, decodes its column's groups of 32 into registers
// (dequant32_chunks) and multiplies each weight into the fp32 sums of its rows: no stage, no barrier, Rows FMAs per
// weight. The staged tile runs a dequantize, barrier and matmul chain per 32-input step on padded 8-row MPP tiles,
// which bounds it at few rows, not DRAM, so the column tile runs the MoE expert tiles and the decode projections of at
// most GGUF_COLUMN_ROWS live rows (moe_column_tile, ops::LinearTile::GgufColumn). Includers set
// `#pragma clang fp reassociate(off)` first.

#include "kernels/amd/common/column_dot.h" // column_dot_rows and column_pair_entries
// The codebook formats' table of pairs as the column tile reads it (quant_pair_table).
template <class F> inline void column_pair_table(local half2 *tl, uint thread_index, uint threads) {
  if (column_pair_entries<F>(tl, thread_index, threads)) barrier(CLK_LOCAL_MEM_FENCE);
}
// The rows of the matrix x of rows of K inputs.
template <class F, ushort Rows>
inline void column_dot(global const bfloat *x, uint rows, uint input_size, global uchar *w0, global uchar *w1,
                       global uchar *meta, uint column, uint g_begin, uint g_end, local half2 *tl,
                       __private float (&sums)[Rows]) {
  column_dot_rows<F, Rows>([&](uint r) { return x + ulong(r) * input_size; }, rows, input_size, w0, w1, meta, column,
                           g_begin, g_end, tl, sums);
}

// column_dot in the run-time format `format` (uniform per threadgroup), for each format `formats` switches to, after
// its pair table, which every thread of the threadgroup fills.
template <ushort Rows, class Formats>
inline void column_dot_any(uint format, global const bfloat *x, uint rows, uint input_size, global uchar *w0,
                           global uchar *w1, global uchar *meta, uint column, uint g_begin, uint g_end,
                           local half2 *tl, uint thread_index, uint threads, __private float (&sums)[Rows],
                           Formats formats) {
  formats(format, [&](auto f) {
    typedef decltype(f) F;
    column_pair_table<F>(tl, thread_index, threads);
    column_dot<F, Rows>(x, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl, sums);
  });
}
