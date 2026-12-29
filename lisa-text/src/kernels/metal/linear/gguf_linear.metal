// GGUF quantized GEMMs (K-quants, i-quants, Q8_0) for Apple9 and Apple10.
// Modified for lisa: trimmed to the kernels lisa dispatches (see NOTICE).
// Decode weights with FP32 group coefficients, then round once to the half tile,
// matching llama.cpp Metal dequantize.h / mul_mm.metal (MIT notice in THIRD_PARTY_NOTICES). Keep activations BF16.
// Weight planes and meta in the MDGG0001 layout (kernels/abi/QuantFormat.h), decoded by kernels/common/quant_formats.h.
// Activations bf16 [rows][K]; weights staged as fp16 in threadgroup memory; fp32 accumulation; bf16 output.
// Keep the source order of float operations, which Metal's default fast math lets the compiler reassociate. Set
// before the includes, so it also holds for the shared format and reduction code compiled here.
#include "kernels/metal/common/source_order.h"
#include "kernels/metal/common/gguf_segments.h"
#include "kernels/metal/common/gguf_staged_tile.h"

// ---------------- prefill tiles: a shared B stage (TileN x KS, all threads dequantize), each simdgroup owns RowsPerSG
// rows. `rows` counts the chunk's rows from the tile's first: simdgroups past them (the last tile of a chunk that is
// not a multiple of the tile) skip their matmuls and stores, so a chunk costs its rows rounded up to RowsPerSG rather
// than to the tile (a 33-row chunk: 1.7x faster than a 128-row tile). Full tiles run this loop too; a branch-free copy
// for them is no faster.
// gguf_prefill_sums hands store(row, column, sum) each sum of the simdgroups' rows, padding rows past `rows` in a
// simdgroup that owns some among them, the row from the tile's first and the column from output_origin's tile's
// first of the segment; gguf_prefill_tile stores them into bf16 rows through the GGUF epilogue.
template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, class Store>
inline void gguf_prefill_sums(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                              uint input_size, uint output_origin, uint rows, threadgroup half *stage,
                              threadgroup half2 *tl, uint simd_lane, uint simd_group, Store store) {
  const bool owns_rows = simd_group * RowsPerSG < rows;   // uniform per simdgroup
  device bfloat *rows_input = input + ulong(simd_group) * RowsPerSG * input_size;
  auto acc = staged_accumulator<RowsPerSG, TileN, KS>(rows_input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_steps<F, RowsPerSG, TileN, KS, Simdgroups * 32>(rows_input, w0, w1, meta, input_size, output_origin, stage, tl,
                                                              simd_group * 32 + simd_lane, 0, input_size / KS, 0, owns_rows,
                                                              acc);
  if (!owns_rows) return;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto index = acc.get_multidimensional_index(i);
    store(simd_group * RowsPerSG + index[1], output_origin + index[0], acc[i]);
  }
}
template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, GgufEpilogue Ep = EpNone>
inline void gguf_prefill_tile(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, device bfloat *output,
                    uint input_size, uint output_origin, uint rows, threadgroup half *stage, threadgroup half2 *tl,
                    uint simd_lane, uint simd_group, uint out_stride, uint out_offset, device bfloat *aux = nullptr) {
  gguf_prefill_sums<F, RowsPerSG, Simdgroups, TileN, KS>(input, w0, w1, meta, input_size, output_origin, rows, stage, tl,
                                                         simd_lane, simd_group, [&](uint row, uint column, float v) {
    const ulong o = ulong(row) * out_stride + out_offset + column;
    output[o] = gguf_epilogue<Ep>(v, aux, o);
  });
}

// A hyper-connection mix's up projection with the mix as its epilogue (ops::LinearEpilogue::HyperMix) on a prefill
// tile of rows: the tile's GGUF_TILE_COLUMNS columns are kMixColumns hidden columns from column0 of each stream, s *
// hidden + column0 on (gguf_staged_group_steps), summed as gguf_prefill_tile sums any column tile. Each sum, rounded
// to the bf16 gate the plain tile would store, goes to the stage once every simdgroup has run its last matmul, and
// the threadgroup folds each row's and hidden column's gates with the normalized streams [rows][width] in stream order
// as hyper_connection_mix does (hyper_mix_accum), into `output` [rows][hidden]: no gate rows in memory.
constant constexpr ushort kMixColumns = GGUF_TILE_COLUMNS / HYPER_CONNECTION_MAXIMUM_STREAMS;
template <class F>
inline void gguf_prefill_hyper_mix(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                   device const bfloat *normalized, device bfloat *output, uint input_size,
                                   uint width, uint column0, uint rows, threadgroup half *stage,
                                   threadgroup half2 *tl, uint simd_lane, uint simd_group) {
  constexpr ushort RowsPerSG = GGUF_PREFILL_SIMDGROUP_ROWS, TileN = GGUF_TILE_COLUMNS, KS = GGUF_PREFILL_STEP;
  constexpr uint Threads = GGUF_PREFILL_THREADS, TileRows = GGUF_PREFILL_ROWS;
  static_assert(TileRows * TileN <= 2 * TileN * KS, "a tile's gates fit in its stages");
  const uint hidden = width / HYPER_CONNECTION_MAXIMUM_STREAMS, thread_index = simd_group * 32 + simd_lane;
  const bool owns_rows = simd_group * RowsPerSG < rows;   // uniform per simdgroup
  device bfloat *rows_input = input + ulong(simd_group) * RowsPerSG * input_size;
  auto acc = staged_accumulator<RowsPerSG, TileN, KS>(rows_input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_group_steps<F, RowsPerSG, TileN, KS, Threads, kMixColumns>(rows_input, w0, w1, meta, input_size,
                                                                         column0, stage, tl, thread_index, 0,
                                                                         input_size / KS, 0, owns_rows, acc, hidden);
  threadgroup bfloat *gates = reinterpret_cast<threadgroup bfloat *>(stage);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (owns_rows)
    gguf_elements(acc, [&](uint row, uint column, float v) {
      gates[(simd_group * RowsPerSG + row) * TileN + column] = bfloat(v);
    });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index; i < min(rows, TileRows) * kMixColumns; i += Threads) {
    const uint row = i / kMixColumns, column = i % kMixColumns;
    device const bfloat *streams = normalized + ulong(row) * width + column0 + column;
    float sum = 0.0f;
    for (uint s = 0; s < HYPER_CONNECTION_MAXIMUM_STREAMS; ++s)
      sum = hyper_mix_accum(sum, float(streams[s * hidden]), float(gates[row * TileN + s * kMixColumns + column]));
    output[ulong(row) * hidden + column0 + column] = hyper_mix_finish(sum);
  }
}

// The two stages of a prefill tile.
constant constexpr uint kPrefillStages = 2 * GGUF_TILE_COLUMNS * GGUF_PREFILL_STEP;

// The prefill kernels: grid (GGUF_PREFILL_ROWS-row tiles of the chunk, column tiles), four simdgroups.
#define GGUF_PREFILL_THREAD                                                                                        \
  uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                      \
      uint simd_group [[simdgroup_index_in_threadgroup]]
#define GGUF_PREFILL_TABLES(F)                                                                                     \
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                     \
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_PREFILL_THREADS);                                      \
  threadgroup half stage[kPrefillStages]
// The plain kernel takes up to three segments of its format (GgufPrefillSegmentsParams), so the segments of a fused
// projection that share a format run as one dispatch, grid.y over their column tiles in segment order.
#define GGUF_PREFILL(F, f)                                                                                         \
  kernel void gguf_prefill_##f##_a(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                            \
                                   device bfloat *output [[buffer(10)]],                                          \
                                   constant GgufPrefillSegmentsParams &p [[buffer(11)]], GGUF_PREFILL_THREAD) {    \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP>(input + ulong(first) * p.input_size, w0, w1, meta,                        \
                                         output + ulong(first) * p.out_stride, p.input_size,                       \
                                         local * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane, simd_group,        \
                                         p.out_stride, p.offset[s]);                                               \
  }
// The plain kernel on the narrow tile (GGUF_PREFILL_NARROW_COLUMNS columns, GGUF_PREFILL_NARROW_STEP-input steps), for
// a dispatch whose 64-column grid leaves cores idle (ops::prefillColumns): grid (row tiles, its narrow column tiles).
#define GGUF_PREFILL_NARROW(F, f)                                                                                  \
  kernel void gguf_prefill_##f##_a_n32(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                       \
                                       device bfloat *output [[buffer(10)]],                                      \
                                       constant GgufPrefillSegmentsParams &p [[buffer(11)]], GGUF_PREFILL_THREAD) { \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_PREFILL_NARROW_COLUMNS);                                                 \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_PREFILL_NARROW_COLUMNS,       \
                      GGUF_PREFILL_NARROW_STEP>(input + ulong(first) * p.input_size, w0, w1, meta,                 \
                                                output + ulong(first) * p.out_stride, p.input_size,                \
                                                local * GGUF_PREFILL_NARROW_COLUMNS, rows, stage, tl, simd_lane,   \
                                                simd_group, p.out_stride, p.offset[s]);                            \
  }
static_assert(GGUF_PREFILL_NARROW_COLUMNS * GGUF_PREFILL_NARROW_STEP == GGUF_TILE_COLUMNS * GGUF_PREFILL_STEP,
              "the narrow prefill tile's stage holds the prefill tile's bytes");
#define GGUF_PREFILL_FORMAT(F, f) GGUF_PREFILL(F, f) GGUF_PREFILL_NARROW(F, f)
// One format alone when the compile defines LISA_FMT_F (its format type) and LISA_FMT_f (its kernel name token), so
// the host can build the prefill kernels of the formats a model holds; none when it defines LISA_FMT_NONE (gguf_prefill_u
// alone); every format otherwise. The indirection expands the definitions before GGUF_PREFILL_FORMAT pastes them.
#define GGUF_PREFILL_ONE(F, f) GGUF_PREFILL_FORMAT(F, f)
#if defined(LISA_FMT_NONE)
#elif defined(LISA_FMT_F)
GGUF_PREFILL_ONE(LISA_FMT_F, LISA_FMT_f)
#else
QUANT_FORMATS(GGUF_PREFILL_FORMAT)
#endif
#undef GGUF_PREFILL_ONE
#undef GGUF_PREFILL_FORMAT
#undef GGUF_PREFILL_NARROW
#undef GGUF_PREFILL

// A hyper-connection mix's up projection and mix (gguf_prefill_hyper_mix): grid (GGUF_PREFILL_ROWS-row tiles of the
// chunk, hidden / kMixColumns), the plain tile's threads, in the format its tensor holds at run time (fused_formats),
// as the column and matrix tiles' instances. Bindings: the low rows, the planes, the mix rows, the normalized streams;
// p.out_stride is the projection's width, the streams'.
kernel void gguf_prefill_u(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                           device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                           device bfloat *output [[buffer(4)]], device const bfloat *normalized [[buffer(5)]],
                           constant GgufColumnParams &p [[buffer(6)]], GGUF_PREFILL_THREAD) {
  threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup half stage[kPrefillStages];
  const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_PREFILL_THREADS);
    gguf_prefill_hyper_mix<F>(input + ulong(first) * p.input_size, w0, w1, meta,
                              normalized + ulong(first) * p.out_stride,
                              output + ulong(first) * (p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS), p.input_size,
                              p.out_stride, group.y * kMixColumns, rows, stage, tl, simd_lane, simd_group);
  });
}
#undef GGUF_PREFILL_TABLES
#undef GGUF_PREFILL_THREAD
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
