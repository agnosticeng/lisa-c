// lisa's, for AMD cards (HSA): the column tile's sums (kernels/common/gguf_column_tile.h) on the cards' dot product of two
// pairs of bf16 values into an fp32 sum. The instructions of a weight bound a decode step on a RX 9070 XT, not the memory: a
// group of 32 took some 500 decoded to halves, widened and multiplied one by one, a quarter of that here.
#pragma once
#include "kernels/amd/common/quant_formats.h"

inline float dot2(uint a, uint b, float sum) { return __builtin_amdgcn_fdot2_f32_bf16(bits_as<short2>(a), bits_as<short2>(b), sum, false); }

// A small integer's bf16, and a grid's words as four of them.
constexpr uint bf16_of(uint n) {
  uint e = 0;
  while (n >> (e + 1)) ++e;
  return n ? (127 + e) << 7 | ((n << (7 - e)) & 0x7F) : 0;
}
template <uint Words> struct GridPairs { uint2 at[Words]; };
template <uint Words, class Entry, uint Entries> constexpr GridPairs<Words> grid_pairs(const __constant Entry (&grid)[Entries]) {
  GridPairs<Words> r{};
  for (uint i = 0; i < Words; ++i) {
    const uint w = sizeof(Entry) == 4 ? uint(grid[i]) : uint(ulong(grid[i / 2]) >> (32 * (i % 2)));
    r.at[i].x = bf16_of(w & 0xFF) | bf16_of((w >> 8) & 0xFF) << 16;
    r.at[i].y = bf16_of((w >> 16) & 0xFF) | bf16_of(w >> 24) << 16;
  }
  return r;
}
template <uint Format> struct GridOf;
#define GRID_OF(F, grid, words)                                             \
  constexpr __constant GridPairs<words> grid##Pairs = grid_pairs<words>(grid); \
  template <> struct GridOf<F::Id> { static uint2 at(uint i) { return grid##Pairs.at[i]; } };
GRID_OF(FmtIQ3S, kIQ3SGrid, 512) GRID_OF(FmtIQ3XXS, kIQ3XXSGrid, 256) GRID_OF(FmtIQ2XXS, kIQ2XXSGrid, 512)
GRID_OF(FmtIQ2XS, kIQ2XSGrid, 1024) GRID_OF(FmtIQ2S, kIQ2SGrid, 2048)
#undef GRID_OF

// What a pair word's values lie above the codes: 128 + code is 0x4300 | code in bf16, up to 127.
template <class F> constexpr float pair_bias() { return F::Kind == QuantLinear ? 128.0f + float(F::Zero) : F::Kind == QuantInt8 ? 128.0f : 0.0f; }
// Chunk q's pairs 0 to 3, each two bf16 values.
template <class F> inline uint4 chunk_pairs(typename F::Chunk q, local const half2 *tl) {
  if constexpr (F::Kind == QuantLinear) return F::codes(q) | 0x43004300u;
  else if constexpr (F::Kind == QuantFloat16) return F::values(q);
  else if constexpr (F::Kind == QuantCodebook) { // the threadgroup's table (column_pair_table)
    local const uint *t = (local const uint *)tl; const uint b = F::indices(q);
    return make_uint4(t[b & 0xFF], t[(b >> 8) & 0xFF], t[(b >> 16) & 0xFF], t[b >> 24]);
  } else {
    const uint2 w = F::words(q), a = GridOf<F::Id>::at(w.x), b = GridOf<F::Id>::at(w.y); const uint s = F::signs(q), z = s | s << 15; // a pair's signs 16 bits apart
    return make_uint4(a.x | ((z << 15) & 0x80008000u), a.y | ((z << 13) & 0x80008000u), b.x | ((z << 11) & 0x80008000u), b.y | ((z << 9) & 0x80008000u));
  }
}
template <class F> inline bool column_pair_entries(local half2 *tl, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook)
    for (uint i = thread_index; i < kQuantPairTableEntries; i += threads)
      ((local uint *)tl)[i] = bits_as<uint>(make_bfloat2(bfloat(float(F::value(i & 15))), bfloat(float(F::value(i >> 4)))));
  return F::Kind == QuantCodebook;
}
// A group's products with its 32 inputs x, of two or one scales.
template <class F> inline float group_dot(typename F::Payload w, typename F::Meta m, ushort j, const __constant uint *x, local const half2 *tl) {
  constexpr bool Two = F::Group == 16;
  float lo = 0.0f, hi = 0.0f, xlo = 0.0f, xhi = 0.0f;
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(m, F::chunk(w, 0)); else k = F::coef(m, j);
  if constexpr (F::Kind == QuantInt8) {
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint2 v = F::values(F::chunk(w, c)) ^ 0x80808080u;
      const uint a = x[2 * c], b = x[2 * c + 1], d = x[8 + 2 * c], e = x[9 + 2 * c];
      lo += float(v.x & 0xFF) * bits_as<float>(a << 16); lo += float((v.x >> 8) & 0xFF) * bits_as<float>(a & 0xFFFF0000u);
      lo += float((v.x >> 16) & 0xFF) * bits_as<float>(b << 16); lo += float(v.x >> 24) * bits_as<float>(b & 0xFFFF0000u);
      lo += float(v.y & 0xFF) * bits_as<float>(d << 16); lo += float((v.y >> 8) & 0xFF) * bits_as<float>(d & 0xFFFF0000u);
      lo += float((v.y >> 16) & 0xFF) * bits_as<float>(e << 16); lo += float(v.y >> 24) * bits_as<float>(e & 0xFFFF0000u);
    }
  } else
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint4 v = chunk_pairs<F>(F::chunk(w, c), tl);
      lo = dot2(v.y, x[2 * c + 1], dot2(v.x, x[2 * c], lo));
      if constexpr (Two) hi = dot2(v.w, x[9 + 2 * c], dot2(v.z, x[8 + 2 * c], hi));
      else lo = dot2(v.w, x[9 + 2 * c], dot2(v.z, x[8 + 2 * c], lo));
    }
  if constexpr (F::Kind == QuantLinear || F::Kind == QuantInt8) { // the inputs' sums: the bias's and the offset's
#pragma unroll
    for (ushort i = 0; i < 8; ++i) xlo = dot2(0x3F803F80u, x[i], xlo);
#pragma unroll
    for (ushort i = 8; i < 16; ++i) if constexpr (Two) xhi = dot2(0x3F803F80u, x[i], xhi); else xlo = dot2(0x3F803F80u, x[i], xlo);
    lo -= pair_bias<F>() * xlo; hi -= pair_bias<F>() * xhi;
  }
  float r = k.s.x * lo;
  if constexpr (Two) r += k.s.y * hi;
  if constexpr (F::Kind == QuantLinear) { r += k.m.x * xlo; if constexpr (Two) r += k.m.y * xhi; }
  return r;
}
template <class F, ushort Rows, class RowAt>
inline void column_dot_rows(RowAt row_at, uint rows, uint input_size, global uchar *w0, global uchar *w1, global uchar *meta, uint column,
                            uint g_begin, uint g_end, local half2 *tl, __private float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  global uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  global uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  global uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  typename F::Payload next = F::load(tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g_begin) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta after = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint g = g_begin; g < g_end; ++g) {
    const typename F::Payload w = next;
    const typename F::Meta m = after;
    if (g + 1 < g_end) { // asked for while this group's products run
      next = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups) after = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      // one scalar load for the 32 lanes, whose inputs are the same
      sums[r] += group_dot<F>(w, m, ushort(g % F::MetaGroups), (const __constant uint *)(ulong)(row_at(r) + g * 32), tl);
    }
  }
}
