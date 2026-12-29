#pragma once
#include "kernels/amd/abi/QuantFormat.h"
#include "kernels/amd/abi/QuantTables.h"
#include "kernels/amd/common/opencl.h"
// Modified for lisa: trimmed to the kernels lisa dispatches (see NOTICE).

// Per-format decoding of one (row, group of 32) of the MDGG0001 image, shared
// by the GEMM kernels, to the values of llama.cpp's dequantize.h (MIT notice
// in THIRD_PARTY_NOTICES). A group is read by chunk (kernels/abi/QuantFormat.h):
// chunk c holds pairs p = 0..3; pairs 0, 1 are elements 4c..4c+3 of the first
// 16-group and pairs 2, 3 are elements 16+4c..16+4c+3 of the second. A format
// has its id, its sizes P0, P1, MetaBytes and MetaGroups from kQuantFormats,
// its code offset Zero (0 but for the linear formats with a zero point), the
// Group of elements one coefficient covers (32, 16 when the halves of a group
// have their own, or every group of a meta unit when they share one: MLX
// affine's 64, BF16's 256) and
//   load(plane0, plane1) -> Payload, loadMeta(meta) -> Meta
//   chunk(Payload, c) -> Chunk
//   loadChunk(plane0, plane1, c) -> Chunk, the same chunk read on its own
//   coef(Meta, j) -> QuantCoef of group j of the meta unit
//     (ScaleInChunk: coef(Meta, Chunk), the group's scale is in every chunk
//     of it rather than in the meta unit)
// and one element accessor, by Kind:
//   QuantLinear    codes(Chunk) -> uint4, pair p in component p with e0 at
//                  bit 0 and e1 at bit 16; value = s * (code - Zero) + m
//   QuantCodebook  indices(Chunk) -> uint, byte p indexes pair p in the
//                  format's pair table (quant_pair_table, of its value(i));
//                  value = s * table value
//   QuantInt8      values(Chunk) -> uint2, the int8 values of pairs 0, 1 (x)
//                  and 2, 3 (y); value = s * int8
//   (both with Scale, the narrowest type that holds s exactly)
//   QuantFloat16   values(Chunk) -> uint4, pair p in component p with e0 at
//                  bits 0..15 and e1 at 16..31, each of the format's 16-bit
//                  Value type (bfloat); value = s * the Value
//   QuantGrid      grid(Chunk) -> uint2, the magnitudes of pairs 0, 1 (x) and 2, 3 (y), a byte each; signs(Chunk) ->
//                  uint, element i of pair p negated by bit 2p + i; value = s * signed magnitude
// QuantFloat8 names a kind of formats lisa does not keep; the
// shared decode (kernels/common/gguf_staged.h) still names them.
enum QuantKind : ushort { QuantLinear, QuantCodebook, QuantInt8, QuantGrid, QuantFloat8, QuantFloat16 };

// The E4M3 bytes at bits 0..7 and 16..23 of `pair` (sign, four exponent bits of bias 7, three mantissa bits) as
// halves 2^-8 times their values, exactly: the byte's seven magnitude bits placed so that its exponent field is
// the low four of the half's, its subnormals the half's, as MLX's fp8.h also converts them. The NaN encodings
// (0x7F, 0xFF) come out finite; no weight or scale holds one.
inline half2 quant_e4m3_pair(uint pair) { return bits_as<half2>(((pair & 0x007F007Fu) << 7) | ((pair & 0x00800080u) << 8)); }
// The four E4M3 bytes of a word, in byte order, as quant_e4m3_pair's halves.
inline half4 quant_e4m3_word(uint word) {
  const half2 even = quant_e4m3_pair(word & 0x00FF00FFu), odd = quant_e4m3_pair((word >> 8) & 0x00FF00FFu);
  return make_half4(even.x, odd.x, even.y, odd.y);
}
// s.x scales and m.x offsets pairs 0, 1, s.y and m.y pairs 2, 3 (equal where
// one coefficient covers 32 elements or more: the register tile then reads the
// x halves alone).
struct QuantCoef {
  float2 s;
  float2 m = make_float2(0.0f);
};

// The id, sizes and traits of format F of kind K with code offset Z, whose
// coefficients cover G elements (32 * MetaGroups where the groups of a meta
// unit share one) and, with InChunk, whose scales are in every chunk of a
// group.
#define QUANT_FORMAT(F, K, Z, G, InChunk)                                                                        \
  enum : uint { Id = F, P0 = kQuantFormats[F].plane0_bytes, P1 = kQuantFormats[F].plane1_bytes, MetaBytes = kQuantFormats[F].meta_bytes }; \
  enum : ushort { MetaGroups = kQuantFormats[F].meta_groups, Zero = Z, Group = G };                              \
  static constexpr const __constant QuantKind Kind = K;                                                                  \
  static constexpr const __constant bool ScaleInChunk = InChunk

// Entries of a codebook format's pair table: one per index byte.
constexpr __constant uint kQuantPairTableEntries = 256;
// Fills the threadgroup table of format F's value pairs, as half2 (staged tiles) or bfloat2 (register tiles), entry
// b = (F::value(b & 15), F::value(b >> 4)) for the index byte b of a pair, when F is a codebook format; called by all
// threads of the threadgroup. quant_pair_entries writes the entries alone and returns whether F has a table, for a
// threadgroup that fills several tables before one barrier.
template <class F, class T>
inline bool quant_pair_entries(local T *table, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook)
    for (uint i = thread_index; i < kQuantPairTableEntries; i += threads)
      table[i] = convert_to<T>(make_float2(F::value(i & 15), F::value(i >> 4)));
  return F::Kind == QuantCodebook;
}
template <class F, class T>
inline void quant_pair_table(local T *table, uint thread_index, uint threads) {
  if constexpr (F::Kind == QuantCodebook) {
    quant_pair_entries<F>(table, thread_index, threads);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// The pair words of a word of 4-bit codes: pair p's e0 at bits 4p, e1 at 16 + 4p.
inline uint4 quant_nibble_pairs(uint word) { return (make_uint4(word) >> make_uint4(0, 4, 8, 12)) & 0x000F000Fu; }
// Pair-word order of bit fields: the 1-bit fields of the two chunk bytes of a halfword (bit 2p + i of byte b)
// go to bits 8b + 2p (e0) and 16 + 8b + 2p (e1); the 2-bit fields of a chunk halfword (bits 4p + 2i) to bits
// 4p (e0) and 16 + 4p (e1).
inline uint quant_spread1(uint bits) { return (bits & 0x5555u) | ((bits & 0xAAAAu) << 15); }
inline uint quant_spread2(uint bits) { return (bits & 0x3333u) | ((bits & 0xCCCCu) << 14); }

// block_q4_K / block_q5_K header: s = d * sc and m = -dmin * mn with the 6-bit sc, mn of group j. The 12 scale
// bytes are hdr.y (0-3), hdr.z (4-7) and hdr.w (8-11), taken with shifts: the group index is not a compile-time
// constant, and indexing a thread-local byte array or vector by it costs ~8% of the eight-row staged kernel on
// Apple10.
inline QuantCoef quant_k4_coef(uint4 hdr, ushort j) {
  uint sc, m;
  if (j < 4) {
    const uint sh = 8u * j;
    sc = (hdr.y >> sh) & 63u;
    m = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (j - 4), w = hdr.w >> sh;
    sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
    m = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
  }
  const half d = bits_as<half>(ushort(hdr.x & 0xFFFF)), dmin = bits_as<half>(ushort(hdr.x >> 16));
  return {make_float2(float(d) * float(sc)), make_float2(-float(dmin) * float(m))};
}

// Scale bytes 2j, 2j + 1 of 16 bytes: bytes 2(j & 1), 2(j & 1) + 1 of word j >> 1, in bits 0..15 (shifts, as for
// Q4_K).
inline uint quant_scale_pair(packed_uint4 bytes, ushort j) {
  const uint word = j < 2 ? bytes.x : j < 4 ? bytes.y : j < 6 ? bytes.z : bytes.w;
  return word >> (16u * (j & 1));
}

// Q4_K: plane0 4-bit codes; meta the 16-byte block header.
struct FmtQ4K {
  QUANT_FORMAT(GGUF_FMT_Q4K, QuantLinear, 0, 32, false);
  struct Payload { uint4 a; }; typedef uint Chunk; typedef uint4 Meta;
  static Payload load(global uchar *p0, global uchar *) { return {*((global uint4 *)p0)}; }
  static Meta loadMeta(global uchar *m) { return *((global uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static Chunk loadChunk(global uchar *p0, global uchar *, ushort c) { return *((global uint *)(p0 + 4 * c)); }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q); }
  static QuantCoef coef(Meta hdr, ushort j) { return quant_k4_coef(hdr, j); }
};
// Q5_K: plane0 low 4 bits, plane1 the fifth bits (byte c = chunk c); meta as Q4_K.
struct FmtQ5K {
  QUANT_FORMAT(GGUF_FMT_Q5K, QuantLinear, 0, 32, false);
  struct Payload { uint4 a; uint b; }; typedef uint2 Chunk; typedef uint4 Meta;
  static Payload load(global uchar *p0, global uchar *p1) { return {*((global uint4 *)p0), *((global uint *)p1)}; }
  static Meta loadMeta(global uchar *m) { return *((global uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) { return make_uint2(w.a[c], quant_spread1(w.b >> (16 * (c >> 1))) >> (8 * (c & 1))); }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) {
    return make_uint2(*((global uint *)(p0 + 4 * c)), quant_spread1(p1[c]));
  }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q.x) | (((make_uint4(q.y) >> make_uint4(0, 2, 4, 6)) & 0x00010001u) << 4); }
  static QuantCoef coef(Meta hdr, ushort j) { return quant_k4_coef(hdr, j); }
};
// Q6_K: plane0 low 4 bits, plane1 the high 2 bits (halfword c = chunk c); meta 16 int8 scales, then half d.
// value = d * sc * (q - 32) with one scale per 16-group.
struct FmtQ6K {
  QUANT_FORMAT(GGUF_FMT_Q6K, QuantLinear, 32, 16, false);
  struct Payload { uint4 a; uint2 b; }; typedef uint2 Chunk; struct Meta { packed_uint4 sc; uint d; };
  static Payload load(global uchar *p0, global uchar *p1) { return {*((global uint4 *)p0), *((global uint2 *)p1)}; }
  static Meta loadMeta(global uchar *m) { Meta r; r.sc = *((global packed_uint4 *)m); r.d = *((global uint *)(m + 16)); return r; }
  static Chunk chunk(Payload w, ushort c) { return make_uint2(w.a[c], quant_spread2(w.b[c >> 1] >> (16 * (c & 1)))); }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) {
    return make_uint2(*((global uint *)(p0 + 4 * c)), quant_spread2(*((global ushort *)(p1 + 2 * c))));
  }
  static uint4 codes(Chunk q) { return quant_nibble_pairs(q.x) | (((make_uint4(q.y) >> make_uint4(0, 4, 8, 12)) & 0x00030003u) << 4); }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(bits_as<half>(ushort(mt.d & 0xFFFF)));
    const uint pair = quant_scale_pair(mt.sc, j);   // the int8 scales of both 16-groups
    return {make_float2(d * float(bits_as<char>(uchar(pair & 0xFFu))), d * float(bits_as<char>(uchar(pair >> 8))))};
  }
};
// IQ4_XS: plane0 codebook indices; meta half d, scales_h, scales_l[4]. value = d * (ls - 32) * codebook.
struct FmtIQ4XS {
  QUANT_FORMAT(GGUF_FMT_IQ4XS, QuantCodebook, 0, 32, false);
  struct Payload { uint4 a; }; typedef uint Chunk; typedef uint2 Meta; typedef float Scale;
  static half value(uint i) { return half(kIQ4NLValues[i]); }
  static Payload load(global uchar *p0, global uchar *) { return {*((global uint4 *)p0)}; }
  static Meta loadMeta(global uchar *m) { return *((global uint2 *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static Chunk loadChunk(global uchar *p0, global uchar *, ushort c) { return *((global uint *)(p0 + 4 * c)); }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort j) {
    const half d = bits_as<half>(ushort(mt.x & 0xFFFF)); const uint sh = mt.x >> 16;
    const int ls = int((mt.y >> (4 * j)) & 0xF) | int(((sh >> (2 * j)) & 3) << 4);
    return {make_float2(float(d) * float(ls - 32))};
  }
};
// IQ4_NL: plane0 codebook indices; meta half d per group. value = d * codebook.
struct FmtIQ4NL {
  QUANT_FORMAT(GGUF_FMT_IQ4NL, QuantCodebook, 0, 32, false);
  struct Payload { uint4 a; }; typedef uint Chunk; typedef ushort Meta; typedef half Scale;
  static half value(uint i) { return half(kIQ4NLValues[i]); }
  static Payload load(global uchar *p0, global uchar *) { return {*((global uint4 *)p0)}; }
  static Meta loadMeta(global uchar *m) { return *((global ushort *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static Chunk loadChunk(global uchar *p0, global uchar *, ushort c) { return *((global uint *)(p0 + 4 * c)); }
  static uint indices(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort) { return {make_float2(float(bits_as<half>(mt)))}; }
};
// Q8_0: plane0 int8 values (bytes 8c..8c+7 = chunk c); meta half d per group.
struct FmtQ80 {
  QUANT_FORMAT(GGUF_FMT_Q80, QuantInt8, 0, 32, false);
  struct Payload { uint4 a; uint4 b; }; typedef uint2 Chunk; typedef ushort Meta; typedef half Scale;
  static Payload load(global uchar *p0, global uchar *) { return {*((global uint4 *)p0), *((global uint4 *)(p0 + 16))}; }
  static Meta loadMeta(global uchar *m) { return *((global ushort *)m); }
  static Chunk chunk(Payload w, ushort c) { const uint4 h = c < 2 ? w.a : w.b; return (c & 1) ? h.zw : h.xy; }
  static Chunk loadChunk(global uchar *p0, global uchar *, ushort c) { return *((global uint2 *)(p0 + 8 * c)); }
  static uint2 values(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort) { return {make_float2(float(bits_as<half>(mt)))}; }
};
// Bytes 0, 1 and 2, 3 of a word as the pair words of two pairs.
inline uint2 quant_byte_pairs(uint v) { return make_uint2((v & 0xFFu) | (v & 0xFF00u) << 8, ((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u)); }
// The grid formats (Splash's, with llama.cpp's grids): word `word` of a grid, the magnitudes of four elements, a byte each.
template <uint Entries> inline uint quant_grid_word(const __constant uint32_t (&grid)[Entries], uint word) { return grid[word]; }
template <uint Entries> inline uint quant_grid_word(const __constant uint64_t (&grid)[Entries], uint word) {
  return reinterpret_cast<const __constant uint *>(grid)[word];
}
// IQ3_S: plane0 halfword c the low index bytes of elements 4c..4c+3 and 16+4c..16+4c+3, then chunk c's signs in byte
// 8 + c; plane1 chunk c's two ninth index bits at 2c, then the scale's byte; meta half d.
// value = d * (1 + 2 * scale) * signed grid value. A chunk's fields start at bit 0, others above them.
struct QuantIQ3SChunk { uint grid, signs, high, scale; };
struct FmtIQ3S {
  QUANT_FORMAT(GGUF_FMT_IQ3S, QuantGrid, 0, 32, true);
  struct Payload { packed_uint3 a; ushort b; }; typedef QuantIQ3SChunk Chunk; typedef ushort Meta;
  static Payload load(global uchar *p0, global uchar *p1) {
    return {*((global packed_uint3 *)p0), *((global ushort *)p1)};
  }
  static Meta loadMeta(global uchar *m) { return *((global ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint high = w.b;
    return {(c & 2 ? w.a.y : w.a.x) >> (16 * (c & 1)), w.a.z >> (8 * c), high >> (2 * c), high >> 8};
  }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) {
    const uint high = *((global ushort *)p1);
    return {((global ushort *)p0)[c], p0[8 + c], high >> (2 * c), high >> 8};
  }
  static uint2 words(Chunk q) {
    return make_uint2((q.grid & 0xFF) | (q.high & 1) << 8, ((q.grid >> 8) & 0xFF) | (q.high & 2) << 7);
  }
  static uint2 grid(Chunk q) { const uint2 w = words(q); return make_uint2(quant_grid_word(kIQ3SGrid, w.x), quant_grid_word(kIQ3SGrid, w.y)); }
  static uint signs(Chunk q) { return q.signs & 0xFF; }
  static QuantCoef coef(Meta mt, Chunk q) { return {make_float2(float(bits_as<half>(mt)) * float(1 + 2 * q.scale))}; }
};
// The eight signs of a 7-bit index: its bits, and their parity as bit 7.
inline uint quant_signs7(uint index) { return index | (popcount(index) & 1) << 7; }
// Two scales per group: d * (1 + 2 * scale) / 8, the low nibble for pairs 0, 1 and the high one for pairs 2, 3.
inline QuantCoef quant_iq2_coef(ushort d, uint scales) {
  const float s = float(bits_as<half>(d));
  return {make_float2(s * float(1 + 2 * (scales & 0xF)) * 0.125f, s * float(1 + 2 * ((scales >> 4) & 0xF)) * 0.125f)};
}
// The 32 signs of a group, element 8l + 4h + 2k + i's at bit 16i + 8k + 4h + l: those of the four elements of a grid word
// lie a byte apart. They are the changes between a word's bits four apart, which leaves bits 0..3 free for the group's
// scale.
inline uint quant_xxs_signs(uint word) { return word ^ (word << 4 | word >> 28); }
// A chunk's two grid indices, its signs from its first element on, and the scale.
struct QuantXXSChunk { uint grid, signs, scale; };
inline QuantXXSChunk quant_xxs_chunk(uint grid, uint word, ushort c) {
  return {grid, quant_xxs_signs(word) >> (4 * (c & 1) + (c >> 1)), word & 0xF};
}
// Those signs as a byte, element i of pair p's at bit 2p + i: from bit 8 (p & 1) + 2 (p >> 1) + 16 i.
inline uint quant_xxs_sign_byte(uint s) {
  return (s & 1) | ((s >> 15) & 2) | ((s >> 6) & 4) | ((s >> 21) & 8) | ((s << 2) & 16) | ((s >> 13) & 32) | ((s >> 4) & 64) | ((s >> 19) & 128);
}
// IQ3_XXS: plane0 halfword c the 8-bit grid indices of elements 4c..4c+3 and 16+4c..16+4c+3, then the group's sign
// word; meta half d. value = d * (1 + 2 * scale) / 4 * signed grid value.
struct FmtIQ3XXS {
  QUANT_FORMAT(GGUF_FMT_IQ3XXS, QuantGrid, 0, 32, true);
  struct Payload { packed_uint3 a; }; typedef QuantXXSChunk Chunk; typedef ushort Meta;
  static Payload load(global uchar *p0, global uchar *) { return {*((global packed_uint3 *)p0)}; }
  static Meta loadMeta(global uchar *m) { return *((global ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    return quant_xxs_chunk(((c & 2 ? w.a.y : w.a.x) >> (16 * (c & 1))) & 0xFFFF, w.a.z, c);
  }
  static Chunk loadChunk(global uchar *p0, global uchar *, ushort c) {
    return quant_xxs_chunk(((global ushort *)p0)[c], ((global uint *)p0)[2], c);
  }
  static uint2 words(Chunk q) { return make_uint2(q.grid & 0xFF, q.grid >> 8); }
  static uint2 grid(Chunk q) { const uint2 w = words(q); return make_uint2(quant_grid_word(kIQ3XXSGrid, w.x), quant_grid_word(kIQ3XXSGrid, w.y)); }
  static uint signs(Chunk q) { return quant_xxs_sign_byte(q.signs); }
  static QuantCoef coef(Meta mt, Chunk q) { return {make_float2(float(bits_as<half>(mt)) * float(1 + 2 * q.scale) * 0.25f)}; }
};
// IQ2_XXS: plane0 halfword h the 8-bit grid indices of elements 8h..8h+7 and 16+8h..16+8h+7, then the group's sign
// word; meta half d. value = d * (1 + 2 * scale) / 8 * signed grid value. Bit 16 of a chunk's `grid` is its half.
struct FmtIQ2XXS {
  QUANT_FORMAT(GGUF_FMT_IQ2XXS, QuantGrid, 0, 32, true);
  struct Payload { uint2 a; }; typedef QuantXXSChunk Chunk; typedef ushort Meta;
  static Payload load(global uchar *p0, global uchar *) { return {*((global uint2 *)p0)}; }
  static Meta loadMeta(global uchar *m) { return *((global ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    return quant_xxs_chunk(((w.a.x >> (16 * (c >> 1))) & 0xFFFF) | uint(c & 1) << 16, w.a.y, c);
  }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  static uint2 words(Chunk q) { return 2 * make_uint2(q.grid & 0xFF, (q.grid >> 8) & 0xFF) + (q.grid >> 16); }
  static uint2 grid(Chunk q) { const uint2 w = words(q); return make_uint2(quant_grid_word(kIQ2XXSGrid, w.x), quant_grid_word(kIQ2XXSGrid, w.y)); }
  static uint signs(Chunk q) { return quant_xxs_sign_byte(q.signs); }
  static QuantCoef coef(Meta mt, Chunk q) { return {make_float2(float(bits_as<half>(mt)) * float(1 + 2 * q.scale) * 0.125f)}; }
};
// IQ2_XS: plane0 four 16-bit entries, entry l (elements 8l..8l+7) a 9-bit grid index and a 7-bit sign index; plane1 the
// scales of the first (bits 0..3) and last 16 elements; meta half d. value = d * (1 + 2 * scale) / 8 * signed value.
struct FmtIQ2XS {
  QUANT_FORMAT(GGUF_FMT_IQ2XS, QuantGrid, 0, 16, true);
  struct Payload { uint2 a; uchar b; }; typedef uint2 Chunk; typedef ushort Meta;
  static Payload load(global uchar *p0, global uchar *p1) { return {*((global uint2 *)p0), *p1}; }
  static Meta loadMeta(global uchar *m) { return *((global ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = 16u * (c >> 1), h = 4u * (c & 1), e0 = (w.a.x >> l) & 0xFFFF, e1 = (w.a.y >> l) & 0xFFFF;
    const uint signs = ((quant_signs7(e0 >> 9) >> h) & 0xF) | ((quant_signs7(e1 >> 9) >> h) & 0xF) << 4;
    return make_uint2((e0 & 511) | (e1 & 511) << 16, signs | uint(w.b) << 8 | uint(c & 1) << 16);
  }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  static uint2 words(Chunk q) { return 2 * make_uint2(q.x & 0xFFFF, q.x >> 16) + ((q.y >> 16) & 1); }
  static uint2 grid(Chunk q) { const uint2 w = words(q); return make_uint2(quant_grid_word(kIQ2XSGrid, w.x), quant_grid_word(kIQ2XSGrid, w.y)); }
  static uint signs(Chunk q) { return q.y & 0xFF; }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, q.y >> 8); }
};
// IQ2_S: plane0 the entries' low index bytes, then their sign bytes; plane1 two high index bits of entry l at bits 2l,
// then a scales byte; meta half d. Chunk and value as IQ2_XS's.
struct FmtIQ2S {
  QUANT_FORMAT(GGUF_FMT_IQ2S, QuantGrid, 0, 16, true);
  struct Payload { uint2 a; ushort b; }; typedef uint2 Chunk; typedef ushort Meta;
  static Payload load(global uchar *p0, global uchar *p1) { return {*((global uint2 *)p0), *((global ushort *)p1)}; }
  static Meta loadMeta(global uchar *m) { return *((global ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, h = 4u * (c & 1), qh = w.b;
    const uint i0 = ((w.a.x >> (8 * l)) & 0xFF) | ((qh >> (2 * l)) & 3) << 8;
    const uint i1 = ((w.a.x >> (8 * l + 16)) & 0xFF) | ((qh >> (2 * l + 4)) & 3) << 8;
    const uint signs = ((w.a.y >> (8 * l + h)) & 0xF) | ((w.a.y >> (8 * l + 16 + h)) & 0xF) << 4;
    return make_uint2(i0 | i1 << 16, signs | (qh >> 8) << 8 | uint(c & 1) << 16);
  }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  static uint2 words(Chunk q) { return 2 * make_uint2(q.x & 0xFFFF, q.x >> 16) + ((q.y >> 16) & 1); }
  static uint2 grid(Chunk q) { const uint2 w = words(q); return make_uint2(quant_grid_word(kIQ2SGrid, w.x), quant_grid_word(kIQ2SGrid, w.y)); }
  static uint signs(Chunk q) { return q.y & 0xFF; }
  static QuantCoef coef(Meta mt, Chunk q) { return quant_iq2_coef(mt, q.y >> 8); }
};
// IQ1's codes 8 (grid value + 1) + 1 + delta, delta = +-1, so Zero is 9. q: the grid indices of pairs 0, 1 (bits 0..10)
// and 2, 3 (11..21), which half of their entries (22) and their negative deltas (23, 24).
inline uint4 quant_iq1_codes(uint q) {
  const uint h = 4 * ((q >> 22) & 1);
  const uint2 lo = quant_byte_pairs((kIQ1SGrid[q & 0x7FF] >> h) & 0x0F0F0F0Fu);
  const uint2 hi = quant_byte_pairs((kIQ1SGrid[(q >> 11) & 0x7FF] >> h) & 0x0F0F0F0Fu);
  const uint dlo = 0x00020002u - 0x00020002u * ((q >> 23) & 1), dhi = 0x00020002u - 0x00020002u * ((q >> 24) & 1);
  return make_uint4(lo << 3 | dlo, hi << 3 | dhi);
}
// IQ1_M: plane0 four low index bytes (entry l: elements 8l..8l+7); plane1 entry l's three high index bits at 4l and its
// negative delta at 4l + 3; meta four halfwords, k with a 3-bit scale for each half of groups 2k and 2k + 1, then bits
// 4k..4k+3 of half d. value = d * (2 * scale + 1) * (code - 9) / 8.
struct FmtIQ1M {
  QUANT_FORMAT(GGUF_FMT_IQ1M, QuantLinear, 9, 16, false);
  struct Payload { uint a; ushort b; }; typedef uint Chunk; typedef uint2 Meta;
  static Payload load(global uchar *p0, global uchar *p1) { return {*((global uint *)p0), *((global ushort *)p1)}; }
  static Meta loadMeta(global uchar *m) { return *((global uint2 *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint l = c >> 1, qh = w.b;
    const uint i0 = ((w.a >> (8 * l)) & 0xFF) | ((qh >> (4 * l)) & 7) << 8;
    const uint i1 = ((w.a >> (8 * l + 16)) & 0xFF) | ((qh >> (4 * l + 8)) & 7) << 8;
    return i0 | i1 << 11 | uint(c & 1) << 22 | ((qh >> (4 * l + 3)) & 1) << 23 | ((qh >> (4 * l + 11)) & 1) << 24;
  }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) { return chunk(load(p0, p1), c); }
  static uint4 codes(Chunk q) { return quant_iq1_codes(q); }
  static QuantCoef coef(Meta mt, ushort j) {
    const uint d = ((mt.x >> 12) & 0xF) | ((mt.x >> 24) & 0xF0) | ((mt.y >> 4) & 0xF00) | ((mt.y >> 16) & 0xF000);
    const uint scales = ((j < 4 ? mt.x : mt.y) >> (16 * ((j >> 1) & 1) + 6 * (j & 1)));  // shifts, not indexing
    const float s = float(bits_as<half>(ushort(d)));
    return {make_float2(s * float(2 * (scales & 7) + 1) * 0.125f, s * float(2 * ((scales >> 3) & 7) + 1) * 0.125f)};
  }
};
// BF16: plane0 the group's 16-bit values (16 bytes 16c..16c+15 = chunk c); meta the FP32 scale g of 256 elements (1
// for a GGUF tensor). value = g * x.
template <uint F, class V> struct FmtFloat16 {
  QUANT_FORMAT(F, QuantFloat16, 0, 32 * MetaGroups, false);
  typedef V Value;
  struct Payload { uint4 a, b, c, d; }; typedef uint4 Chunk; typedef float Meta;
  static Payload load(global uchar *p0, global uchar *) {
    global const uint4 *w = (global const uint4 *)p0;
    return {w[0], w[1], w[2], w[3]};
  }
  static Meta loadMeta(global uchar *m) { return *((global float *)m); }
  static Chunk chunk(Payload w, ushort c) { return c < 2 ? (c ? w.b : w.a) : (c == 2 ? w.c : w.d); }
  static Chunk loadChunk(global uchar *p0, global uchar *, ushort c) { return *((global uint4 *)(p0 + 16 * c)); }
  static uint4 values(Chunk q) { return q; }
  static QuantCoef coef(Meta g, ushort) { return {make_float2(g)}; }
};
typedef FmtFloat16<GGUF_FMT_BF16, bfloat> FmtBF16;
// The GGUF format whose planes hold Bits-bit linear codes, which an MLX affine format keeps as it does
// (kernels/abi/QuantFormat.h).
template <uint Bits> struct AffinePlanes;
template <> struct AffinePlanes<4> { typedef FmtQ4K F; };
// MLX affine, Bits-bit codes in groups of 32 * Groups elements: the planes of AffinePlanes<Bits>, the 8-bit codes
// unsigned; meta the group's bf16 scale s and bias z. value = s * code + z.
template <uint Bits, uint Groups> struct FmtAffine {
  typedef typename AffinePlanes<Bits>::F Planes;
  QUANT_FORMAT(quant_affine_format_of(Bits, 32 * Groups), QuantLinear, 0, 32 * MetaGroups, false);
  typedef typename Planes::Payload Payload; typedef typename Planes::Chunk Chunk; typedef uint Meta;
  static Payload load(global uchar *p0, global uchar *p1) { return Planes::load(p0, p1); }
  static Meta loadMeta(global uchar *m) { return *((global uint *)m); }
  static Chunk chunk(Payload w, ushort c) { return Planes::chunk(w, c); }
  static Chunk loadChunk(global uchar *p0, global uchar *p1, ushort c) { return Planes::loadChunk(p0, p1, c); }
  static uint4 codes(Chunk q) {
    if constexpr (Bits == 8) return make_uint4(quant_byte_pairs(q.x), quant_byte_pairs(q.y));
    else return Planes::codes(q);
  }
  static QuantCoef coef(Meta mt, ushort) {
    return {make_float2(float(bits_as<bfloat>(ushort(mt & 0xFFFF)))), make_float2(float(bits_as<bfloat>(ushort(mt >> 16))))};
  }
};
// Whether a linear format's codes reach 128, past the 7-bit codes a bf16 operand 128 + code holds exactly
// (kernels/decode/linear_gguf_sgmatrix.metal).
template <class F> struct QuantWideCodes { static constexpr const __constant bool value = false; };
// The MLX affine format of lisa: 4 bits in groups of 64.
typedef FmtAffine<4, 2> FmtAF4G64;

#undef QUANT_FORMAT

// Every format as X(format type, kernel name token), the token being its kQuantFormats name, in id order: Q4_K first,
// which quant_format_switch runs for an id no format names.
#define QUANT_FORMATS(X)                                                                                            \
  X(FmtQ4K, q4k) X(FmtIQ4XS, iq4xs) X(FmtIQ4NL, iq4nl) X(FmtQ5K, q5k) X(FmtQ6K, q6k) X(FmtQ80, q80)                \
  X(FmtAF4G64, af4g64) X(FmtBF16, bf16)
// Those of the routed experts alone (a GSQ-RCO GGUF's), which no projection's kernel is built for.
#define QUANT_EXPERT_FORMATS(X)                                                                                     \
  X(FmtIQ3S, iq3s) X(FmtIQ3XXS, iq3xxs) X(FmtIQ2XXS, iq2xxs) X(FmtIQ2XS, iq2xs) X(FmtIQ2S, iq2s) X(FmtIQ1M, iq1m)

// Runs body(F()) with the format type of run-time format id `format` (GGUF_FMT_*), for kernels whose tiles pick
// their tensor, and so its format, at run time. The branch is uniform in a threadgroup. The host passes known ids
// only; any other decodes as the first format, so every id runs one body (with a path that runs none, the staged fused
// kernel failed its test under shader validation).
#define QUANT_FORMAT_CASE(F, f) case F::Id: body(F()); break;
template <class Body>
inline void quant_format_switch(uint format, Body body) {
  switch (format) {
  default:
    QUANT_FORMATS(QUANT_FORMAT_CASE)
    QUANT_EXPERT_FORMATS(QUANT_FORMAT_CASE)
  }
}
#undef QUANT_FORMAT_CASE

// QUANT_FORMATS lists every format, by its kQuantFormats name, and so does the switch above.
#define QUANT_FORMAT_ONE(F, f) +1
static_assert(0 QUANT_FORMATS(QUANT_FORMAT_ONE) QUANT_EXPERT_FORMATS(QUANT_FORMAT_ONE) == GGUF_FMT_FORMATS, "QUANT_FORMATS lists every format");
static_assert(GGUF_FMT_FORMATS == 14, "lisa keeps fourteen formats");
#undef QUANT_FORMAT_ONE
template <uint N> constexpr bool quant_format_named(uint id, const const __constant char (&token)[N]) {
  for (uint i = 0; i < N; ++i)
    if (kQuantFormats[id].name[i] != token[i]) return false;
  return true;
}
#define QUANT_FORMAT_NAME(F, f)                                                                                    \
  static_assert(F::Id < GGUF_FMT_LIMIT && quant_format_named(F::Id, #f), #f " is not its kQuantFormats name");
QUANT_FORMATS(QUANT_FORMAT_NAME)
QUANT_EXPERT_FORMATS(QUANT_FORMAT_NAME)
#undef QUANT_FORMAT_NAME
