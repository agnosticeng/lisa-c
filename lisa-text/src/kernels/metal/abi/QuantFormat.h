#pragma once

// Quantized weight formats of the MDGG0001 image, shared by the host planner
// and reader, the load-time repack, the GEMM kernels and the tests. A [N, K]
// tensor with G = K / 32 groups per row is stored in tiles of T =
// QUANT_TILE_ROWS rows as
//   plane0 [N / T][G][T][plane0_bytes]
//   plane1 [N / T][G][T][plane1_bytes]   (none when plane1_bytes is 0)
//   meta   [N / T][G / meta_groups][T][meta_bytes]
// A meta unit is one native block and holds its scale fields.
// Modified for lisa: trimmed to the kernels lisa dispatches (see NOTICE).
// It keeps the formats lisa's engine produces, under their original ids.
//
// It holds what defines the image's bytes, plus each format's kernel name
// token, which the host reads. The decode-only value tables are in
// kernels/abi/QuantTables.h.
//
// Inside a group of 32 the elements are in lane-owned chunk order: chunk c
// (0..3) holds elements 4c..4c+3 and 16+4c..16+4c+3 as pairs p = 0..3, pair p
// being elements e0 and e0 + 1 with e0 = 16 (p >> 1) + 4c + 2 (p & 1).
// Element e is at slot quant_slot(e) = 8c + 2p + (e & 1). The planes pack the
// slots as follows.
//   4-bit linear codes (Q4_K, the low bits of Q5_K and Q6_K):
//     word c holds slots 8c..8c+7, pair p's e0 at bits 4p and e1 at bits
//     16 + 4p.
//   Every other field is a little-endian bit string of the 32 slots: IQ4
//     indices (4 bits, so byte p of word c is pair p), BF16 values (16, so
//     word 4c + p is pair p), Q8_0 values (8), Q6_K high bits (2), Q5_K fifth
//     bits (1).
//
// The MLX affine formats (mlx.core.quantize, mode "affine") hold b-bit codes
// q in groups of 32, 64 or 128 elements with a bf16 scale s and bias z each:
// value = s * q + z. Their planes hold the codes as the GGUF formats of that
// width do (4 bits as Q4_K), and their meta unit is the group's s, z. MLX
// keeps codes, scales and biases in tensors of their own; the loader writes
// each group as the native block the repack reads: s, z, then the group's
// codes as MLX packs a row's, a little-endian bit string of b bits per code.
// lisa keeps 4 bits in groups of 64 (af4g64).
//
// BF16 holds 16-bit float values x with an FP32 scale g per 256 elements:
// value = g * x. A GGUF tensor of the type has no scale, so its g is 1, which
// the repack writes; a native block is 256 of its values, a whole number of
// the type's one-element blocks.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define QUANT_CONSTANT constant constexpr
#else
#include <stdint.h>
#define QUANT_CONSTANT inline constexpr
#endif

// Format ids: kQuantFormats index, GgufRepackParams.fmt and the run-time format
// of the fused and MoE expert kernels. The ids are the original ones, so the
// ids between them name no format.
#define GGUF_FMT_Q4K 0u
#define GGUF_FMT_IQ4XS 1u
#define GGUF_FMT_IQ4NL 2u
#define GGUF_FMT_Q5K 3u
#define GGUF_FMT_Q6K 4u
#define GGUF_FMT_Q80 6u
#define GGUF_FMT_IQ3S 7u
#define GGUF_FMT_IQ3XXS 9u
#define GGUF_FMT_IQ2XXS 10u
#define GGUF_FMT_IQ2XS 11u
#define GGUF_FMT_IQ2S 12u
#define GGUF_FMT_IQ1M 14u
// MLX affine, b bits in groups of g (GGUF_FMT_AF<b>G<g>).
#define GGUF_FMT_AF4G64 26u
#define GGUF_FMT_BF16 41u
// The bound of the format ids (kQuantFormats' entries), and the formats.
#define GGUF_FMT_LIMIT 42u
#define GGUF_FMT_FORMATS 14u

// The tensor type an image descriptor names for an MLX affine format: no GGUF
// type is of this form.
#define QUANT_AFFINE_TYPE(bits, group) (0x4D4C0000u | ((bits) << 8) | (group))

struct QuantFormat {
  uint32_t ggml_type;      // GGUF tensor type, or a loader's (QUANT_AFFINE_TYPE)
  uint32_t block_elements; // elements per native block
  uint32_t block_bytes;    // bytes per native block
  uint32_t plane0_bytes;   // per row and group of 32
  uint32_t plane1_bytes;   // per row and group of 32
  uint32_t meta_bytes;     // per row and meta unit
  uint32_t meta_groups;    // groups of 32 per meta unit
  char name[8];            // kernel name suffix
};

// The entry of an id that names no format: no tensor type, no name.
#define QUANT_NO_FORMAT {~0u, 0, 0, 0, 0, 0, 0, ""}
QUANT_CONSTANT QuantFormat kQuantFormats[GGUF_FMT_LIMIT] = {
    {12, 256, 144, 16, 0, 16, 8, "q4k"},  // meta: d, dmin, 12 scale bytes
    {23, 256, 136, 16, 0, 8, 8, "iq4xs"}, // meta: d, scales_h, scales_l
    {20, 32, 18, 16, 0, 2, 1, "iq4nl"},   // meta: d
    {13, 256, 176, 16, 4, 16, 8, "q5k"},  // plane1: fifth bits; meta as Q4_K
    {14, 256, 210, 16, 8, 20, 8, "q6k"},  // plane1: high 2 bits; meta: 16 int8 scales, d, 0, 0
    QUANT_NO_FORMAT,                      // 5
    {8, 32, 34, 32, 0, 2, 1, "q80"},      // meta: d
    {21, 256, 110, 12, 2, 2, 8, "iq3s"},  // plane0: qs by chunk, then signs; plane1: qh, then the scale; meta: d
    QUANT_NO_FORMAT,                      // 8
    {18, 256, 98, 12, 0, 2, 8, "iq3xxs"}, // plane0: qs by chunk, then the signs and scale; meta: d
    {16, 256, 66, 8, 0, 2, 8, "iq2xxs"},  // plane0: qs by chunk, then the signs and scale; meta: d
    {17, 256, 74, 8, 1, 2, 8, "iq2xs"},   // plane0: the four qs; plane1: the scales byte; meta: d
    {22, 256, 82, 8, 2, 2, 8, "iq2s"},    // plane0: qs, then signs; plane1: qh, then the scales byte; meta: d
    QUANT_NO_FORMAT,                      // 13
    {29, 256, 56, 4, 2, 8, 8, "iq1m"},    // plane0: qs; plane1: qh; meta: the 8 scale bytes, which hold d
    QUANT_NO_FORMAT, QUANT_NO_FORMAT,     // 15, 16
    QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, // 17-21
    QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT,                  // 22-25
    // MLX affine: the loader's native block s | z | codes; meta: s, z.
    {QUANT_AFFINE_TYPE(4, 64), 64, 36, 16, 0, 4, 2, "af4g64"},
    QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, // 27-31
    QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, // 32-36
    QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT, QUANT_NO_FORMAT,                  // 37-40
    // 16-bit floats in native blocks of 256 GGUF values; meta: g, which the repack writes.
    {30, 256, 512, 64, 0, 4, 8, "bf16"},
};
#undef QUANT_NO_FORMAT

// The format that stores a GGUF tensor type (or a loader's);
// GGUF_FMT_LIMIT when none does.
inline constexpr uint32_t gguf_format_of(uint32_t ggml_type) {
  for (uint32_t format = 0; format < GGUF_FMT_LIMIT; ++format)
    if (kQuantFormats[format].ggml_type == ggml_type) return format;
  return GGUF_FMT_LIMIT;
}
// The MLX affine format of b bits in groups of g; GGUF_FMT_LIMIT when none
// (QUANT_AFFINE_TYPE holds b and g in a byte each).
inline constexpr uint32_t quant_affine_format_of(uint32_t bits, uint32_t group) {
  return bits <= 0xFF && group <= 0xFF ? gguf_format_of(QUANT_AFFINE_TYPE(bits, group)) : GGUF_FMT_LIMIT;
}

// The chunk order slot of element e (0..31) of a group.
inline constexpr uint32_t quant_slot(uint32_t e) { return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3); }

// A plane tile holds one GGUF_TILE_COLUMNS column tile of every kernel, so
// any projection or expert of a multiple of 64 rows starts on a tile.
#define QUANT_TILE_ROWS 64u

#undef QUANT_CONSTANT
