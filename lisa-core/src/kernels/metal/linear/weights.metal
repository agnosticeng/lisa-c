// lisa-core Metal kernels: the weights' images the decode and prompt tiles read, and rows in bf16.
#include "kernels/metal/common/prelude.h"
#pragma METAL fp math_mode(safe)

// Splash's GGUF image (runtime/metal/abi/QuantFormat.h, MDGG0001): a [R, K] weight of G = K / 32 groups a row in tiles of
// 64 rows, plane0 [R / 64][G][64][IP0], plane1 [R / 64][G][64][IP1], meta [R / 64][G / IMG][64][IMB], R rounded up to
// 64. Inside a group, chunk c holds elements 4c..4c+3 and 16+4c..16+4c+3: the ones a lane of the matrix tile takes for
// a column. Q8_0 keeps its bytes; Q4_K, Q5_K and Q6_K 4-bit codes as pair words (pair p of chunk c: e0 at bit 4p, e1
// at 16 + 4p), Q5_K's fifth and Q6_K's high bits as bit strings; IQ4_XS its indices; meta the block's scale fields.
// af4g64 (TY 40, Splash's 4-bit draft) as Q4_K's codes, its meta a 64's bf16 scale and bias. BF16 (TY 30, Splash's
// FmtFloat16): chunk c the 16-bit values of elements 4c..4c+3 then 16+4c..16+4c+3; meta an F32 scale g of 256, 1.
// The IQ1 to IQ3 formats, whose grid indices, signs and scales kernels/common/quant_formats.h describes.
constant int IP0 = TY == 8 ? 32 : TY == 30 ? 64 : TY == 18 || TY == 21 ? 12 : TY == 16 || TY == 17 || TY == 22 ? 8 : TY == 29 ? 4 : 16;
constant int IP1 = TY == 13 ? 4 : TY == 14 ? 8 : TY == 21 || TY == 22 || TY == 29 ? 2 : TY == 17 ? 1 : 0;
constant int IMB = TY == 8 || (TY >= 16 && TY <= 18) || TY == 21 || TY == 22 ? 2 : TY == 23 || TY == 29 ? 8 : TY == 14 ? 20 : TY == 40 || TY == 30 ? 4 : 16;
constant int IMG = TY == 8 ? 1 : TY == 40 ? 2 : 8;
constant int IBB = TY == 8 ? 34 : TY == 12 ? 144 : TY == 13 ? 176 : TY == 14 ? 210 : TY == 40 ? 36 : TY == 30 ? 512 : TY == 16 ? 66 : TY == 17 ? 74 : TY == 18 ? 98 : TY == 21 ? 110 : TY == 22 ? 82 : TY == 29 ? 56 : 136; // a block's bytes
inline uint u32(device const uchar *p) { device const ushort *h = (device const ushort *)p; return uint(h[0]) | uint(h[1]) << 16; } // on 2 bytes
inline uint turns(uint x, uint y) { return (x & 0xFF) | (y & 0xFF) << 8 | (x & 0xFF00) << 8 | (y & 0xFF00) << 16; } // the bytes of their low halves by turns
// The sign word of an IQ3_XXS or IQ2_XXS group: natively 7 signs of elements 8l..8l+6 at bit 7l, the eighth making them
// even, the scale at bit 28; here nibble b + 1 is nibble b turned by the signs of quant_xxs_signs.
inline uint xxs_word(uint v) {
    uint s = 0, w = v >> 28;
    for (uint l = 0; l < 4; l++) {
        uint g = (v >> (7 * l)) & 127; g |= (popcount(g) & 1) << 7;
        for (uint e = 0; e < 8; e++) s |= ((g >> e) & 1) << (16 * (e & 1) + 8 * ((e >> 1) & 1) + 4 * (e >> 2) + l);
    }
    for (uint b = 4; b < 32; b += 4) w |= (((s >> b) ^ (w >> (b - 4))) & 15) << b;
    return w;
}
inline ulong itile(uint row, uint unit, uint units) { return (ulong(row / 64) * units + unit) * 64 + row % 64; }
inline uint islot(uint e) { return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3); }
inline uint ipack(uint x) { return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u); }

// Splash's GDN row order (its GgufImage RowOrder, sourceRow): a key head's value heads adjacent where the GGUF tiles
// them (value head h of 32 at (h % 2) 16 + h / 2). i3 1: Qwen4's q|k|v|z rows (v from row 4096 and z from 8192, heads
// of 128 rows); 2: its beta|alpha rows (32 each, heads of one row).
inline uint gdn_row(uint n, int perm) {
    if (perm == 1) {
        if (n < 4096) return n;
        const uint base = n < 8192 ? 4096 : 8192, m = n - base, h = m / 128;
        return base + ((h % 2) * 16 + h / 2) * 128 + m % 128;
    }
    if (perm == 2) { const uint base = n < 32 ? 0 : 32, m = n - base; return base + (m % 2) * 16 + m / 2; }
    return n;
}
// repack: GGUF rows into the image, one thread per (row, group). p0 the tensor, p1 the image; i0 G, i1 R, i2 row
// bytes, i3 a row order (gdn_row).
kernel void repack(constant A &a [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    const uint G = a.i[0], R = a.i[1], Rp = (R + 63) & ~63u;
    if (id >= G * R) return;
    const uint n = id / G, g = id % G, b = g / IMG, j = g % IMG;
    device const uchar *blk = P(const uchar, 0) + (ulong)gdn_row(n, a.i[3]) * a.i[2] + (ulong)b * IBB;
    device uchar *o0 = P(uchar, 1) + itile(n, g, G) * IP0, *o1 = P(uchar, 1) + (ulong)Rp * G * IP0 + itile(n, g, G) * IP1;
    device uchar *mt = P(uchar, 1) + (ulong)Rp * G * (IP0 + IP1) + itile(n, b, G / IMG) * IMB;
    uchar lo[32], hi[32];
    if (TY == 12 || TY == 13) { // pair word c is qs words c and 4 + c; the fifth bits, bit j of qh, to slots 8 (k % 4) + 4 (k / 4)
        device const uint *qs = (device const uint *)(blk + (TY == 12 ? 16 : 48) + (j / 2) * 32);
        for (uint c = 0; c < 4; c++) ((device uint *)o0)[c] = ipack((qs[c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) | ipack((qs[4 + c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) << 8;
        if (TY == 13) {
            device const uint *qh = (device const uint *)(blk + 16); uint bits = 0;
            for (uint k = 0; k < 8; k++) bits |= ((((qh[k] >> j) & 0x01010101u) * 0x204081u) >> 21 & 0xFu) << (8 * (k % 4) + 4 * (k / 4));
            *(device uint *)o1 = bits;
        }
        if (j == 0) for (uint i = 0; i < 4; i++) ((device uint *)mt)[i] = ((device const uint *)blk)[i];
    } else if (TY == 14) {
        const uint hb = j / 4, qt = j % 4;
        for (uint e = 0; e < 32; e++) { lo[islot(e)] = (blk[64 * hb + 32 * (qt & 1) + e] >> (4 * (qt >> 1))) & 15; hi[islot(e)] = (blk[128 + 32 * hb + e] >> (2 * qt)) & 3; }
        for (uint c = 0; c < 4; c++) { uint w = 0; for (uint i = 0; i < 8; i++) w |= uint(lo[8 * c + i]) << ((i & 1) * 16 + 4 * (i >> 1)); ((device uint *)o0)[c] = w; }
        for (uint w = 0; w < 2; w++) { uint v = 0; for (uint i = 0; i < 16; i++) v |= uint(hi[16 * w + i]) << (2 * i); ((device uint *)o1)[w] = v; }
        if (j == 0) { for (uint i = 0; i < 16; i++) mt[i] = blk[192 + i]; mt[16] = blk[208]; mt[17] = blk[209]; mt[18] = mt[19] = 0; }
    } else if (TY == 23) {
        for (uint l = 0; l < 16; l++) { const uchar q = blk[8 + 16 * j + l]; lo[islot(l)] = q & 15; lo[islot(16 + l)] = q >> 4; }
        for (uint w = 0; w < 4; w++) { uint v = 0; for (uint i = 0; i < 8; i++) v |= uint(lo[8 * w + i]) << (4 * i); ((device uint *)o0)[w] = v; }
        if (j == 0) for (uint i = 0; i < 8; i++) mt[i] = blk[i];
    } else if (TY == 40) { // as Q4_K's codes: value e of group j at bits 4 j of byte e
        device const uint *qs = (device const uint *)(blk + 4);
        for (uint c = 0; c < 4; c++) ((device uint *)o0)[c] = ipack((qs[c] >> (4 * j)) & 0x0F0F0F0Fu) | ipack((qs[4 + c] >> (4 * j)) & 0x0F0F0F0Fu) << 8;
        if (j == 0) *(device uint *)mt = *(device const uint *)blk;
    } else if (TY == 30) {
        device const ushort *x = (device const ushort *)(blk + 64 * j);
        ushort v[32];
        for (uint e = 0; e < 32; e++) v[islot(e)] = x[e];
        for (uint w = 0; w < 16; w++) ((device uint *)o0)[w] = uint(v[2 * w]) | uint(v[2 * w + 1]) << 16;
        if (j == 0) *(device float *)mt = 1.f;
    } else if (TY == 16 || TY == 18) { // {d, {qs[4], signs}[8]}, {d, qs[64], signs[8]}
        const uint q = u32(blk + 2 + 8 * j), r = u32(blk + 6 + 8 * j);
        device uint *o = (device uint *)o0;
        if (TY == 16) { o[0] = turns(q, q >> 16); o[1] = xxs_word(r); }
        else { o[0] = turns(q, r); o[1] = turns(q >> 16, r >> 16); o[2] = xxs_word(u32(blk + 66 + 4 * j)); }
        if (j == 0) *(device ushort *)mt = *(device const ushort *)blk;
    } else if (TY == 17) { // {d, qs[32] of 16 bits, scales[8]}
        ((device uint *)o0)[0] = u32(blk + 2 + 8 * j); ((device uint *)o0)[1] = u32(blk + 6 + 8 * j); *o1 = blk[66 + j];
        if (j == 0) *(device ushort *)mt = *(device const ushort *)blk;
    } else if (TY == 22) { // {d, qs[32], signs[32], qh[8], scales[8]}
        ((device uint *)o0)[0] = u32(blk + 2 + 4 * j); ((device uint *)o0)[1] = u32(blk + 34 + 4 * j); o1[0] = blk[66 + j]; o1[1] = blk[74 + j];
        if (j == 0) *(device ushort *)mt = *(device const ushort *)blk;
    } else if (TY == 29) { // {qs[32], qh[16], scales[8]}
        *(device uint *)o0 = u32(blk + 4 * j); *(device ushort *)o1 = *(device const ushort *)(blk + 32 + 2 * j);
        if (j == 0) for (uint i = 0; i < 2; i++) ((device uint *)mt)[i] = u32(blk + 48 + 4 * i);
    } else if (TY == 21) { // {d, qs[64], qh[8], signs[32], scales[4]}: qs[t] and bit t of qh index elements 4t..4t+3
        const uint q = u32(blk + 2 + 8 * j), r = u32(blk + 6 + 8 * j), g = u32(blk + 74 + 4 * j), h = blk[66 + j];
        uint sign = 0, ninth = 0;
        for (uint c = 0; c < 4; c++) {
            sign |= (((g >> (4 * c)) & 15) | ((g >> (16 + 4 * c)) & 15) << 4) << (8 * c);
            ninth |= (((h >> c) & 1) | ((h >> (4 + c)) & 1) << 1) << (2 * c);
        }
        ((device uint *)o0)[0] = turns(q, r); ((device uint *)o0)[1] = turns(q >> 16, r >> 16); ((device uint *)o0)[2] = sign;
        o1[0] = (uchar)ninth; o1[1] = (uchar)((blk[106 + j / 2] >> (4 * (j % 2))) & 15);
        if (j == 0) *(device ushort *)mt = *(device const ushort *)blk;
    } else if (TY == 8) {
        for (uint e = 0; e < 32; e++) lo[islot(e)] = blk[2 + e];
        for (uint w = 0; w < 8; w++) ((device uint *)o0)[w] = uint(lo[4 * w]) | uint(lo[4 * w + 1]) << 8 | uint(lo[4 * w + 2]) << 16 | uint(lo[4 * w + 3]) << 24;
        mt[0] = blk[0]; mt[1] = blk[1];
    }
}

// F32 rows in bf16 for Splash's decode tiles: row t of p0 (stride i1, i2 rows) to p1 (stride i0); the rows from i2 up to
// the grid's, the last 16-row fragment's padding, as zeros. Grid: whole fragments' rows, 256 threads.
kernel void tobf(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const int K4 = a.i[0] / 4;
    device bfloat4 *o = (device bfloat4 *)(P(bfloat, 1) + (long)t * a.i[0]);
    device const float4 *x = (device const float4 *)(P(const float, 0) + (long)t * a.i[1]);
    for (int k = ti; k < K4; k += 256) o[k] = (int)t < a.i[2] ? bfloat4(x[k]) : bfloat4(0);
}

// One word written: the GPU operation that applies a lapsed residency set's end (metal.m, res_beat).
kernel void rkick(device uint *b [[buffer(0)]]) { b[0] = 0; }
