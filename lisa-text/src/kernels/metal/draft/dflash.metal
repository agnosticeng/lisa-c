// lisa-core: DFlash2 draft kernels (a block-diffusion drafter of 5 layers over the target's hidden rows, such as
// incoai/Qwen4-35B-A3B-DFlash2), after Splash's draft.metal and sampling.metal (see NOTICE). The draft runs on a block
// of 8 rows, the anchor (the session's pending pick) and 7 mask rows, at the positions the target verifies them at.
#include "kernels/metal/common/prelude.h"
#pragma METAL fp math_mode(relaxed)

// A session's draft ring: for each layer and key head, the keys and values (bf16, Splash's DFlashDraft rings) of the last 2048 context positions,
// position p in slot p % 2048.
enum { DF_RING = 2048, DF_HD = 128, DF_MASK = 248077 };
inline long df_cell(int layer, int head, int pos) { return (((long)layer * 2 + head) * DF_RING + (pos & (DF_RING - 1))) * DF_HD; }

// Rotation of a 128-value head by position pos, the two halves paired (neox), as Splash's draft RoPE tables
// (rope_build_draft_range_tables): the angle pos times the host's inverse frequency of the pair (inv, powf(base,
// -i / 64)), its cosine and sine fast; the head's values bf16, the result stored as bf16.
inline float df_rot(threadgroup float *b, int d, int pos, device const float *inv) {
    const int i = d & 63;
    const float th = (float)pos * inv[i], c = fast::cos(th), s = fast::sin(th);
    return bf(d < 64 ? b[d] * c - b[d + 64] * s : b[d] * c + b[d - 64] * s);
}

// The draft's RMS norm (Splash's addRms of a draft row): rows of p0 (read as bf16, 2048 values) normed by p2 (F32
// weights) into bf16, stored to p1 (F32) and p7 (half; bf16 values hold exactly). Grid rows, 128 threads.
kernel void drms(constant A &a [[buffer(0)]], uint row [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    device const float4 *x4 = (device const float4 *)(P(const float, 0) + row * 2048), *w4 = (device const float4 *)P(const float, 2);
    float4 xv[4];
    float s = 0;
    for (int k = 0; k < 4; k++) { xv[k] = float4(bfloat4(x4[ti + k * 128])); s += dot(xv[k], xv[k]); }
    const float r = rsqrt(tg_sum(s, red, sg, ln, 4) / 2048 + a.f[0]);
    device float4 *y4 = (device float4 *)(P(float, 1) + row * 2048);
    device bfloat4 *h4 = a.p[7] ? (device bfloat4 *)(P(bfloat, 7) + row * 2048) : 0;
    for (int k = 0; k < 4; k++) {
        const float4 v = float4(bfloat4(xv[k] * r * w4[ti + k * 128]));
        y4[ti + k * 128] = v;
        if (h4) h4[ti + k * 128] = bfloat4(v);
    }
}

// The target's hidden rows the draft reads: rows of p0 (2048 bf16 values, Splash's mixed rows) into column
// block i0 of p1 [T][5 * 2048].
// Grid T, 256 threads.
kernel void dcap(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device float4 *y = (device float4 *)(P(float, 1) + (long)t * 10240 + a.i[0] * 2048);
    device const bfloat4 *x = (device const bfloat4 *)(P(const bfloat, 0) + (long)t * 2048);
    for (int c = ti; c < 512; c += 256) y[c] = float4(x[c]);
}

// The blocks' input rows, 8 a lane (Splash's draft step runs its lanes' blocks as one batch of rows): a block's row 0
// the anchor's embedding (the token at its row table row), its rows 1 to 7 the mask token's.
// p0 token table (type TY, i1 bytes a row), p1 tokens, p2 out [rows][2048]. Grid rows, 64 threads.
kernel void dembed(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]]) {
    const int tok = (t & 7) ? DF_MASK : SES(a.p[1], const int, t)[ROW(t).y];
    float w[32];
    deq32(P(const uchar, 0) + (long)tok * a.i[1], c, w);
    device float *r = P(float, 2) + t * 2048 + c * 32;
    for (int i = 0; i < 32; i++) r[i] = bf(w[i]); // the draft's input rows in bf16
}

// A stage of a two-tap dynamic convolution over the block rows (Splash draft_conv): channel c of row r weighs row r and
// row r - 1 (of its own block: rows 8 a lane) each by its base weight plus the dynamic weight of its group of 16 channels; stage i0 1 (after the
// attention or the MLP) adds the residual. p0 x [8][2048], p1 dynamic weights [8][stage][tap][128], p2 base kernel
// (bf16 [stage][tap][2048]), p3 residual, p4 out, p5 out in half too, or 0. One thread a value.
kernel void dconv(constant A &a [[buffer(0)]], uint e [[thread_position_in_grid]]) {
    const int r = e >> 11, c = e & 2047, g = c >> 4, k = a.i[0] * 2;
    device const float *x = P(const float, 0), *dy = P(const float, 1) + r * 512;
    device const bfloat *b = P(const bfloat, 2);
    // the inputs as the bf16 rows Splash's draft_conv reads, the output stored as bf16
    float v = bf(x[e]) * ((float)b[k * 2048 + c] + bf(dy[k * 128 + g]));
    if (r & 7) v += bf(x[e - 2048]) * ((float)b[(k + 1) * 2048 + c] + bf(dy[(k + 1) * 128 + g]));
    if (k) v += bf(P(const float, 3)[e]);
    v = bf(v);
    P(float, 4)[e] = v;
    if (a.p[5]) P(bfloat, 5)[e] = bfloat(v);
}

// The block rows' queries (16 heads, p0 [8][2048]) and keys (2 heads, p1 [8][256]) in place: each head RMS-normed by
// p3 (queries) or p4 (keys) (bf16 [128]) into bf16 and rotated at its row's position (p5: the inverse frequencies), as
// Splash's draft_qkv_prepare_phase. Grid (8, 18), 128 threads.
kernel void dqk(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    const int t = tg.x, h = tg.y;
    device float *x = h < 16 ? P(float, 0) + t * 2048 + h * 128 : P(float, 1) + t * 256 + (h - 16) * 128;
    // p7: the block's q|k|v rows in bf16 (Splash's qkvProjection, one row of 2560), else the F32 rows in place
    const float v = a.p[7] ? (float)P(const bfloat, 7)[t * 2560 + (h < 16 ? h * 128 : 2048 + (h - 16) * 128) + d] : bf(x[d]);
    buf[d] = bf(v * rsqrt(tg_sum(v * v, red, sg, ln, 4) / 128 + a.f[0]) * (float)P(const bfloat, h < 16 ? 3 : 4)[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    x[d] = df_rot(buf, d, ROW(t).y, P(const float, 5));
}

// Context rows i1 .. into their sessions' rings, layer i0: each key head RMS-normed by p2 (bf16 [128]) into bf16 and
// rotated at its row's position (p6: the inverse frequencies), the values as their bf16 (Splash's
// draft_context_kv_phase; its rings are bf16, as these cells). p0 keys [T][256], p1 values [T][256], p3 ring keys, p4 ring
// values (session 0's). Grid (T, 2), 128 threads; row t is row table row t + i1.
kernel void dkv(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    const int t = tg.x, h = tg.y, r = t + a.i[1], pos = ROW(r).y;
    // the layer's k|v rows in bf16, a row of 512 (Splash's context kv projection)
    device const bfloat *kv = P(const bfloat, 0) + t * 512 + h * 128 + d;
    const float v = (float)kv[0];
    buf[d] = bf(v * rsqrt(tg_sum(v * v, red, sg, ln, 4) / 128 + a.f[0]) * (float)P(const bfloat, 2)[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long cell = df_cell(a.i[0], h, pos) + d;
    SES(a.p[3], bfloat, r)[cell] = bfloat(df_rot(buf, d, pos, P(const float, 6)));
    SES(a.p[4], bfloat, r)[cell] = kv[256];
}

// dkv of a decode cycle's lanes (Splash's draft_context_kv_commit): lane tg.y's i-th kept row, the i-th set bit of its
// path's mask (p5), among its rows of the step (p7, SplashLaneRows). p0 the step's k|v rows; row tg.y * i1 of the row
// table holds the lane's session and the position after its kept rows. Grid (rows of a lane * 2, lanes), 128 threads.
kernel void dkvp(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], buf[128];
    const int i = tg.x >> 1, h = tg.x & 1, l = tg.y, r = l * a.i[1];
    uint path = P(const uint, 5)[l];
    const int kept = popcount(path);
    if (i >= kept) return;
    for (int k = 0; k < i; k++) path &= path - 1;
    const int pos = ROW(r).y - kept + i;
    device const bfloat *kv = P(const bfloat, 0) + ((int)P(const uint, 7)[2 * l] + (int)ctz(path)) * 512 + h * 128 + d;
    const float v = (float)kv[0];
    buf[d] = bf(v * rsqrt(tg_sum(v * v, red, sg, ln, 4) / 128 + a.f[0]) * (float)P(const bfloat, 2)[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long cell = df_cell(a.i[0], h, pos) + d;
    SES(a.p[3], bfloat, r)[cell] = bfloat(df_rot(buf, d, pos, P(const float, 6)));
    SES(a.p[4], bfloat, r)[cell] = kv[256];
}

// Draft attention of block row t, query head h (key head h / 8): its sliding window of 2048 positions (Splash's
// draft_attention_split: the context positions from p0 + t - 2047 on, then the block rows up to its own). p0 queries [8][2048], p1 block keys, p2 block values [8][256], p3 ring
// keys, p4 ring values (session 0's), p5 out [8][2048], p6 out in half too; i0 layer. Grid (8, 16), 256 threads.
kernel void dattn(constant A &a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float ms[8], ls[8], acc[8][128];
    // row t is row tb of its lane's block, whose rows start at t0: its session's ring, its own block's rows
    const int t = tg.x, h = tg.y, kh = h >> 3, tb = t & 7, t0 = t - tb, p0 = ROW(t0).y, lo = max(0, p0 + tb - (DF_RING - 1)), nc = p0 - lo, n = nc + tb + 1;
    device const bfloat *RK = SES(a.p[3], const bfloat, t), *RV = SES(a.p[4], const bfloat, t);
    const float4 q = ((device const float4 *)(P(const float, 0) + t * 2048 + h * 128))[ln];
    float4 o = 0;
    float m = -INFINITY, l = 0;
    for (int i = sg; i < n; i += 8) {
        float4 k, v;
        if (i < nc) {
            const long c = df_cell(a.i[0], kh, lo + i);
            k = float4(((device const bfloat4 *)(RK + c))[ln]); v = float4(((device const bfloat4 *)(RV + c))[ln]);
        } else {
            const int r = t0 + i - nc;
            k = ((device const float4 *)(P(const float, 1) + r * 256 + kh * 128))[ln];
            if (a.p[7]) v = float4(((device const bfloat4 *)(P(const bfloat, 7) + r * 2560 + 2304 + kh * 128))[ln]); // q|k|v rows
            else v = float4(bfloat4(((device const float4 *)(P(const float, 2) + r * 256 + kh * 128))[ln])); // the block's values as Splash's bf16 rows
        }
        const float s = simd_sum(dot(q, k)) * 0.08838834765f, mn = max(m, s), c = exp(m - mn), e = exp(s - mn);
        l = l * c + e; o = o * c + e * v; m = mn;
    }
    if (ln == 0) { ms[sg] = m; ls[sg] = l; }
    for (int i = 0; i < 4; i++) acc[sg][ln * 4 + i] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti >= 128) return;
    float M = -INFINITY, L = 0, y = 0;
    for (int i = 0; i < 8; i++) M = max(M, ms[i]);
    for (int i = 0; i < 8; i++) if (ms[i] > -INFINITY) { const float c = exp(ms[i] - M); L += ls[i] * c; y += acc[i][ti] * c; }
    const float out = bf(y / L); // stored as bf16 (draft_attention_reduce_phase)
    P(float, 5)[t * 2048 + h * 128 + ti] = out;
    if (a.p[6]) P(bfloat, 6)[t * 2048 + h * 128 + ti] = bfloat(out);
}
