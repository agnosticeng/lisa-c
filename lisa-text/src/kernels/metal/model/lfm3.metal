// lisa-text Metal kernels for LFM3: embeddings, norms, the short convolution, attention over tiles of keys, SwiGLU. The
// residual is fp32; what the projections read and write is bf16. TY, where a kernel takes it, is its mode.
// l3_prompt derives from Splash's dense_attention, l3_step from MLX's sdpa_vector (see NOTICE).
#include "kernels/metal/common/prelude.h"
using namespace mpp::tensor_ops;

// A forward holds the rows of one session in order (ONE), or one row of each of several. Row t's place in its session's run:
#define ONE (a.i[0])
#define RUNROW(t) (ONE ? (int)(t) : 0)

// Token embeddings into the residual. p0 table, p1 tokens, p2 residual; i1 row bytes. TY: the table's type. Grid rows, 64 threads.
kernel void l3_embed(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]]) {
    float w[32];
    deq32(P(const uchar, 0) + (long)max(SES(a.p[1], const int, t)[ROW(t).y], 0) * a.i[1], c, w);
    device float *r = P(float, 2) + (long)t * 2048 + c * 32;
    for (int i = 0; i < 32; i++) r[i] = w[i];
}

// Each row's turns: p0 the frequencies [2][64] (full attention's, sliding's), p1 cosine and sine [2][rows][64]. Grid rows, 128 threads.
kernel void l3_turns(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const float x = (float)ROW(t).y * P(const float, 0)[ti];
    P(float2, 1)[((long)(ti >> 6) * a.i[1] + t) * 64 + (ti & 63)] = float2(precise::cos(x), precise::sin(x));
}

#pragma METAL fp math_mode(relaxed)

// Between two parts of a block: the part's output, normalized (x / rms * w), joins the residual, then the residual,
// normalized, is the next part's input. p0 residual, p1 output (0: none), p2 its norm's weight, p3 the next norm's, p4 the
// input; f0 epsilon. Grid rows, 128 threads.
kernel void l3_join(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    device float4 *r = (device float4 *)a.p[0] + (long)t * 512 + ti;
    float4 x[4];
    UNROLL for (int k = 0; k < 4; k++) x[k] = r[k * 128];
    if (a.p[1]) {
        device const bfloat4 *y = (device const bfloat4 *)a.p[1] + (long)t * 512 + ti;
        device const float4 *w = (device const float4 *)a.p[2] + ti;
        float4 v[4]; float s = 0;
        UNROLL for (int k = 0; k < 4; k++) { v[k] = float4(y[k * 128]); s += dot(v[k], v[k]); }
        const float n = rsqrt(tg_sum(s, red, sg, ln, 4) / 2048 + a.f[0]);
        UNROLL for (int k = 0; k < 4; k++) r[k * 128] = x[k] += v[k] * n * w[k * 128];
    }
    device const float4 *w = (device const float4 *)a.p[3] + ti;
    device bfloat4 *o = (device bfloat4 *)a.p[4] + (long)t * 512 + ti;
    float s = 0;
    UNROLL for (int k = 0; k < 4; k++) s += dot(x[k], x[k]);
    const float n = rsqrt(tg_sum(s, red, sg, ln, 4) / 2048 + a.f[0]);
    UNROLL for (int k = 0; k < 4; k++) o[k * 128] = bfloat4(x[k] * n * w[k * 128]);
}

// The gated causal convolution of width 7 of rows b | c | x (p0, 6144 a row): c * conv(b * x) into p2. p1 its weight
// [7][2048], oldest row first; p3 the sessions' states, the last 6 rows of b * x. Grid rows, 128 threads.
inline float4 l3_bx(device const bfloat4 *in) { return float4(in[0]) * float4(in[1024]); }
kernel void l3_conv(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const float4 *w = (device const float4 *)a.p[1], *state = SES(a.p[3], const float4, t);
    device const bfloat4 *in = (device const bfloat4 *)a.p[0] + (long)t * 1536;
    device bfloat4 *out = (device bfloat4 *)a.p[2] + (long)t * 512;
    const int j = RUNROW(t);
    for (int c = ti; c < 512; c += 128) {
        float4 s = 0;
        UNROLL for (int k = 0; k < 7; k++) {
            const int e = j - 6 + k; // the row of the run, or the state's row 6 + e
            s += w[k * 512 + c] * (e >= 0 ? l3_bx(in + (long)(k - 6) * 1536 + c) : state[(6 + e) * 512 + c]);
        }
        out[c] = bfloat4(s * float4(in[512 + c]));
    }
}
// The states after it: after row i1 of a run, into p4 (a capture) or the session's own place (p4 0); else after each
// session's row. p0, p3 as l3_conv. Grid (1 or the rows), 512 threads.
kernel void l3_shift(constant A &a [[buffer(0)]], uint g [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]]) {
    const int t = ONE ? a.i[1] : (int)g, j = RUNROW(t);
    device float4 *state = SES(a.p[3], float4, t), *to = a.p[4] ? (device float4 *)a.p[4] : state;
    float4 s[6];
    UNROLL for (int m = 0; m < 6; m++) {
        const int e = j - 5 + m;
        s[m] = e >= 0 ? l3_bx((device const bfloat4 *)a.p[0] + (long)(t - 5 + m) * 1536 + c) : state[(6 + e) * 512 + c];
    }
    UNROLL for (int m = 0; m < 6; m++) to[m * 512 + c] = s[m];
}

// silu(gate) * up of packed rows gate | up (p0, 2 x 7680) into p1. Grid rows, 240 threads.
kernel void l3_swiglu(constant A &a [[buffer(0)]], uint t [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const bfloat4 *in = (device const bfloat4 *)a.p[0] + (long)t * 3840;
    device bfloat4 *out = (device bfloat4 *)a.p[1] + (long)t * 1920;
    for (int c = ti; c < 1920; c += 240) { const float4 g = float4(in[c]); out[c] = bfloat4(g / (1 + exp(-g)) * float4(in[1920 + c])); }
}

// Keys and values: tiles of 128 positions, each the keys then the values of 4 heads, [head][position][128] in bf16. A
// sliding layer's (i2 1) lie in a ring of RING tiles of its session (p3); a full layer's in its session's pages, whose
// addresses p3 lists, at byte i3 of each.
constant int RING = 19, HEAD = 128 * 128 * 2;
typedef device uchar *Place;
inline Place l3_tile(constant A &a, uint t, int tile) {
    return a.i[2] ? SES(a.p[3], uchar, t) + (tile % RING) * 8 * HEAD : SES(a.p[3], Place, t)[tile] + a.i[3];
}

// The heads of packed rows q | k | v (p0, 3072 a row). TY 0: queries into p4 [16][i1 rows][128]; 1: keys and values into
// their tiles. Queries and keys are normalized (weight p1) and turned (p2 [rows][64]), dimensions i and i + 64 a pair.
// f0 epsilon. Grid (rows, 16 or 4 heads), 32 threads.
kernel void l3_heads(constant A &a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]], ushort ln [[thread_index_in_threadgroup]]) {
    const uint t = at.x, h = at.y;
    device const bfloat4 *in = (device const bfloat4 *)a.p[0] + (long)t * 768 + h * 32 + ln;
    const float4 x = float4(in[TY ? 512 : 0]);
    const float4 v = x * rsqrt(simd_sum(dot(x, x)) / 128 + a.f[0]) * ((device const float4 *)a.p[1])[ln];
    device const float2 *turn = P(const float2, 2) + (long)t * 64 + (ln & 15) * 4;
    const float4 c = float4(turn[0].x, turn[1].x, turn[2].x, turn[3].x), s = float4(turn[0].y, turn[1].y, turn[2].y, turn[3].y);
    const float4 o = simd_shuffle_xor(v, 16);
    const bfloat4 y = bfloat4(ln < 16 ? v * c - o * s : v * c + o * s);
    if (TY == 0) { ((device bfloat4 *)a.p[4])[((long)h * a.i[1] + t) * 32 + ln] = y; return; }
    const int p = ROW(t).y;
    device bfloat4 *k = (device bfloat4 *)(l3_tile(a, t, p / 128) + h * HEAD) + (p % 128) * 32 + ln;
    k[0] = y;
    k[4 * HEAD / 8] = in[640];
}

// Attention of a decode step's rows, or of a short prompt's: each row over its keys up to its own position, a sliding
// layer's (i2) its last 256. p0 queries [16][i1 rows][128], p1 gates [rows][64], p2 output [rows][2048]. The keys of a
// row in i4 blocks, a threadgroup each; with more than one the blocks' sums go to p4, [row][head][block][130], for
// l3_merge. Grid (16 heads, rows, blocks), 1024 threads.
inline float l3_gate(constant A &a, uint t, uint h) { return 1 / (1 + exp(-(float)P(const bfloat, 1)[(long)t * 64 + h])); }
kernel void l3_step(constant A &a [[buffer(0)]], uint3 at [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) {
    threadgroup float most[32], mass[32]; threadgroup float4 part[32 * 32];
    const uint h = at.x, t = at.y;
    const int p = ROW(t).y, first = a.i[2] ? max(p - 255, 0) : 0, per = (p - first + a.i[4]) / a.i[4];
    const int from = first + (int)at.z * per, to = min(from + per, p + 1);
    const float4 q = float4(((device const bfloat4 *)a.p[0])[((long)h * a.i[1] + t) * 32 + ln]) * 0.08838834764831845f;
    float m = -1e20f, z = 0; float4 o = 0;
    int have = -1; device const bfloat4 *k = 0;
    for (int i = from + sg; i < to; i += 32) {
        const int tile = i / 128;
        if (tile != have) { have = tile; k = (device const bfloat4 *)(l3_tile(a, t, tile) + (h / 4) * HEAD) + ln; }
        const int c = (i % 128) * 32;
        const float s = simd_sum(dot(q, float4(k[c]))), n = max(m, s), keep = exp(m - n), e = exp(s - n);
        m = n; z = z * keep + e; o = o * keep + e * float4(k[4 * HEAD / 8 + c]);
    }
    if (ln == 0) { most[sg] = m; mass[sg] = z; }
    part[ln * 32 + sg] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // simdgroup sg has the row's values 4 sg to 4 sg + 3 of every simdgroup
    const float n = simd_max(most[ln]), keep = exp(most[ln] - n);
    z = simd_sum(mass[ln] * keep);
    const float4 sum = part[sg * 32 + ln] * keep;
    o = float4(simd_sum(sum.x), simd_sum(sum.y), simd_sum(sum.z), simd_sum(sum.w));
    if (ln) return;
    if (a.i[4] == 1) { ((device bfloat4 *)a.p[2])[((long)t * 16 + h) * 32 + sg] = bfloat4(o / z * l3_gate(a, t, h)); return; }
    device float *b = P(float, 4) + (((long)t * 16 + h) * a.i[4] + at.z) * 132;
    ((device packed_float4 *)b)[sg] = o;
    if (sg == 0) b[128] = n, b[129] = z;
}
// The blocks' sums into the rows. Grid (16 heads, rows), 32 threads.
kernel void l3_merge(constant A &a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]], ushort ln [[thread_index_in_threadgroup]]) {
    const uint h = at.x, t = at.y;
    device const float *b = P(const float, 4) + ((long)t * 16 + h) * a.i[4] * 132;
    float m = -1e20f, z = 0; float4 o = 0;
    for (int i = 0; i < a.i[4]; i++) m = max(m, b[i * 132 + 128]);
    for (int i = 0; i < a.i[4]; i++) { const float e = exp(b[i * 132 + 128] - m); z += e * b[i * 132 + 129]; o += e * float4(((device const packed_float4 *)(b + i * 132))[ln]); }
    ((device bfloat4 *)a.p[2])[((long)t * 16 + h) * 32 + ln] = bfloat4(o / z * l3_gate(a, t, h));
}

// Attention of a prompt's rows (one session's, i5 of them) in tiles of 32 rows by 128 keys; buffers as l3_step's, whole
// tiles of rows. Grid (rows / 32, 16 heads), 128 threads.
kernel void l3_prompt(constant A &a [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]], ushort thread_index [[thread_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 128, D = 128, Lanes = 4, Runs = N / (Lanes * 4);
    const float Masked = -1e20f;
    alignas(16) threadgroup float score_storage[M * N];
    alignas(16) threadgroup bfloat probabilities[M * N];
    threadgroup float row_sum[M], previous_scale[M];
    const ushort row = thread_index / Lanes, part = thread_index % Lanes;
    const int start = group.x * M, last = min(start + M, a.i[5]) - 1, base = ROW(0).y;
    const uint h = group.y;
    float running_max = Masked, running_sum = 0;
    auto qt = tensor((device bfloat *)a.p[0] + ((long)h * a.i[1] + start) * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    auto q0 = qt.template slice<D, M>(0, 0);
    constexpr auto qk_descriptor = matmul2d_descriptor(M, N, D, false, true, false);
    matmul2d<qk_descriptor, execution_simdgroups<4>> qk;
    auto pt = tensor(probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt.template slice<N, M>(0, 0);
    auto st = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto s0 = st.template slice<N, M>(0, 0);
    constexpr auto pv_descriptor = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_descriptor, execution_simdgroups<4>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(q0), float>();
    for (ushort i = 0; i < running.get_capacity(); ++i) if (running.is_valid_element(i)) running[i] = 0.0f;
    threadgroup const float4 *row_scores = reinterpret_cast<threadgroup const float4 *>(score_storage + row * N);
    threadgroup bfloat4 *row_probabilities = reinterpret_cast<threadgroup bfloat4 *>(probabilities + row * N);
    const int own = base + min(start + (int)row, last), oldest = a.i[2] ? own - 255 : 0; // the row's position and its first key
    for (int tile = a.i[2] ? max(base + start - 255, 0) / N : 0; tile <= (base + last) / N; ++tile) {
        device bfloat *k = (device bfloat *)(l3_tile(a, 0, tile) + (h / 4) * HEAD);
        auto kt = tensor(k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto k0 = kt.template slice<D, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 logits[Runs];
        float tile_max = Masked;
        UNROLL for (ushort r = 0; r < Runs; ++r) {
            const ushort run = r * Lanes + part;
            const int4 at = tile * N + run * 4 + int4(0, 1, 2, 3);
            logits[r] = select(float4(Masked), row_scores[run] * 0.08838834764831845f, at <= own && at >= oldest);
            const float2 two = max(logits[r].xy, logits[r].zw);
            tile_max = max(tile_max, max(two.x, two.y));
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        const float next_max = max(running_max, tile_max), scale = exp(running_max - next_max);
        float tile_sum = 0.0f;
        UNROLL for (ushort r = 0; r < Runs; ++r) {
            const float4 e = select(exp(logits[r] - next_max), float4(0), logits[r] == Masked);
            tile_sum += e.x + e.y + e.z + e.w;
            row_probabilities[r * Lanes + part] = bfloat4(e);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * scale + tile_sum;
        running_max = next_max;
        if (part == 0) previous_scale[row] = scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) continue;
            auto index = running.get_multidimensional_index(i);
            running[i] *= previous_scale[index[1]];
        }
        auto vt = tensor(k + 4 * HEAD / 2, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto v0 = vt.template slice<D, N>(0, 0);
        pv.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) row_sum[row] = l3_gate(a, min(start + (int)row, last), h) / running_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto converted = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(q0), bfloat>();
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) continue;
        auto index = running.get_multidimensional_index(i);
        converted[i] = bfloat(running[i] * row_sum[index[1]]);
    }
    auto ot = tensor((device bfloat *)a.p[2] + (long)start * 2048 + h * D, dextents<int, 2>{D, last + 1 - start}, array<int, 2>{1, 2048});
    converted.store(ot);
}

// The sliding layers' keys and values of a session's last 256 positions before i0, between its ring p1 [5 layers][RING
// tiles] and a block p0 [5][8 heads][position % 256][128]: TY 0 into the block, 1 back. Grid (256, 40), 32 threads.
kernel void l3_window(constant A &a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]], ushort ln [[thread_index_in_threadgroup]]) {
    const int p = a.i[0] - 1 - ((a.i[0] - 1 - (int)at.x) & 255), layer = at.y / 8, h = at.y % 8;
    if (p < 0) return;
    device bfloat4 *b = (device bfloat4 *)a.p[0] + ((long)at.y * 256 + at.x) * 32 + ln;
    device bfloat4 *r = (device bfloat4 *)(a.p[1] + ((long)(layer * RING + p / 128 % RING) * 8 + h) * HEAD) + (p % 128) * 32 + ln;
    if (TY) *r = *b; else *b = *r;
}
