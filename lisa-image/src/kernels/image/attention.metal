// lisa-image: attention and its rows. im_attention is derived from Splash's dense_attention (see NOTICE): queries and
// keys of different counts, an optional causal mask, shared key/value heads, and keys wider than one tile.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint MODE [[function_constant(0)]];

// Rows x[row][heads * 128] (or a row's first heads * 128 of p.row values) into out[head][first + row][128]. MODE 0: as they are; 1: RMS-normalized, weighted and
// rotated, dimensions 2i and 2i + 1 a pair; 2: the same, i and i + 64 a pair. Grid {rows, heads} of 32 threads.
struct HeadsParams { uint heads, first, head_stride, row; float epsilon; }; // row: x's values a row, 0: heads * 128
kernel void im_heads(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], device const float2 *turn [[buffer(2)]],
                     device bfloat *out [[buffer(3)]], constant HeadsParams &p [[buffer(4)]], uint2 at [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    device const bfloat4 *in = (device const bfloat4 *)(x + ulong(at.x) * (p.row ? p.row : p.heads * 128) + at.y * 128);
    device bfloat4 *to = (device bfloat4 *)(out + ulong(at.y) * p.head_stride + ulong(p.first + at.x) * 128);
    if (MODE == 0) { to[lane] = in[lane]; return; }
    device const bfloat4 *w = (device const bfloat4 *)weight;
    const float4 v = float4(in[lane]);
    const float scale = rsqrt(simd_sum(dot(v, v)) / 128 + p.epsilon);
    const float4 q = v * scale * float4(w[lane]);
    if (MODE == 1) {
        device const float2 *t = turn + ulong(at.x) * 64 + lane * 2; // cosine, sine of each pair
        to[lane] = bfloat4(float4(q.x * t[0].x - q.y * t[0].y, q.x * t[0].y + q.y * t[0].x, q.z * t[1].x - q.w * t[1].y, q.z * t[1].y + q.w * t[1].x));
        return;
    }
    device const float2 *t = turn + ulong(at.x) * 64 + (lane & 15) * 4;
    const float4 c = float4(t[0].x, t[1].x, t[2].x, t[3].x), s = float4(t[0].y, t[1].y, t[2].y, t[3].y);
    const float4 o = simd_shuffle_xor(q, 16);
    to[lane] = bfloat4(lane < 16 ? q * c - o * s : q * c + o * s);
}

// Rows of the prefix [head][row][128] before the keys of an image. Grid {rows, heads} of 32 threads.
struct CopyParams { uint from_stride, to_stride; };
kernel void im_copy_rows(device const bfloat4 *from [[buffer(0)]], device bfloat4 *to [[buffer(1)]], constant CopyParams &p [[buffer(2)]],
                         uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    to[(ulong(at.y) * p.to_stride + at.x * 128) / 4 + lane] = from[(ulong(at.y) * p.from_stride + at.x * 128) / 4 + lane];
}

// Grid {ceil(rows / 32), heads, value columns / 128} of 128 threads. A query row r reads the keys before `keys`, or, when causal, only the first
// causal + r of them. The buffers hold whole tiles of 32 query rows and 128 keys. Every group reads all its head's keys and values, so past what the GPU's
// cache holds the keys go in blocks, a dispatch each: keys `from` to `to`, the rows' sums so far kept in `state` between
// them ([head][row][128], then each row's maximum and sum), `state_head` rows a head.
struct AttentionParams {
    uint rows, keys, key_size, causal, share; float scale;
    uint q_head, k_head, v_head, o_head, q_row, k_row, v_row, o_row;
    uint from, to, state_head, heads;
};
kernel void im_attention(device bfloat *queries [[buffer(0)]], device bfloat *keys [[buffer(1)]], device bfloat *values [[buffer(2)]],
                         device bfloat *output [[buffer(3)]], device float *state [[buffer(4)]], constant AttentionParams &p [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr ushort M = 32, N = 128, D = 128, Lanes = 4, Runs = N / (Lanes * 4);
    const float Masked = -1e20f;
    alignas(16) threadgroup float score_storage[M * N];
    alignas(16) threadgroup bfloat probabilities[M * N];
    threadgroup float row_sum[M];
    threadgroup float previous_scale[M];
    const ushort row = thread_index / Lanes, part = thread_index % Lanes;
    float running_max = Masked, running_sum = 0;
    const uint start = group.x * M, last = min(start + M, p.rows) - 1, shared = group.y / p.share;
    const uint all = p.causal ? last + p.causal : p.keys, tiles = (min(all, p.to) + N - 1) / N;
    const ulong kept = ulong(group.y) * p.state_head + start;
    device float *sums = state + kept * D;
    device float2 *stats = reinterpret_cast<device float2 *>(state + ulong(p.heads) * p.state_head * D) + kept;
    device bfloat *q = queries + ulong(group.y) * p.q_head + ulong(start) * p.q_row;
    device bfloat *k = keys + ulong(shared) * p.k_head;
    device bfloat *v = values + ulong(shared) * p.v_head + group.z * D;
    device bfloat *out = output + ulong(group.y) * p.o_head + ulong(start) * p.o_row + group.z * D;

    auto qt = tensor(q, dextents<int, 2>{int(p.key_size), M}, array<int, 2>{1, int(p.q_row)});
    constexpr auto qk_descriptor = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_descriptor, execution_simdgroups<4>> qk;
    auto pt = tensor(probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt.template slice<N, M>(0, 0);
    auto st = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto s0 = st.template slice<N, M>(0, 0);
    auto first_v = tensor(v, dextents<int, 2>{D, N}, array<int, 2>{1, int(p.v_row)});
    auto first_v0 = first_v.template slice<D, N>(0, 0);
    constexpr auto pv_descriptor = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_descriptor, execution_simdgroups<4>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) continue;
        if (p.from == 0) { running[i] = 0.0f; continue; }
        auto index = running.get_multidimensional_index(i);
        running[i] = sums[index[1] * D + index[0]];
    }
    if (p.from) { running_max = stats[row].x; running_sum = stats[row].y; }
    threadgroup const float4 *row_scores = reinterpret_cast<threadgroup const float4 *>(score_storage + row * N);
    threadgroup bfloat4 *row_probabilities = reinterpret_cast<threadgroup bfloat4 *>(probabilities + row * N);
    const int reach = p.causal ? int(min(start + row, last) + p.causal) : int(p.keys);
    for (uint tile = p.from / N; tile < tiles; ++tile) {
        auto kt = tensor(k + ulong(tile) * N * p.k_row, dextents<int, 2>{int(p.key_size), N}, array<int, 2>{1, int(p.k_row)});
        auto q_first = qt.template slice<D, M>(0, 0);
        auto k_first = kt.template slice<D, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q_first), decltype(k_first), float>();
        for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;
        for (uint c = 0; c < p.key_size; c += D) {
            auto qc = qt.template slice<D, M>(c, 0);
            auto kc = kt.template slice<D, N>(c, 0);
            qk.run(qc, kc, scores);
        }
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int limit = reach - int(tile * N);
        float logits[Runs * 4];
        float tile_max = Masked;
        for (ushort r = 0; r < Runs; ++r) {
            const ushort run = r * Lanes + part;
            const float4 score = row_scores[run] * p.scale;
            for (ushort j = 0; j < 4; ++j) {
                logits[r * 4 + j] = int(run * 4 + j) < limit ? score[j] : Masked;
                tile_max = max(tile_max, logits[r * 4 + j]);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        const float next_max = max(running_max, tile_max), scale = fast::exp(running_max - next_max);
        float tile_sum = 0.0f;
        for (ushort r = 0; r < Runs; ++r) {
            float4 e;
            for (ushort j = 0; j < 4; ++j) {
                const float l = logits[r * 4 + j];
                e[j] = l == Masked ? 0.0f : fast::exp(l - next_max);
                tile_sum += e[j];
            }
            row_probabilities[r * Lanes + part] = bfloat4(e);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * scale + tile_sum;
        running_max = next_max;
        if (part == 0) { previous_scale[row] = scale; row_sum[row] = running_sum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) continue;
            auto index = running.get_multidimensional_index(i);
            running[i] *= previous_scale[index[1]];
        }
        auto vt = tensor(v + ulong(tile) * N * p.v_row, dextents<int, 2>{D, N}, array<int, 2>{1, int(p.v_row)});
        auto v0 = vt.template slice<D, N>(0, 0);
        pv.run(p0, v0, running);
    }
    if (p.to < all) {
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) continue;
            auto index = running.get_multidimensional_index(i);
            sums[index[1] * D + index[0]] = running[i];
        }
        if (part == 0) stats[row] = float2(running_max, running_sum);
        return;
    }
    if (part == 0) row_sum[row] = running_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto converted = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), bfloat>();
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) continue;
        auto index = running.get_multidimensional_index(i);
        converted[i] = bfloat(running[i] / row_sum[index[1]]);
    }
    auto ot = tensor(out, dextents<int, 2>{D, int(last + 1 - start)}, array<int, 2>{1, int(p.o_row)});
    converted.store(ot);
}
