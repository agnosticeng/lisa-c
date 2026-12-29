// Modified for lisa: trimmed to the kernels lisa dispatches (see NOTICE).
#include <metal_stdlib>
using namespace metal;

struct LayerNormParams {
  uint width;
  float epsilon;
};

// LayerNorm with bias of an fp32 row, a tower's residual stream
// (ops/Normalization.hpp, addLayer): fp32 mean and variance over the row,
// one threadgroup of 256 threads per row, into bf16 rows (norm_layer), or
// into fp32 rows (norm_layer_f32) that may be its input's: each thread
// writes only the values it reads after the row's statistics (Inkling 2's
// LayerNorm before its tower's blocks, which starts its residual stream).
template <typename Output>
inline void norm_layer_row(
    device const float *input,
    device const bfloat *weight,
    device const bfloat *bias,
    device Output *output,
    constant LayerNormParams &params,
    uint group,
    uint thread_index,
    uint simd_lane,
    uint simd_group,
    threadgroup float *reductions)
{
    device const float *row = input + ulong(group) * params.width;
    device Output *out = output + ulong(group) * params.width;

    float sum = 0.0f;
    for (uint column = thread_index; column < params.width; column += 256) {
        sum += row[column];
    }
    sum = simd_sum(sum);
    if (simd_lane == 0) reductions[simd_group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < 8; ++i) total += reductions[i];
    float mean = total / float(params.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float squares = 0.0f;
    for (uint column = thread_index; column < params.width; column += 256) {
        float centered = row[column] - mean;
        squares += centered * centered;
    }
    squares = simd_sum(squares);
    if (simd_lane == 0) reductions[simd_group] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float variance = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < 8; ++i) variance += reductions[i];
    variance /= float(params.width);
    float inverse = rsqrt(variance + params.epsilon);

    for (uint column = thread_index; column < params.width; column += 256) {
        float normalized = (row[column] - mean) * inverse;
        out[column] = Output(normalized * float(weight[column]) +
                             float(bias[column]));
    }
}

#define NORM_LAYER(Name, Output)                                              \
  kernel void Name(                                                           \
      device const float *input [[buffer(0)]],                                \
      device const bfloat *weight [[buffer(1)]],                              \
      device const bfloat *bias [[buffer(2)]],                                \
      device Output *output [[buffer(3)]],                                    \
      constant LayerNormParams &params [[buffer(4)]],                         \
      uint group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint simd_lane [[thread_index_in_simdgroup]],                           \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[8];                                          \
    norm_layer_row(input, weight, bias, output, params, group, thread_index,  \
                   simd_lane, simd_group, reductions);                        \
  }
NORM_LAYER(norm_layer, bfloat)
#undef NORM_LAYER
