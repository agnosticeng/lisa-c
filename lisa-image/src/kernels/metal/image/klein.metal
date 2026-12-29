// lisa-image: the kernels FLUX.2 klein's stages need beyond Qwen-Image's: the modulation of its blocks, and the group
// norms and borders of its image decoder.
#include "kernels/metal/common/activation.h"
#include <metal_stdlib>
using namespace metal;

constant uint MODE [[function_constant(0)]];

// LayerNorm of fp32 rows, without weights, then (1 + scale) x + shift, into bf16 rows. Grid {rows} of 256 threads.
struct ModulateParams { uint width; float epsilon; };
kernel void kl_modulate(device const float *x [[buffer(0)]], device const bfloat *shift [[buffer(1)]], device const bfloat *scale [[buffer(2)]],
                        device bfloat *out [[buffer(3)]], constant ModulateParams &p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    device const float *row = x + ulong(group) * p.width;
    device bfloat *to = out + ulong(group) * p.width;
    float s = 0;
    for (uint c = t; c < p.width; c += 256) s += row[c];
    s = simd_sum(s);
    if (lane == 0) part[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0;
    for (ushort i = 0; i < 8; i++) mean += part[i];
    mean /= p.width;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint c = t; c < p.width; c += 256) { const float v = row[c] - mean; s += v * v; }
    s = simd_sum(s);
    if (lane == 0) part[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float square = 0;
    for (ushort i = 0; i < 8; i++) square += part[i];
    const float inverse = rsqrt(square / p.width + p.epsilon);
    for (uint c = t; c < p.width; c += 256) to[c] = bfloat((row[c] - mean) * inverse * (1.0f + float(scale[c])) + float(shift[c]));
}

// hidden += gate x: fp32 rows of `width`, x bf16 rows of as many. Grid {rows} of 256 threads.
kernel void kl_gate_add(device float *hidden [[buffer(0)]], device const bfloat *x [[buffer(1)]], device const bfloat *gate [[buffer(2)]],
                        constant uint &width [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const ulong row = ulong(group) * width;
    for (uint c = t; c < width; c += 256) hidden[row + c] += float(gate[c]) * float(x[row + c]);
}

// SwiGLU of rows that hold the gate, then as many values: y = silu(gate) * those, rows of x_row and y_row values. Grid
// {rows} of 256 threads.
struct SwigluParams { uint width, x_row, y_row; };
kernel void kl_swiglu(device const bfloat *x [[buffer(0)]], device bfloat *y [[buffer(1)]], constant SwigluParams &p [[buffer(2)]],
                      uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    device const bfloat *in = x + ulong(group) * p.x_row;
    device bfloat *to = y + ulong(group) * p.y_row;
    for (uint c = t; c < p.width; c += 256) to[c] = bfloat(splash_silu(float(in[c])) * float(in[p.width + c]));
}

// fp32 rows of `width` into bf16 rows of y_row values. Grid {rows} of 256 threads.
struct Bf16Params { uint width, y_row; };
kernel void kl_to_bf16(device const float *x [[buffer(0)]], device bfloat *y [[buffer(1)]], constant Bf16Params &p [[buffer(2)]],
                       uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    for (uint c = t; c < p.width; c += 256) y[ulong(group) * p.y_row + c] = bfloat(x[ulong(group) * p.width + c]);
}

// The image decoder's GroupNorm over 32 groups of a map's channels, fp32 [pixels][channels]. kl_group_sums: each group's
// sum over `chunk` pixels (MODE 0), or of the squares of the values less the group's mean (MODE 1), into
// partial[chunk][32]; grid {chunks} of `channels` threads. kl_group_reduce: the chunks' sums into each group's mean
// (MODE 0), or its inverse deviation (MODE 1), at stats[group][2]; grid {32} of 256 threads.
struct GroupParams { uint pixels, channels, chunk; float epsilon; };
kernel void kl_group_sums(device const float *x [[buffer(0)]], device const float *stats [[buffer(1)]], device float *partial [[buffer(2)]],
                          constant GroupParams &p [[buffer(3)]], uint chunk [[threadgroup_position_in_grid]], uint c [[thread_index_in_threadgroup]]) {
    threadgroup float sums[1024];
    const uint per = p.channels / 32, from = chunk * p.chunk, to = min(from + p.chunk, p.pixels);
    const float mean = MODE ? stats[c / per * 2] : 0.0f;
    float s = 0;
    for (uint i = from; i < to; i++) { const float v = x[ulong(i) * p.channels + c] - mean; s += MODE ? v * v : v; }
    sums[c] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= 32) return;
    float total = 0;
    for (uint k = 0; k < per; k++) total += sums[c * per + k];
    partial[ulong(chunk) * 32 + c] = total;
}
kernel void kl_group_reduce(device const float *partial [[buffer(0)]], device float *stats [[buffer(1)]], constant GroupParams &p [[buffer(2)]],
                            uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint chunks = (p.pixels + p.chunk - 1) / p.chunk;
    float s = 0;
    for (uint k = t; k < chunks; k += 256) s += partial[ulong(k) * 32 + g];
    s = simd_sum(s);
    if (lane == 0) part[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t) return;
    float total = 0;
    for (ushort i = 0; i < 8; i++) total += part[i];
    const float count = float(p.pixels) * float(p.channels / 32);
    if (MODE == 0) stats[g * 2] = total / count;
    else stats[g * 2 + 1] = rsqrt(total / count + p.epsilon);
}
// The map normalized by those, times the weight plus the bias, into bf16 pixels of `stride` channels (the rest zeros).
// MODE bit 0: through SiLU; bit 1: inside a border of a zero pixel. Grid {width, height} of 32 threads.
struct GroupNormParams { uint width, channels, stride; };
kernel void kl_group_norm(device const float *x [[buffer(0)]], device const float *stats [[buffer(1)]], device const bfloat *weight [[buffer(2)]],
                          device const bfloat *bias [[buffer(3)]], device bfloat *out [[buffer(4)]], constant GroupNormParams &p [[buffer(5)]],
                          uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    device const float *in = x + (ulong(at.y) * p.width + at.x) * p.channels;
    device bfloat *to = out + (MODE & 2 ? ulong(at.y + 1) * (p.width + 2) + at.x + 1 : ulong(at.y) * p.width + at.x) * p.stride;
    const uint per = p.channels / 32;
    for (uint c = t; c < p.stride; c += 32) {
        if (c >= p.channels) { to[c] = 0; continue; }
        const uint g = c / per;
        const float v = (in[c] - stats[g * 2]) * stats[g * 2 + 1] * float(weight[c]) + float(bias[c]);
        to[c] = bfloat(MODE & 1 ? splash_silu(v) : v);
    }
}

// fp32 pixels of `channels` into bf16 pixels of `stride` channels (the rest zeros) inside a border, each MODE x MODE times;
// the width and height are the output's. Grid {width, height} of 32 threads.
struct EnlargeParams { uint width, channels, stride; };
kernel void kl_enlarge(device const float *x [[buffer(0)]], device bfloat *out [[buffer(1)]], constant EnlargeParams &p [[buffer(2)]],
                       uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    device const float *in = x + (ulong(at.y / MODE) * (p.width / MODE) + at.x / MODE) * p.channels;
    device bfloat *to = out + (ulong(at.y + 1) * (p.width + 2) + at.x + 1) * p.stride;
    for (uint c = t; c < p.stride; c += 32) to[c] = c < p.channels ? bfloat(in[c]) : bfloat(0);
}
