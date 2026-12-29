// lisa-image: what surrounds the projections of the text encoder's and the diffusion transformer's blocks.
#include "kernels/metal/common/activation.h"
#include <metal_stdlib>
using namespace metal;

constant uint MODE [[function_constant(0)]];

// An fp32 row normalized into a bf16 one. MODE 0: RMSNorm times the weight; 1: RMSNorm times 1 + the weight; 2: LayerNorm
// times 1 + the weight (a modulation's scale). Grid {rows} of 256 threads.
struct NormParams { uint width; float epsilon; };
kernel void im_norm(device const float *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], device bfloat *out [[buffer(2)]],
                    constant NormParams &p [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    device const float *row = x + ulong(group) * p.width;
    device bfloat *to = out + ulong(group) * p.width;
    float mean = 0;
    if (MODE == 2) {
        float s = 0;
        for (uint c = t; c < p.width; c += 256) s += row[c];
        s = simd_sum(s);
        if (lane == 0) part[simd] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < 8; i++) mean += part[i];
        mean /= p.width;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s = 0;
    for (uint c = t; c < p.width; c += 256) { const float v = row[c] - mean; s += v * v; }
    s = simd_sum(s);
    if (lane == 0) part[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float square = 0;
    for (ushort i = 0; i < 8; i++) square += part[i];
    const float inverse = rsqrt(square / p.width + p.epsilon);
    for (uint c = t; c < p.width; c += 256) to[c] = bfloat((row[c] - mean) * inverse * (float(weight[c]) + (MODE ? 1.0f : 0.0f)));
}

// SwiGLU: gate = silu(gate) * up. Grid {values / 1024} of 256 threads.
kernel void im_swiglu(device bfloat4 *gate [[buffer(0)]], device const bfloat4 *up [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    const float4 g = float4(gate[at]);
    gate[at] = bfloat4(g / (1.0f + fast::exp2(-1.44269504089f * g)) * float4(up[at]));
}

// hidden += tanh(gate) * x, rows of `width`. Grid {rows} of 256 threads.
kernel void im_gate_add(device float *hidden [[buffer(0)]], device const bfloat *x [[buffer(1)]], device const bfloat *gate [[buffer(2)]],
                        constant uint &width [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const ulong row = ulong(group) * width;
    for (uint c = t; c < width; c += 256) hidden[row + c] += precise::tanh(float(gate[c])) * float(x[row + c]);
}

// Values from bf16 to fp32; MODE 1 adds them to the output. Grid {values / 1024} of 256 threads.
kernel void im_to_f32(device const bfloat4 *x [[buffer(0)]], device float4 *out [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    out[at] = float4(x[at]) + (MODE ? out[at] : float4(0));
}
