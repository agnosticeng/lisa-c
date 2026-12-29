// lisa-image: the image decoder. Feature maps are rows of pixels, a pixel's channels together: the residual stream fp32
// [height][width][channels]; what a convolution reads bf16, with a border of one zero pixel on each side.
#include "kernels/metal/common/activation.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint MODE [[function_constant(0)]]; // im_conv: 1 adds to the output
constant uint TAPS [[function_constant(1)]]; // im_conv: 9 (3 x 3) or 1
constant uint STEP [[function_constant(2)]]; // im_conv: input pixels from an output pixel to the next, 1 or 2

// A convolution as one matmul a tap: 64 pixels of a row by the tap's weights [out][in], the input moved by the tap.
// Weights [tap][out, in whole 48s][in]. The width and height are the output's; by steps of 2 its pixels are centred on the
// input's odd ones. Grid {ceil(width / 64), height, ceil(out / 48)} of 128 threads.
struct ConvParams { uint width, height, in, out; };
kernel void im_conv(device bfloat *x [[buffer(0)]], device bfloat *weights [[buffer(1)]], device const bfloat *bias [[buffer(2)]],
                    device float *out [[buffer(3)]], constant ConvParams &p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]]) {
    constexpr ushort M = 64, N = 48, K = 48;
    const uint x0 = group.x * M, n0 = group.z * N, whole = (p.out + N - 1) / N * N;
    const long line = long(p.width * STEP + 2) * p.in;
    device bfloat *center = x + long(group.y + 1) * STEP * line + long(x0 + 1) * STEP * p.in;
    constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> operation;
    auto a_ = tensor(center, dextents<int, 2>{int(p.in), M}, array<int, 2>{1, int(p.in * STEP)});
    auto b_ = tensor(weights, dextents<int, 2>{int(p.in), N}, array<int, 2>{1, int(p.in)});
    auto a0 = a_.template slice<K, M>(0, 0);
    auto b0 = b_.template slice<K, N>(0, 0);
    auto sum = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for (uint tap = 0; tap < TAPS; tap++) {
        const long dy = TAPS == 9 ? long(tap / 3) - 1 : 0, dx = TAPS == 9 ? long(tap % 3) - 1 : 0;
        auto a = tensor(center + dy * line + dx * long(p.in), dextents<int, 2>{int(p.in), M}, array<int, 2>{1, int(p.in * STEP)});
        auto b = tensor(weights + (ulong(tap) * whole + n0) * p.in, dextents<int, 2>{int(p.in), N}, array<int, 2>{1, int(p.in)});
        for (uint k = 0; k < p.in; k += K) {
            auto as = a.template slice<K, M>(k, 0);
            auto bs = b.template slice<K, N>(k, 0);
            operation.run(as, bs, sum);
            threadgroup_barrier(mem_flags::mem_none);
        }
    }
    device float *to = out + (ulong(group.y) * p.width + x0) * p.out + n0;
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (!sum.is_valid_element(i)) continue;
        auto index = sum.get_multidimensional_index(i);
        if (x0 + index[1] >= p.width || n0 + index[0] >= p.out) continue;
        device float *o = to + ulong(index[1]) * p.out + index[0];
        *o = sum[i] + float(bias[n0 + index[0]]) + (MODE ? *o : 0.0f);
    }
}

// Each pixel over the length of its channels, times sqrt(channels) * gamma, into bf16: MODE 0 as it is, without a border;
// 1 through SiLU, inside a border. Grid {width, height} of 32 threads.
struct PixelParams { uint width, channels; };
kernel void im_pixel_norm(device const float *x [[buffer(0)]], device const bfloat *gamma [[buffer(1)]], device bfloat *out [[buffer(2)]],
                          constant PixelParams &p [[buffer(3)]], uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    device const float *in = x + (ulong(at.y) * p.width + at.x) * p.channels;
    device bfloat *to = out + (MODE ? ulong(at.y + 1) * (p.width + 2) + at.x + 1 : ulong(at.y) * p.width + at.x) * p.channels;
    float s = 0;
    for (uint c = t; c < p.channels; c += 32) s += in[c] * in[c];
    const float scale = sqrt(float(p.channels)) / max(sqrt(simd_sum(s)), 1e-12f);
    for (uint c = t; c < p.channels; c += 32) { const float v = in[c] * scale * float(gamma[c]); to[c] = bfloat(MODE ? splash_silu(v) : v); }
}

// The pixels inside a bf16 border, each UP x UP times (MODE: UP); the width and height are the output's. Grid as above.
kernel void im_upsample(device const float *x [[buffer(0)]], device bfloat *out [[buffer(1)]], constant PixelParams &p [[buffer(2)]],
                        uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    device const float *in = x + (ulong(at.y / MODE) * (p.width / MODE) + at.x / MODE) * p.channels;
    device bfloat *to = out + (ulong(at.y + 1) * (p.width + 2) + at.x + 1) * p.channels;
    for (uint c = t; c < p.channels; c += 32) to[c] = bfloat(in[c]);
}

// The upsampling shortcut (DupUp3D, at the first frame): an output channel's 2 x 2 pixels are input channels, the input's
// repeated to fill them; frames: 2 where the block also upsamples time, whose last frame is the one kept.
struct ShortcutParams { uint width, in, out, frames; };
kernel void im_shortcut(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant ShortcutParams &p [[buffer(2)]],
                        uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    device const float *in = x + (ulong(at.y / 2) * (p.width / 2) + at.x / 2) * p.in;
    device float *to = out + (ulong(at.y) * p.width + at.x) * p.out;
    const uint factor = p.frames * 4, repeats = p.out * factor / p.in, part = (p.frames - 1) * 4 + at.y % 2 * 2 + at.x % 2;
    for (uint c = t; c < p.out; c += 32) to[c] = in[(c * factor + part) / repeats];
}

// The downsampling shortcut (AvgDown3D, at the first frame): an output pixel is the mean of SIDE x SIDE input pixels (MODE:
// SIDE). frames: 2 where the block also downsamples time, whose missing first frame is zeros: an output channel of two.
// im_add: out += in, of one shape. The width and height are the output's. Grid {width, height} of 32 threads.
kernel void im_average(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant ShortcutParams &p [[buffer(2)]],
                       uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const ulong line = ulong(p.width) * MODE * p.in;
    device const float *in = x + ulong(at.y) * MODE * line + ulong(at.x) * MODE * p.in;
    device float *to = out + (ulong(at.y) * p.width + at.x) * p.out;
    for (uint c = t; c < p.out; c += 32) {
        float s = 0;
        if (c % p.frames == p.frames - 1) for (uint i = 0; i < MODE * MODE; i++) s += in[i / MODE * line + i % MODE * p.in + c / p.frames];
        to[c] = s / (MODE * MODE);
    }
}
kernel void im_add(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant PixelParams &p [[buffer(2)]],
                   uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const ulong pixel = (ulong(at.y) * p.width + at.x) * p.channels;
    for (uint c = t; c < p.channels; c += 32) out[pixel + c] += x[pixel + c];
}

// Zeros in the border of a bf16 map. Grid {max(width, height) + 2, 4 sides} of 32 threads.
struct BorderParams { uint width, height, channels; };
kernel void im_border(device bfloat *x [[buffer(0)]], constant BorderParams &p [[buffer(1)]], uint2 at [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
    const uint w = p.width + 2, h = p.height + 2, column = at.y < 2 ? at.x : (at.y - 2) * (w - 1), row = at.y < 2 ? at.y * (h - 1) : at.x;
    if (column >= w || row >= h) return;
    device bfloat *to = x + (ulong(row) * w + column) * p.channels;
    for (uint c = t; c < p.channels; c += 32) to[c] = 0;
}
