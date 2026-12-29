// Modified for lisa: the norm of a hyper-connection mix's rows, apart from its kernels (model/hyper_connection.metal), as
// the fused mix (linear/linear_gguf_column.metal) runs it too.
#pragma once
#include "kernels/amd/abi/HyperConnection.h"
#include "kernels/amd/common/activation.h"
#include "kernels/amd/common/hyper_streams.h"
#include "kernels/amd/common/rms_inverse.h"
#include "kernels/amd/common/split_reduce.h"
#include "kernels/amd/common/opencl.h"

// A stream value after the combine of a block's output `branch` by the
// stream's injection weight.
inline float hyper_combined(float x, float branch, float weight) { return x + branch * weight; }

// Decode's rows (at most HYPER_CONNECTION_NORM_STREAM_ROWS): a threadgroup of
// kRowThreads threads per stream and group of kRows rows, so that a row's
// streams load on kStreams cores where one threadgroup a row loads all of them
// on one (5.7 us a mix to 3.1 at one row on a 32-core M5 Max); two rows a
// threadgroup read the stream's norm and injection weights once for both,
// where the rows outnumber the GPU's cores (HyperConnection::normGroupRows). Each threadgroup combines, sums and
// normalizes its stream of each row as the loaded kernel's threadgroup does.
// Injecting, it stores its stream's part of each of its rows' injection dots
// to `partials` [row][stream][dot] and arrives at its group's counter
// (kernels/common/split_reduce.h, zero before and after); the group's last to
// arrive adds the streams' parts in stream order into the weights, after every
// threadgroup of the group read the weights before the mix. The loaded kernel
// adds each thread's values of every stream before the threadgroup's sum, so
// the weights differ from its by rounding. Both groups keep the source order of
// a row's float operations, and their rounding, which Metal's default fast math
// lets the compiler change (reassociating sums, fusing a product into a sum), so
// a row's values are the same bits in groups of one and two.
// branch(row, dimension): the output of the block before.
template <uint kNormHidden, bool kCombines, uint kRows, class Branch>
inline void hyper_norm_stream_rows(global float *streams, global const float *norm, global const float *inject,
                                   global bfloat *normalized, global float *weights, Branch branch,
                                   global float *partials, global atomic_uint *counters,
                                   const __constant HyperConnectionParams &p, uint s, uint group, uint tid, uint lane,
                                   uint sg, local float *scratch, local uint *arrival) {
#pragma clang fp reassociate(off) contract(off)
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread, stream and row
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  const uint first_row = group * kRows;
  if (first_row >= p.rows) return;
  const uint rows = min(kRows, p.rows - first_row);
  const uint width = kStreams * kNormHidden, first = s * kNormHidden + tid;
  global float *x = streams + ulong(first_row) * width;
  float xs[kRows][kNormValues], ns[kNormValues], ws[kStreams][kNormValues];
  for (uint r = 0; r < rows; ++r)
    for (uint i = 0; i < kNormValues; ++i) xs[r][i] = x[ulong(r) * width + first + i * kRowThreads];
  for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[first + i * kRowThreads];
  if (p.inject)
    for (uint j = 0; j < kStreams; ++j)
      for (uint i = 0; i < kNormValues; ++i) ws[j][i] = inject[ulong(j) * width + first + i * kRowThreads];
  if (kCombines)
    for (uint r = 0; r < rows; ++r) {
      float b[kNormValues];
      for (uint i = 0; i < kNormValues; ++i)
        b[i] = branch(first_row + r, tid + i * kRowThreads);
      const float w = weights[(first_row + r) * kStreams + s];
      for (uint i = 0; i < kNormValues; ++i) {
        xs[r][i] = hyper_combined(xs[r][i], b[i], w);
        x[ulong(r) * width + first + i * kRowThreads] = xs[r][i];
      }
    }
  for (uint r = 0; r < kRows; ++r) {
    float sum = 0.0f;
    if (r < rows)
      for (uint i = 0; i < kNormValues; ++i) sum += xs[r][i] * xs[r][i];
    sum = sub_group_reduce_add(sum);
    if (lane == 0) scratch[sg * kRows + r] = sum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float dots[kRows][kStreams];
  for (uint r = 0; r < kRows; ++r) {
    for (uint j = 0; j < kStreams; ++j) dots[r][j] = 0.0f;
    if (r >= rows) continue;
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g * kRows + r];
    const float scale = native_rsqrt(total / kNormHidden + kRmsEpsilon);
    global bfloat *out = normalized + ulong(first_row + r) * width;
    for (uint i = 0; i < kNormValues; ++i) {
      const float v = xs[r][i] * scale * ns[i];
      out[first + i * kRowThreads] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[r][j] += ws[j][i] * v;
    }
  }
  if (!p.inject) return;
  // Every thread has read the sums: the dots' sums reuse their scratch, and
  // thread t below kRows * kStreams holds dot t % kStreams of the group's row
  // t / kStreams.
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint r = 0; r < kRows; ++r)
    for (uint j = 0; j < kStreams; ++j) {
      const float d = sub_group_reduce_add(dots[r][j]);
      if (lane == 0) scratch[(sg * kRows + r) * kStreams + j] = d;
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint r = tid / kStreams, j = tid % kStreams;
  float own = 0.0f;
  if (tid < kRows * kStreams)
    for (uint g = 0; g < kSimdgroups; ++g) own += scratch[(g * kRows + r) * kStreams + j];
  global float *parts = partials + ulong(first_row) * kStreams * kStreams;
  if (tid < rows * kStreams) parts[(r * kStreams + s) * kStreams + j] = own;
  if (!split_arrive_last(counters + group, kStreams, tid, arrival)) return;
  if (tid < rows * kStreams) {
    const float dot = split_sum(own, s, kStreams, [&](uint t) { return parts[(r * kStreams + t) * kStreams + j]; });
    weights[(first_row + r) * kStreams + j] = 2.0f * splash_sigmoid(dot / kStreams);
  }
  split_release(counters + group, tid);
}
