#pragma once

#include "kernels/amd/abi/HyperConnection.h"

#include "kernels/amd/common/opencl.h"


// The per-row kernels over a row's hyper-connected streams
// (shared/hyper_connection.metal, shared/ngram_embedding.metal): a
// threadgroup of kRowThreads threads per row, of rows of up to kStreams
// streams.
constexpr __constant uint kRowThreads = HYPER_CONNECTION_ROW_THREADS;
constexpr __constant uint kSimdgroups = kRowThreads / 32;
constexpr __constant uint kStreams = HYPER_CONNECTION_MAXIMUM_STREAMS;

// The sums of `values` (one per stream) over the threadgroup, in every thread.
inline void reduce_streams(__private float (&values)[kStreams], uint streams, local float *scratch,
                           uint lane, uint sg) {
  for (uint s = 0; s < streams; ++s) {
    const float sum = sub_group_reduce_add(values[s]);
    if (lane == 0) scratch[sg * kStreams + s] = sum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = 0; s < streams; ++s) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g * kStreams + s];
    values[s] = total;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
