// Modified for lisa: trimmed to the kernels lisa dispatches (see NOTICE).
#pragma once

#include "kernels/metal/abi/PagedAttention.h"
#include "kernels/metal/abi/VerifyTree.h"
#include "kernels/metal/common/attention_sequence.h"
#include "kernels/metal/common/kv_extent.h"
#include "kernels/metal/common/kv_paging.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// The tiles, trees and split reduction the paged attention's entries share
// (sparse_attention_tile.h runs a tile's page loop). The preceding store
// writes each row's K/V to its row's slot: a prompt row's is final, a decode
// tree row's is its own row of the block, whose accepted path a commit moves
// to the slots of its depths; committed_tokens controls visibility, and the
// next command overwrites a decode step's rejected rows.
//
// A threadgroup owns one KV head, query tile and history split. It processes
// the GQA group as M = rows x query heads per KV head, at most 64, of HeadDim
// dimensions each, the head dimension a kernel is compiled for. Each split
// writes fp32 partials and statistics for a fixed-order reduce
// (splash_attention_combine_splits), which a layer's learned sinks, given,
// extend by one key per query head.
constant uint SplashAttentionMaximumSplits = SPLASH_ATTENTION_MAXIMUM_SPLITS;
constant uint SplashAttentionTileRows = SPLASH_ATTENTION_TILE_ROWS;

// A sequence's tiles run while its rows and splits are within bounds
// (attention_sequence.h).
inline bool splash_attention_contract_valid(constant SplashAttentionParams &params,
                                            constant SplashAttentionSequence &s) {
  return splash_attention_rows_valid(params, s) && s.split_count > 0 && s.split_count <= SplashAttentionMaximumSplits;
}

// The query tile a threadgroup owns, of one KV head: the offset of its fused
// rows in the queries and the output, the position of its first row, its
// active rows, its history splits and the partial slot of its first split.
// A sequence's tile t holds its rows (`rows`, its layout entry's,
// attention_sequence.h) from t SplashAttentionTileRows on; a tile whose
// sequence fails the contract, or past its rows (a spare slot of its bound),
// is inactive. Split and reduce entries, dense and sparse, take their tiles
// from here, so they agree on every offset.
struct SplashAttentionTile {
  ulong offset;
  ulong first_slot;
  uint first_position;
  uint active_rows;
  uint splits;
  bool active;
};

template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline SplashAttentionTile splash_attention_tile(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 uint kv_head, uint tile) {
  const uint start = tile * SplashAttentionTileRows;
  if (!splash_attention_contract_valid(params, sequence) || kv_head >= KVHeads || start >= rows.rows)
    return {};
  return {(ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + start) * QueryHeadsPerKVHead *
              HeadDim,
          ulong(sequence.first_slot) + (ulong(tile) * KVHeads + kv_head) * sequence.split_count,
          sequence.committed_tokens + start, min(SplashAttentionTileRows, rows.rows - start),
          sequence.split_count, true};
}

// A tile of a decode lane's block as a tree (SplashAttentionParams::trees):
// the place in its tree of the tile's first row, and the slot of the block's
// anchor, from which the block's rows' K/V sit at the slots of their rows.
// A prompt's tile has none (null rows) and attends causally.
struct SplashAttentionTree {
  device const SplashTreeRow *rows;
  uint anchor;
};

// The tree of a sequence's tile whose first row is at `first_position`, of
// the command's tree rows (a row each of its packed rows).
inline SplashAttentionTree splash_attention_tree(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 device const SplashTreeRow *tree, uint first_position) {
  if (!params.trees)
    return {nullptr, 0};
  return {tree + rows.first + (first_position - sequence.committed_tokens), sequence.committed_tokens};
}

// The scale of a head's scores, 1/sqrt(HeadDim), as the literal of each head
// dimension the kernels are compiled for.
template <uint HeadDim> constexpr float splash_attention_scale() {
  static_assert(HeadDim == 128 || HeadDim == 256, "a score scale for each compiled head dimension");
  return HeadDim == 256 ? 0.0625f : 0.08838834764831845f;
}

// The sink of a fused row's query head among its group's, or with none a
// logit below every score.
template <uint QueryHeadsPerKVHead> inline float splash_row_sink(uint) { return -INFINITY; }

template <uint QueryHeadsPerKVHead>
inline float splash_row_sink(uint fused_row, device const float *group_sinks) {
  return group_sinks[fused_row % QueryHeadsPerKVHead];
}

// Partials are [slot][fused row][dimension]; statistics are
// [slot][fused row]{max, sum}. The callers lay a sequence's slots out from its
// first_slot as [tile][KV head][part][split], a sparse tile being one part.
// Combines the first `written` splits of one fused row in split order, a
// threadgroup of HeadDim threads, one per output dimension. The statistics
// are shared by all output dimensions: their weights are computed once per
// row, the splits' maxima by the threads at their split's index (written
// never exceeds HeadDim), then each lane streams one dimension of the
// partials; the row's value comes back to each thread, its dimension's, and a
// row past the tile's active rows is zero. A threadgroup owns one fused row,
// so it returns uniformly.
// A layer's learned sinks come as group_sinks, a logit per query head of the
// tile's KV head (its GQA group), and none without: the row's query head's
// sink is one more key, with no value, of the softmax (the scores' scale
// already applied), so it enters the maximum and, after the splits in their
// order, the denominator.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim, class... GroupSinks>
inline bfloat splash_attention_combine_splits(
    device const float *partials, device const float *statistics, uint active_rows, uint written,
    ulong head_slot, uint fused_row, uint thread_index,
    threadgroup float *weights, threadgroup float *group_values,
    GroupSinks... group_sinks) {
  constexpr bool Sinks = sizeof...(GroupSinks) != 0;
  constexpr uint M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint D = HeadDim;
  static_assert(D >= SPLASH_ATTENTION_MAXIMUM_SPLITS, "a thread per split");
  if (fused_row / QueryHeadsPerKVHead >= active_rows)
    return bfloat(0.0f);
  const uint lane = thread_index % 32, sg = thread_index / 32;
  const ulong stat = ((head_slot + thread_index) * M + fused_row) * 2;
  const float maximum = thread_index < written ? statistics[stat] : -INFINITY;
  const float group_maximum = simd_max(maximum);
  if (lane == 0) group_values[sg] = group_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float split_maximum = simd_max(lane < D / 32 ? group_values[lane] : -INFINITY);
  const float sink = splash_row_sink<QueryHeadsPerKVHead>(fused_row, group_sinks...);
  const float row_maximum = Sinks ? max(split_maximum, sink) : split_maximum;
  if (thread_index < written)
    weights[thread_index] = fast::exp(maximum - row_maximum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float numerator = 0.0f, denominator = 0.0f;
  // Keep both accumulations in the original split order. A parallel sum of
  // the denominator changes speculative acceptance on real model prompts.
  for (uint split = 0; split < written; ++split) {
    const float weight = weights[split];
    const ulong stat = ((head_slot + split) * M + fused_row) * 2;
    numerator += weight *
        partials[((head_slot + split) * M + fused_row) * D + thread_index];
    denominator += weight * statistics[stat + 1];
  }
  if constexpr (Sinks)
    denominator += fast::exp(sink - row_maximum);
  return bfloat(denominator > 0.0f ? numerator / denominator : 0.0f);
}
