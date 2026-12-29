// lisa's: the steps of a kernel that does several kernels' work in one dispatch, where a launch costs more than the work
// between two (HSA). A threadgroup's writes before step_done are visible to the threadgroups past their step_wait for it.
#pragma once
#include "kernels/amd/common/opencl.h"

inline void step_done(global atomic_uint *done, uint tid) {
  card_fence();
  barrier(0);
  if (tid == 0) atomic_fetch_add_explicit(done, 1u, memory_order_relaxed);
}
// Until `groups` threadgroups are done, or some seconds: a wait that cannot end must not hold the GPU.
inline void step_wait(global atomic_uint *done, uint groups, uint tid) {
  if (tid == 0)
    for (uint polls = 0; polls < 1u << 24 && atomic_load_explicit(done, memory_order_relaxed) < groups; ++polls) {}
  barrier(0);
  card_fence();
  __asm__ volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory"); // the fence leaves the scalar cache (GGUF_SHARED_READ)
}
