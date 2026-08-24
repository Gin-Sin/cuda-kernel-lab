#pragma once

#include <cuda_runtime.h>

namespace lab {

template <typename T>
struct Sum {
  __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};

template <typename T>
struct ScanPair {
  T inclusive;
  T exclusive;
};

// All lanes named by mask must execute this function. The return value is the
// inclusive prefix within the logical width; unlike a reduction, every lane's
// result is meaningful.
template <typename T, typename Op>
__device__ __forceinline__ T warp_scan_inclusive(T value, Op op,
                                                  unsigned mask,
                                                  int width = 32) {
  const int lane = threadIdx.x & (width - 1);
#pragma unroll
  for (int offset = 1; offset < width; offset <<= 1) {
    const T left = __shfl_up_sync(mask, value, offset, width);
    if (lane >= offset) value = op(left, value);
  }
  return value;
}

// Fixed-size block primitive used by the teaching kernels. Invalid tail
// threads pass identity so all BlockThreads threads still reach both barriers.
// The pair makes inclusive/exclusive semantics explicit at the call site.
template <typename T, int BlockThreads, typename Op>
__device__ __forceinline__ ScanPair<T> block_scan(
    T value, Op op, T identity, bool valid = true) {
  static_assert(BlockThreads % 32 == 0, "full warps required");
  constexpr int kWarps = BlockThreads / 32;
  __shared__ T warp_prefix[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (!valid) value = identity;

  const T warp_inclusive =
      warp_scan_inclusive(value, op, 0xffffffffu);
  if (lane == 31) warp_prefix[warp] = warp_inclusive;
  __syncthreads();

  if (warp == 0) {
    T aggregate = lane < kWarps ? warp_prefix[lane] : identity;
    aggregate = warp_scan_inclusive(aggregate, op, 0xffffffffu);
    if (lane < kWarps) warp_prefix[lane] = aggregate;
  }
  __syncthreads();

  const T warp_offset = warp == 0 ? identity : warp_prefix[warp - 1];
  const T lane_previous = __shfl_up_sync(0xffffffffu, warp_inclusive, 1);
  const T exclusive = lane == 0 ? warp_offset : op(warp_offset, lane_previous);
  return {op(warp_offset, warp_inclusive), exclusive};
}

}  // namespace lab
