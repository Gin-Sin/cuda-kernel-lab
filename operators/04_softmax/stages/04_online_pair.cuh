#pragma once

#include <cfloat>

// Online softmax state.  Two partial ranges can be merged without first
// materializing a global maximum: (m, d) represents sum(exp(x - m)).
namespace softmax_stage4 {
struct Pair {
  float m;
  float d;
};

__device__ __forceinline__ Pair merge(Pair a, Pair b) {
  if (a.d == 0.0f) return b;
  if (b.d == 0.0f) return a;
  const float m = fmaxf(a.m, b.m);
  return {m, a.d * expf(a.m - m) + b.d * expf(b.m - m)};
}

__device__ __forceinline__ Pair warp_reduce(Pair v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    Pair other{__shfl_down_sync(0xffffffff, v.m, offset),
               __shfl_down_sync(0xffffffff, v.d, offset)};
    if (lane < offset) v = merge(v, other);
  }
  return v;
}

__global__ void kernel(const float* x, float* y, int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ Pair warp_states[8];
  float values[4];
  Pair state{-FLT_MAX, 0.0f};

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int col = threadIdx.x + k * 256;
    if (col < cols) {
      values[k] = x[static_cast<size_t>(row) * cols + col];
      state = merge(state, Pair{values[k], 1.0f});
    } else {
      values[k] = -FLT_MAX;
    }
  }

  state = warp_reduce(state);
  if ((threadIdx.x & 31) == 0) warp_states[threadIdx.x >> 5] = state;
  __syncthreads();
  if (threadIdx.x < 32) {
    state = threadIdx.x < 8 ? warp_states[threadIdx.x]
                             : Pair{-FLT_MAX, 0.0f};
    state = warp_reduce(state);
    if (threadIdx.x == 0) warp_states[0] = state;
  }
  __syncthreads();

  const Pair total = warp_states[0];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int col = threadIdx.x + k * 256;
    if (col < cols) {
      y[static_cast<size_t>(row) * cols + col] =
          expf(values[k] - total.m) / total.d;
    }
  }
}

inline void launch(const float* x, float* y, int rows, int cols) {
  if (cols > 1024) {
    softmax_stage1::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, 256>>>(x, y, rows, cols);
}
}  // namespace softmax_stage4
