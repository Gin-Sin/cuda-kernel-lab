#pragma once

namespace prefix_sum_stage3 {
__device__ __forceinline__ int warp_inclusive_sum(int value) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int left = __shfl_up_sync(0xffffffff, value, offset);
    if (lane >= offset) value += left;
  }
  return value;
}

__global__ __launch_bounds__(1024) void kernel(const int* x, int* y, int rows) {
  const int row = blockIdx.x;
  const int col = threadIdx.x;
  const int lane = col & 31;
  const int warp = col >> 5;
  __shared__ int warp_prefix[32];
  const size_t index = static_cast<size_t>(row) * prefix_sum_stage1::kCols + col;

  int value = warp_inclusive_sum(x[index]);
  if (lane == 31) warp_prefix[warp] = value;
  __syncthreads();
  if (warp == 0) {
    const int prefix = warp_inclusive_sum(warp_prefix[lane]);
    warp_prefix[lane] = prefix;
  }
  __syncthreads();
  if (warp > 0) value += warp_prefix[warp - 1];
  y[index] = value;
}

inline void launch(const int* x, int* y, int rows, int cols) {
  if (cols != prefix_sum_stage1::kCols) {
    prefix_sum_stage0::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, prefix_sum_stage1::kCols>>>(x, y, rows);
}
}  // namespace prefix_sum_stage3
