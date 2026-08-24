#pragma once

// A transparent counterpart to CUB BlockScan: 256 threads own four contiguous
// items each, build local prefixes in registers, scan thread totals through a
// two-level warp hierarchy, then add the exclusive thread offset.
namespace prefix_sum_stage10 {
constexpr int kThreads = 256;
constexpr int kItems = 4;

__global__ void kernel(const int* x, int* y, int rows) {
  const int row = blockIdx.x;
  const int base_col = threadIdx.x * kItems;
  const size_t base = static_cast<size_t>(row) * prefix_sum_stage1::kCols;
  int values[kItems];
  values[0] = x[base + base_col];
#pragma unroll
  for (int i = 1; i < kItems; ++i)
    values[i] = values[i - 1] + x[base + base_col + i];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  __shared__ int warp_totals[8];
  const int thread_total = values[kItems - 1];
  const int warp_inclusive = prefix_sum_stage3::warp_inclusive_sum(thread_total);
  if (lane == 31) warp_totals[warp] = warp_inclusive;
  __syncthreads();
  if (warp == 0) {
    int total = lane < 8 ? warp_totals[lane] : 0;
    total = prefix_sum_stage3::warp_inclusive_sum(total);
    if (lane < 8) warp_totals[lane] = total;
  }
  __syncthreads();
  const int warp_offset = warp == 0 ? 0 : warp_totals[warp - 1];
  const int thread_offset = warp_inclusive - thread_total + warp_offset;
#pragma unroll
  for (int i = 0; i < kItems; ++i)
    y[base + base_col + i] = values[i] + thread_offset;
}

inline void launch(const int* x, int* y, int rows, int cols) {
  if (cols != prefix_sum_stage1::kCols) {
    prefix_sum_stage0::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, kThreads>>>(x, y, rows);
}
}  // namespace prefix_sum_stage10
