#pragma once

#include "scan.cuh"

namespace prefix_sum_stage11 {
constexpr int kThreads = 256;
constexpr int kItems = 4;

__global__ void kernel(const int* x, int* y, int rows) {
  const int row = blockIdx.x;
  const int first = threadIdx.x * kItems;
  const size_t base = static_cast<size_t>(row) * prefix_sum_stage1::kCols;
  int local[kItems];
  local[0] = x[base + first];
#pragma unroll
  for (int i = 1; i < kItems; ++i)
    local[i] = local[i - 1] + x[base + first + i];

  const auto prefix = lab::block_scan<int, kThreads>(
      local[kItems - 1], lab::Sum<int>{}, 0);
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    // Inclusive = exclusive thread offset + inclusive thread-local prefix.
    y[base + first + i] = prefix.exclusive + local[i];
  }
}

inline void launch(const int* x, int* y, int rows, int cols) {
  if (cols != prefix_sum_stage1::kCols) {
    prefix_sum_stage0::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, kThreads>>>(x, y, rows);
}
}  // namespace prefix_sum_stage11
