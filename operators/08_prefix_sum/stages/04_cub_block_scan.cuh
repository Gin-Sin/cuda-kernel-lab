#pragma once

#include <cub/block/block_scan.cuh>

namespace prefix_sum_stage4 {
constexpr int kThreads = 256;
constexpr int kItems = 4;

__global__ void kernel(const int* x, int* y, int rows) {
  const int row = blockIdx.x;
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage storage;
  int items[kItems];
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int col = threadIdx.x * kItems + item;
    items[item] = x[static_cast<size_t>(row) * prefix_sum_stage1::kCols + col];
  }
  Scan(storage).InclusiveSum(items, items);
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int col = threadIdx.x * kItems + item;
    y[static_cast<size_t>(row) * prefix_sum_stage1::kCols + col] = items[item];
  }
}

inline void launch(const int* x, int* y, int rows, int cols) {
  if (cols != prefix_sum_stage1::kCols) {
    prefix_sum_stage0::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, kThreads>>>(x, y, rows);
}
}  // namespace prefix_sum_stage4
