#pragma once

#include <cub/block/block_radix_sort.cuh>

namespace topk_stage1 {
constexpr int kThreads = 256;
constexpr int kItems = 4;

__global__ void kernel(const float* x, float* values, int* indices, int rows) {
  const int row = blockIdx.x;
  using Sort = cub::BlockRadixSort<float, kThreads, kItems, int>;
  __shared__ typename Sort::TempStorage storage;
  float keys[kItems];
  int payload[kItems];

#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    // Striped loads are coalesced. BlockRadixSort emits blocked, rank order.
    const int col = threadIdx.x + item * kThreads;
    keys[item] = x[static_cast<size_t>(row) * 1024 + col];
    payload[item] = col;
  }
  Sort(storage).SortDescending(keys, payload);

#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int rank = threadIdx.x * kItems + item;
    if (rank < topk_stage0::kTopK) {
      values[static_cast<size_t>(row) * topk_stage0::kTopK + rank] = keys[item];
      indices[static_cast<size_t>(row) * topk_stage0::kTopK + rank] = payload[item];
    }
  }
}

inline void launch(const float* x, float* values, int* indices, int rows,
                   int cols) {
  if (cols != 1024) {
    topk_stage0::launch(x, values, indices, rows, cols);
    return;
  }
  kernel<<<rows, kThreads>>>(x, values, indices, rows);
}
}  // namespace topk_stage1
