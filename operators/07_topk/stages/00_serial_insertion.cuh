#pragma once

#include <cfloat>
#include <climits>

namespace topk_stage0 {
constexpr int kTopK = 8;

__device__ __forceinline__ bool better(float a, int ai, float b, int bi) {
  return a > b || (a == b && ai < bi);
}

__device__ __forceinline__ void insert(float value, int index,
                                       float (&best)[kTopK],
                                       int (&best_index)[kTopK]) {
  if (!better(value, index, best[kTopK - 1], best_index[kTopK - 1])) return;
  int pos = kTopK - 1;
#pragma unroll
  for (int i = kTopK - 2; i >= 0; --i) {
    if (better(value, index, best[i], best_index[i])) {
      best[i + 1] = best[i];
      best_index[i + 1] = best_index[i];
      pos = i;
    }
  }
  best[pos] = value;
  best_index[pos] = index;
}

__global__ void kernel(const float* x, float* values, int* indices, int rows,
                       int cols) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float best[kTopK];
  int best_index[kTopK];
#pragma unroll
  for (int i = 0; i < kTopK; ++i) {
    best[i] = -FLT_MAX;
    best_index[i] = INT_MAX;
  }
  const float* row_ptr = x + static_cast<size_t>(row) * cols;
  for (int col = 0; col < cols; ++col) insert(row_ptr[col], col, best, best_index);
#pragma unroll
  for (int i = 0; i < kTopK; ++i) {
    values[static_cast<size_t>(row) * kTopK + i] = best[i];
    indices[static_cast<size_t>(row) * kTopK + i] = best_index[i];
  }
}

inline void launch(const float* x, float* values, int* indices, int rows,
                   int cols) {
  kernel<<<(rows + 255) / 256, 256>>>(x, values, indices, rows, cols);
}
}  // namespace topk_stage0
