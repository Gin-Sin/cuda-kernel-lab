#pragma once

namespace topk_stage2 {
constexpr int kWarpsPerBlock = 8;

__device__ __forceinline__ void merge_candidate(float value, int index,
                                                float (&best)[topk_stage0::kTopK],
                                                int (&best_index)[topk_stage0::kTopK]) {
  topk_stage0::insert(value, index, best, best_index);
}

__global__ void kernel(const float* x, float* values, int* indices, int rows,
                       int cols) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + warp_in_block;
  if (row >= rows) return;

  float best[topk_stage0::kTopK];
  int best_index[topk_stage0::kTopK];
#pragma unroll
  for (int i = 0; i < topk_stage0::kTopK; ++i) {
    best[i] = -FLT_MAX;
    best_index[i] = INT_MAX;
  }
  const float* row_ptr = x + static_cast<size_t>(row) * cols;
  for (int col = lane; col < cols; col += 32) {
    merge_candidate(row_ptr[col], col, best, best_index);
  }

  // Butterfly doubles the represented lane group at every step.  After five
  // merges every lane owns the same row-wise Top-8; lane 0 writes it out.
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float peer_values[topk_stage0::kTopK];
    int peer_indices[topk_stage0::kTopK];
#pragma unroll
    for (int i = 0; i < topk_stage0::kTopK; ++i) {
      peer_values[i] = __shfl_xor_sync(0xffffffff, best[i], mask);
      peer_indices[i] = __shfl_xor_sync(0xffffffff, best_index[i], mask);
    }
#pragma unroll
    for (int i = 0; i < topk_stage0::kTopK; ++i) {
      merge_candidate(peer_values[i], peer_indices[i], best, best_index);
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < topk_stage0::kTopK; ++i) {
      values[static_cast<size_t>(row) * topk_stage0::kTopK + i] = best[i];
      indices[static_cast<size_t>(row) * topk_stage0::kTopK + i] = best_index[i];
    }
  }
}

inline void launch(const float* x, float* values, int* indices, int rows,
                   int cols) {
  kernel<<<(rows + kWarpsPerBlock - 1) / kWarpsPerBlock,
           kWarpsPerBlock * 32>>>(x, values, indices, rows, cols);
}
}  // namespace topk_stage2
