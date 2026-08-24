#pragma once

namespace topk_stage3 {
__global__ void kernel(const float* x, float* values, int* indices, int rows,
                       int cols) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * topk_stage2::kWarpsPerBlock + warp_in_block;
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
    topk_stage0::insert(row_ptr[col], col, best, best_index);
  }

  // Only the lowest lane of each 2*mask group performs the merge.  All lanes
  // still participate in shuffles, but the number of 8-way insertion merges
  // falls from 32*5 to 16+8+4+2+1.
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
    for (int i = 0; i < topk_stage0::kTopK; ++i) {
      const float peer_value = __shfl_xor_sync(0xffffffff, best[i], mask);
      const int peer_index = __shfl_xor_sync(0xffffffff, best_index[i], mask);
      if ((lane & ((mask << 1) - 1)) == 0) {
        topk_stage0::insert(peer_value, peer_index, best, best_index);
      }
    }
    __syncwarp();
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
  kernel<<<(rows + topk_stage2::kWarpsPerBlock - 1) /
               topk_stage2::kWarpsPerBlock,
           topk_stage2::kWarpsPerBlock * 32>>>(x, values, indices, rows, cols);
}
}  // namespace topk_stage3
