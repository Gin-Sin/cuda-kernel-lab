#pragma once

namespace topk_stage4 {
constexpr int kThreadsPerRow = 16;
constexpr int kThreads = 128;
constexpr int kRowsPerBlock = kThreads / kThreadsPerRow;

__global__ void kernel(const float4* x, float* values, int* indices, int rows) {
  const int group_lane = threadIdx.x & (kThreadsPerRow - 1);
  const int group = threadIdx.x / kThreadsPerRow;
  const int row = blockIdx.x * kRowsPerBlock + group;
  const unsigned group_mask =
      0x0000ffffu << ((threadIdx.x & 31) >= kThreadsPerRow ? 16 : 0);
  if (row >= rows) return;

  float best[topk_stage0::kTopK];
  int best_index[topk_stage0::kTopK];
#pragma unroll
  for (int i = 0; i < topk_stage0::kTopK; ++i) {
    best[i] = -FLT_MAX;
    best_index[i] = INT_MAX;
  }

  const float4* row_ptr = x + static_cast<size_t>(row) * 256;
  for (int vec_col = group_lane; vec_col < 256; vec_col += kThreadsPerRow) {
    const float4 v = row_ptr[vec_col];
    const int base = vec_col * 4;
    topk_stage0::insert(v.x, base, best, best_index);
    topk_stage0::insert(v.y, base + 1, best, best_index);
    topk_stage0::insert(v.z, base + 2, best, best_index);
    topk_stage0::insert(v.w, base + 3, best, best_index);
  }

#pragma unroll
  for (int mask = 1; mask < kThreadsPerRow; mask <<= 1) {
#pragma unroll
    for (int i = 0; i < topk_stage0::kTopK; ++i) {
      const float peer_value =
          __shfl_xor_sync(group_mask, best[i], mask, kThreadsPerRow);
      const int peer_index =
          __shfl_xor_sync(group_mask, best_index[i], mask, kThreadsPerRow);
      if ((group_lane & ((mask << 1) - 1)) == 0) {
        topk_stage0::insert(peer_value, peer_index, best, best_index);
      }
    }
    __syncwarp(group_mask);
  }

  if (group_lane == 0) {
#pragma unroll
    for (int i = 0; i < topk_stage0::kTopK; ++i) {
      values[static_cast<size_t>(row) * topk_stage0::kTopK + i] = best[i];
      indices[static_cast<size_t>(row) * topk_stage0::kTopK + i] = best_index[i];
    }
  }
}

inline void launch(const float* x, float* values, int* indices, int rows,
                   int cols) {
  if (cols != 1024) {
    topk_stage3::launch(x, values, indices, rows, cols);
    return;
  }
  kernel<<<(rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads>>>(
      reinterpret_cast<const float4*>(x), values, indices, rows);
}
}  // namespace topk_stage4
