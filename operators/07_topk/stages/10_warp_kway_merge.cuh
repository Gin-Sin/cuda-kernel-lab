#pragma once

// Each lane keeps a sorted local Top-8.  The warp then performs an 8-step
// k-way merge over the 32 lane heads: each output needs one warp argmax instead
// of repeatedly inserting every peer's eight candidates.  This preserves the
// exact value/index tie rule and is substantially closer to a selection network
// than a full sort.
namespace topk_stage10 {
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

  int cursor = 0;
#pragma unroll
  for (int out_k = 0; out_k < topk_stage0::kTopK; ++out_k) {
    float winner_value = cursor < topk_stage0::kTopK ? best[cursor] : -FLT_MAX;
    int winner_index = cursor < topk_stage0::kTopK ? best_index[cursor] : INT_MAX;
    int winner_lane = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float peer_value =
          __shfl_down_sync(0xffffffff, winner_value, offset);
      const int peer_index =
          __shfl_down_sync(0xffffffff, winner_index, offset);
      const int peer_lane = __shfl_down_sync(0xffffffff, winner_lane, offset);
      if (lane + offset < 32 &&
          topk_stage0::better(peer_value, peer_index, winner_value,
                              winner_index)) {
        winner_value = peer_value;
        winner_index = peer_index;
        winner_lane = peer_lane;
      }
    }
    winner_lane = __shfl_sync(0xffffffff, winner_lane, 0);
    if (lane == 0) {
      values[static_cast<size_t>(row) * topk_stage0::kTopK + out_k] =
          winner_value;
      indices[static_cast<size_t>(row) * topk_stage0::kTopK + out_k] =
          winner_index;
    }
    if (lane == winner_lane) ++cursor;
  }
}

inline void launch(const float* x, float* values, int* indices, int rows,
                   int cols) {
  kernel<<<(rows + topk_stage2::kWarpsPerBlock - 1) /
               topk_stage2::kWarpsPerBlock,
           topk_stage2::kWarpsPerBlock * 32>>>(x, values, indices, rows, cols);
}
}  // namespace topk_stage10
