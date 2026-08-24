#pragma once

// The B300 shape sweep shows two regimes for N=1024,K=8: the warp k-way merge
// wins while row parallelism is scarce, whereas one-thread-per-row catches up
// once tens of thousands of rows saturate the device.  Dispatch only inside the
// measured range; other column counts retain the general baseline.
namespace topk_stage11 {
constexpr int kWarpMergeMaxRows = 24576;

inline void launch(const float* x, float* values, int* indices, int rows,
                   int cols) {
  if (cols == 1024 && rows <= kWarpMergeMaxRows) {
    topk_stage10::launch(x, values, indices, rows, cols);
  } else {
    topk_stage0::launch(x, values, indices, rows, cols);
  }
}
}  // namespace topk_stage11
