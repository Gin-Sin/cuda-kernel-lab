#pragma once

#include <cfloat>

namespace softmax_stage0 {
__global__ void kernel(const float* x, float* y, int rows, int cols) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* xr = x + static_cast<size_t>(row) * cols;
  float* yr = y + static_cast<size_t>(row) * cols;
  float m = -FLT_MAX;
  for (int j = 0; j < cols; ++j) m = fmaxf(m, xr[j]);
  float s = 0.0f;
  for (int j = 0; j < cols; ++j) s += expf(xr[j] - m);
  for (int j = 0; j < cols; ++j) yr[j] = expf(xr[j] - m) / s;
}
inline void launch(const float* x, float* y, int rows, int cols) {
  kernel<<<(rows + 255) / 256, 256>>>(x, y, rows, cols);
}
}  // namespace softmax_stage0

