#pragma once

#include <cmath>

namespace layernorm_stage0 {
__global__ void kernel(const float* x, const float* gamma, const float* beta,
                       float* y, int rows, int cols, float eps) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* xr = x + static_cast<size_t>(row) * cols;
  float* yr = y + static_cast<size_t>(row) * cols;
  float sum = 0.0f;
  for (int j = 0; j < cols; ++j) sum += xr[j];
  const float mean = sum / cols;
  float var = 0.0f;
  for (int j = 0; j < cols; ++j) {
    const float d = xr[j] - mean;
    var += d * d;
  }
  const float inv = rsqrtf(var / cols + eps);
  for (int j = 0; j < cols; ++j) yr[j] = (xr[j] - mean) * inv * gamma[j] + beta[j];
}
inline void launch(const float* x, const float* gamma, const float* beta,
                   float* y, int rows, int cols, float eps) {
  kernel<<<(rows + 255) / 256, 256>>>(x, gamma, beta, y, rows, cols, eps);
}
}  // namespace layernorm_stage0

