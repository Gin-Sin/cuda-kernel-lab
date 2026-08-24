#pragma once

#include <cuda_fp16.h>

namespace rmsnorm_stage0 {

__global__ void kernel(const __half* x, const __half* residual,
                       const __half* gamma, __half* residual_out, __half* y,
                       int rows, int cols, float eps) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const size_t base = static_cast<size_t>(row) * cols;
  float sumsq = 0.0f;
  for (int col = 0; col < cols; ++col) {
    const float z = __half2float(x[base + col]) +
                    __half2float(residual[base + col]);
    residual_out[base + col] = __float2half_rn(z);
    sumsq = fmaf(z, z, sumsq);
  }
  const float inv_rms = rsqrtf(sumsq / cols + eps);
  for (int col = 0; col < cols; ++col) {
    const float z = __half2float(x[base + col]) +
                    __half2float(residual[base + col]);
    y[base + col] =
        __float2half_rn(z * inv_rms * __half2float(gamma[col]));
  }
}

inline void launch(const __half* x, const __half* residual,
                   const __half* gamma, __half* residual_out, __half* y,
                   int rows, int cols, float eps) {
  constexpr int kThreads = 256;
  kernel<<<(rows + kThreads - 1) / kThreads, kThreads>>>(
      x, residual, gamma, residual_out, y, rows, cols, eps);
}

}  // namespace rmsnorm_stage0
