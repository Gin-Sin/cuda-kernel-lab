#pragma once

namespace rmsnorm_stage1 {

__global__ void kernel(const __half* x, const __half* residual,
                       const __half* gamma, __half* residual_out, __half* y,
                       int rows, int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const size_t base = static_cast<size_t>(row) * cols;
  __shared__ float partial[256];
  float local = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float z = __half2float(x[base + col]) +
                    __half2float(residual[base + col]);
    residual_out[base + col] = __float2half_rn(z);
    local = fmaf(z, z, local);
  }
  partial[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial[0] / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float z = __half2float(x[base + col]) +
                    __half2float(residual[base + col]);
    y[base + col] =
        __float2half_rn(z * inv_rms * __half2float(gamma[col]));
  }
}

inline void launch(const __half* x, const __half* residual,
                   const __half* gamma, __half* residual_out, __half* y,
                   int rows, int cols, float eps) {
  kernel<<<rows, 256>>>(x, residual, gamma, residual_out, y, rows, cols, eps);
}

}  // namespace rmsnorm_stage1
