#pragma once

namespace layernorm_stage1 {
__global__ void kernel(const float* x, const float* gamma, const float* beta,
                       float* y, int rows, int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float sum_s[256];
  __shared__ float sq_s[256];
  float sum = 0.0f, sq = 0.0f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const float v = x[static_cast<size_t>(row) * cols + j];
    sum += v;
    sq += v * v;
  }
  sum_s[threadIdx.x] = sum; sq_s[threadIdx.x] = sq;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) { sum_s[threadIdx.x] += sum_s[threadIdx.x + s]; sq_s[threadIdx.x] += sq_s[threadIdx.x + s]; }
    __syncthreads();
  }
  const float mean = sum_s[0] / cols;
  const float inv = rsqrtf(fmaxf(sq_s[0] / cols - mean * mean, 0.0f) + eps);
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const size_t i = static_cast<size_t>(row) * cols + j;
    y[i] = (x[i] - mean) * inv * gamma[j] + beta[j];
  }
}
inline void launch(const float* x, const float* gamma, const float* beta,
                   float* y, int rows, int cols, float eps) {
  kernel<<<rows, 256>>>(x, gamma, beta, y, rows, cols, eps);
}
}  // namespace layernorm_stage1

