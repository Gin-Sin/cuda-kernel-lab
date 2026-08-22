#pragma once

namespace layernorm_stage2 {
__device__ __forceinline__ void combine(float& mean_a, float& m2_a, int& count_a,
                                        float mean_b, float m2_b, int count_b) {
  if (count_b == 0) return;
  if (count_a == 0) { mean_a = mean_b; m2_a = m2_b; count_a = count_b; return; }
  const float delta = mean_b - mean_a;
  const int count = count_a + count_b;
  mean_a += delta * (static_cast<float>(count_b) / count);
  m2_a += m2_b + delta * delta * (static_cast<float>(count_a) * count_b / count);
  count_a = count;
}
__global__ void kernel(const float* x, const float* gamma, const float* beta,
                       float* y, int rows, int cols, float eps) {
  const int row = blockIdx.x;
  __shared__ float means[256];
  __shared__ float m2s[256];
  __shared__ int counts[256];
  float mean = 0.0f, m2 = 0.0f;
  int count = 0;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const float v = x[static_cast<size_t>(row) * cols + j];
    ++count;
    const float delta = v - mean;
    mean += delta / count;
    m2 += delta * (v - mean);
  }
  means[threadIdx.x] = mean; m2s[threadIdx.x] = m2; counts[threadIdx.x] = count;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) combine(means[threadIdx.x], m2s[threadIdx.x], counts[threadIdx.x],
                                 means[threadIdx.x + s], m2s[threadIdx.x + s], counts[threadIdx.x + s]);
    __syncthreads();
  }
  const float inv = rsqrtf(m2s[0] / counts[0] + eps);
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const size_t i = static_cast<size_t>(row) * cols + j;
    y[i] = (x[i] - means[0]) * inv * gamma[j] + beta[j];
  }
}
inline void launch(const float* x, const float* gamma, const float* beta,
                   float* y, int rows, int cols, float eps) {
  kernel<<<rows, 256>>>(x, gamma, beta, y, rows, cols, eps);
}
}  // namespace layernorm_stage2

