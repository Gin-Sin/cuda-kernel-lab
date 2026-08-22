#pragma once

namespace softmax_stage3 {
__device__ __forceinline__ float block_max(float v, float* shared) {
  v = softmax_stage2::warp_max(v);
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
  __syncthreads();
  v = threadIdx.x < 8 ? shared[threadIdx.x] : -FLT_MAX;
  if (threadIdx.x < 32) v = softmax_stage2::warp_max(v);
  if (threadIdx.x == 0) shared[0] = v;
  __syncthreads();
  return shared[0];
}
__device__ __forceinline__ float block_sum(float v, float* shared) {
  v = softmax_stage2::warp_sum(v);
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
  __syncthreads();
  v = threadIdx.x < 8 ? shared[threadIdx.x] : 0.0f;
  if (threadIdx.x < 32) v = softmax_stage2::warp_sum(v);
  if (threadIdx.x == 0) shared[0] = v;
  __syncthreads();
  return shared[0];
}
__global__ void kernel(const float* x, float* y, int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float shared[8];
  float values[4];
  float m = -FLT_MAX;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = threadIdx.x + k * 256;
    values[k] = j < cols ? x[static_cast<size_t>(row) * cols + j] : -FLT_MAX;
    m = fmaxf(m, values[k]);
  }
  m = block_max(m, shared);
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) sum += values[k] == -FLT_MAX ? 0.0f : expf(values[k] - m);
  sum = block_sum(sum, shared);
  const float inv = 1.0f / sum;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = threadIdx.x + k * 256;
    if (j < cols) y[static_cast<size_t>(row) * cols + j] = expf(values[k] - m) * inv;
  }
}
inline void launch(const float* x, float* y, int rows, int cols) {
  if (cols > 1024) { softmax_stage1::launch(x, y, rows, cols); return; }
  kernel<<<rows, 256>>>(x, y, rows, cols);
}
}  // namespace softmax_stage3

