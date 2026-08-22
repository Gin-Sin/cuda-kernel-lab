#pragma once

namespace softmax_stage1 {
__global__ void kernel(const float* x, float* y, int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float* xr = x + static_cast<size_t>(row) * cols;
  float* yr = y + static_cast<size_t>(row) * cols;
  __shared__ float shared[256];
  float local = -FLT_MAX;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) local = fmaxf(local, xr[j]);
  shared[threadIdx.x] = local;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + s]);
    __syncthreads();
  }
  const float m = shared[0];
  local = 0.0f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) local += expf(xr[j] - m);
  shared[threadIdx.x] = local;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = 1.0f / shared[0];
  for (int j = threadIdx.x; j < cols; j += blockDim.x) yr[j] = expf(xr[j] - m) * inv;
}
inline void launch(const float* x, float* y, int rows, int cols) {
  kernel<<<rows, 256>>>(x, y, rows, cols);
}
}  // namespace softmax_stage1

