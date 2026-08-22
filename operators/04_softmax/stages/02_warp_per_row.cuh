#pragma once

namespace softmax_stage2 {
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  return v;
}
__global__ void kernel(const float* x, float* y, int rows, int cols) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= rows) return;
  const float* xr = x + static_cast<size_t>(warp) * cols;
  float* yr = y + static_cast<size_t>(warp) * cols;
  float m = -FLT_MAX;
  for (int j = lane; j < cols; j += 32) m = fmaxf(m, xr[j]);
  m = warp_max(m);
  m = __shfl_sync(0xffffffff, m, 0);
  float s = 0.0f;
  for (int j = lane; j < cols; j += 32) s += expf(xr[j] - m);
  s = warp_sum(s);
  const float inv = 1.0f / __shfl_sync(0xffffffff, s, 0);
  for (int j = lane; j < cols; j += 32) yr[j] = expf(xr[j] - m) * inv;
}
inline void launch(const float* x, float* y, int rows, int cols) {
  kernel<<<(rows + 7) / 8, 256>>>(x, y, rows, cols);
}
}  // namespace softmax_stage2

