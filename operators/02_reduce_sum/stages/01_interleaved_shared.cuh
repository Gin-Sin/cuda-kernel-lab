#pragma once

namespace reduce_stage1 {
__global__ void partial_kernel(const float* x, float* partial, size_t n) {
  __shared__ float s[256];
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  s[threadIdx.x] = i < n ? x[i] : 0.0f;
  __syncthreads();
  for (int stride = 1; stride < blockDim.x; stride *= 2) {
    if ((threadIdx.x % (2 * stride)) == 0) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}
__global__ void finish_kernel(const float* partial, float* out, int blocks) {
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int i = 0; i < blocks; ++i) sum += partial[i];
    out[0] = sum;
  }
}
inline void launch(const float* x, float* partial, float* out, size_t n, int blocks) {
  partial_kernel<<<blocks, 256>>>(x, partial, n);
  finish_kernel<<<1, 1>>>(partial, out, blocks);
}
}  // namespace reduce_stage1

