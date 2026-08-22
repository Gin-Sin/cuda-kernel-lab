#pragma once

namespace reduce_stage3 {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffff, v, offset);
  return v;
}
__global__ void partial_kernel(const float4* x, float* partial, size_t n4) {
  float sum = 0.0f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n4; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const float4 v = x[i];
    sum += v.x + v.y + v.z + v.w;
  }
  sum = warp_sum(sum);
  __shared__ float warp_sums[8];
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float block_sum = threadIdx.x < 8 ? warp_sums[threadIdx.x] : 0.0f;
    block_sum = warp_sum(block_sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = block_sum;
  }
}
inline void launch(const float* x, float* partial, float* out, size_t n, int blocks) {
  partial_kernel<<<blocks, 256>>>(reinterpret_cast<const float4*>(x), partial, n / 4);
  reduce_stage1::finish_kernel<<<1, 1>>>(partial, out, blocks);
}
}  // namespace reduce_stage3

