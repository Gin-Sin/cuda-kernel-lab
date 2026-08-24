#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace quant_stage0 {

__global__ void absmax_kernel(const __half* x, size_t n, float* scale) {
  __shared__ float scratch[256];
  float local = 0.0f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    local = fmaxf(local, fabsf(__half2float(x[i])));
  }
  scratch[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      scratch[threadIdx.x] =
          fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    __syncthreads();
  }
  // absmax is non-negative, so IEEE-754 bit order matches integer bit order.
  if (threadIdx.x == 0)
    atomicMax(reinterpret_cast<unsigned int*>(scale),
              __float_as_uint(scratch[0]));
}

__global__ void finalize_scale_kernel(float* scale) {
  *scale = fmaxf(*scale / 127.0f, 1.0e-8f);
}

__global__ void quantize_kernel(const __half* x, int8_t* q, size_t n,
                                const float* scale) {
  const float inv_scale = 1.0f / *scale;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    int value = __float2int_rn(__half2float(x[i]) * inv_scale);
    value = max(-127, min(127, value));
    q[i] = static_cast<int8_t>(value);
  }
}

inline void launch(const __half* x, int8_t* q, float* scale, int rows,
                   int cols) {
  const size_t n = static_cast<size_t>(rows) * cols;
  const int blocks =
      static_cast<int>(std::min<size_t>((n + 255) / 256, 4096));
  cudaMemsetAsync(scale, 0, sizeof(float));
  absmax_kernel<<<blocks, 256>>>(x, n, scale);
  finalize_scale_kernel<<<1, 1>>>(scale);
  quantize_kernel<<<blocks, 256>>>(x, q, n, scale);
}

}  // namespace quant_stage0
