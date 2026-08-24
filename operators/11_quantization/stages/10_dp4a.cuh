#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace quant_dp4a {

__device__ __forceinline__ int warp_sum(int value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}

__global__ void scalar_mac_kernel(const int8_t* weights, const int8_t* x,
                                  const float* weight_scales,
                                  const float* x_scale, float* y, int k) {
  const int row = blockIdx.x;
  int acc = 0;
  for (int col = threadIdx.x; col < k; col += blockDim.x)
    acc += static_cast<int>(weights[static_cast<size_t>(row) * k + col]) *
           static_cast<int>(x[col]);
  __shared__ int scratch[256];
  scratch[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[row] = scratch[0] * weight_scales[row] * *x_scale;
}

__global__ void dp4a_kernel(const int8_t* weights, const int8_t* x,
                            const float* weight_scales, const float* x_scale,
                            float* y, int rows, int k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  const int* packed_w =
      reinterpret_cast<const int*>(weights + static_cast<size_t>(row) * k);
  const int* packed_x = reinterpret_cast<const int*>(x);
  int acc = 0;
  for (int i = lane; i < k / 4; i += 32)
    acc = __dp4a(packed_w[i], packed_x[i], acc);
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc * weight_scales[row] * *x_scale;
}

inline void launch_scalar(const int8_t* weights, const int8_t* x,
                          const float* weight_scales, const float* x_scale,
                          float* y, int rows, int k) {
  scalar_mac_kernel<<<rows, 256>>>(weights, x, weight_scales, x_scale, y, k);
}

inline void launch_dp4a(const int8_t* weights, const int8_t* x,
                        const float* weight_scales, const float* x_scale,
                        float* y, int rows, int k) {
  dp4a_kernel<<<(rows + 7) / 8, 256>>>(weights, x, weight_scales, x_scale, y,
                                       rows, k);
}

}  // namespace quant_dp4a
