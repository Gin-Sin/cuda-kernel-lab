#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "01_per_row_shared.cuh"

namespace quant_stage2 {

__device__ __forceinline__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
  return value;
}

__device__ __forceinline__ float block_max(float value) {
  __shared__ float warp_values[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_max(value);
  if (lane == 0) warp_values[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = lane < 8 ? warp_values[lane] : 0.0f;
    value = warp_max(value);
    if (lane == 0) warp_values[0] = value;
  }
  __syncthreads();
  return warp_values[0];
}

__global__ void packed_kernel(const __half* x, int8_t* q, float* scales,
                              int cols) {
  const int row = blockIdx.x;
  const int col = threadIdx.x * 4;
  const size_t base = static_cast<size_t>(row) * cols + col;
  const __half2 pair0 = reinterpret_cast<const __half2*>(x + base)[0];
  const __half2 pair1 = reinterpret_cast<const __half2*>(x + base)[1];
  const float2 a = __half22float2(pair0);
  const float2 b = __half22float2(pair1);
  const float local =
      fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
  const float scale = fmaxf(block_max(local) / 127.0f, 1.0e-8f);
  if (threadIdx.x == 0) scales[row] = scale;

  const float values[4] = {a.x, a.y, b.x, b.y};
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int value = __float2int_rn(values[i] / scale);
    value = max(-127, min(127, value));
    packed |= static_cast<uint32_t>(static_cast<uint8_t>(
                  static_cast<int8_t>(value)))
              << (8 * i);
  }
  reinterpret_cast<uint32_t*>(q + base)[0] = packed;
}

inline void launch(const __half* x, int8_t* q, float* scales, int rows,
                   int cols) {
  if (cols != 1024) {
    quant_stage1::launch(x, q, scales, rows, cols);
    return;
  }
  packed_kernel<<<rows, 256>>>(x, q, scales, cols);
}

}  // namespace quant_stage2
