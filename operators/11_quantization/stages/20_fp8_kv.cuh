#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp8.hpp>
#include <cuda_runtime.h>

#include <algorithm>

namespace quant_fp8_kv {

constexpr float kE4m3Max = 448.0f;

__device__ __forceinline__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
  return value;
}

__global__ void thread_per_vector(const __half* x, __nv_fp8_e4m3* q,
                                  float* scales, int vectors, int dim) {
  for (int vector = blockIdx.x * blockDim.x + threadIdx.x; vector < vectors;
       vector += blockDim.x * gridDim.x) {
    const size_t base = static_cast<size_t>(vector) * dim;
    float amax = 0.0f;
    for (int i = 0; i < dim; ++i)
      amax = fmaxf(amax, fabsf(__half2float(x[base + i])));
    const float scale = fmaxf(amax / kE4m3Max, 1.0e-8f);
    scales[vector] = scale;
    for (int i = 0; i < dim; ++i)
      q[base + i] = __nv_fp8_e4m3(__half2float(x[base + i]) / scale);
  }
}

__global__ void warp_scalar(const __half* x, __nv_fp8_e4m3* q,
                            float* scales, int vectors, int dim) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int vector = blockIdx.x * 8 + warp;
  if (vector >= vectors) return;
  const size_t base = static_cast<size_t>(vector) * dim;
  float amax = 0.0f;
  for (int i = lane; i < dim; i += 32)
    amax = fmaxf(amax, fabsf(__half2float(x[base + i])));
  amax = warp_max(amax);
  const float scale = fmaxf(__shfl_sync(0xffffffff, amax, 0) / kE4m3Max,
                            1.0e-8f);
  if (lane == 0) scales[vector] = scale;
  for (int i = lane; i < dim; i += 32)
    q[base + i] = __nv_fp8_e4m3(__half2float(x[base + i]) / scale);
}

__global__ void warp_half2(const __half* x, __nv_fp8_e4m3* q, float* scales,
                           int vectors, int dim) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int vector = blockIdx.x * 8 + warp;
  if (vector >= vectors) return;
  const size_t base = static_cast<size_t>(vector) * dim;
  float amax = 0.0f;
  for (int i = lane * 2; i < dim; i += 64) {
    const float2 pair = __half22float2(
        reinterpret_cast<const __half2*>(x + base + i)[0]);
    amax = fmaxf(amax, fmaxf(fabsf(pair.x), fabsf(pair.y)));
  }
  amax = warp_max(amax);
  const float scale = fmaxf(__shfl_sync(0xffffffff, amax, 0) / kE4m3Max,
                            1.0e-8f);
  if (lane == 0) scales[vector] = scale;
  const __half2 inv = __float2half2_rn(1.0f / scale);
  for (int i = lane * 2; i < dim; i += 64) {
    const __half2 pair = reinterpret_cast<const __half2*>(x + base + i)[0];
    reinterpret_cast<__nv_fp8x2_e4m3*>(q + base + i)[0] =
        __nv_fp8x2_e4m3(__hmul2(pair, inv));
  }
}

inline void launch_thread(const __half* x, __nv_fp8_e4m3* q, float* scales,
                          int vectors, int dim) {
  thread_per_vector<<<std::min((vectors + 255) / 256, 65535), 256>>>(
      x, q, scales, vectors, dim);
}

inline void launch_warp(const __half* x, __nv_fp8_e4m3* q, float* scales,
                        int vectors, int dim) {
  warp_scalar<<<(vectors + 7) / 8, 256>>>(x, q, scales, vectors, dim);
}

inline void launch_half2(const __half* x, __nv_fp8_e4m3* q, float* scales,
                         int vectors, int dim) {
  warp_half2<<<(vectors + 7) / 8, 256>>>(x, q, scales, vectors, dim);
}

}  // namespace quant_fp8_kv
