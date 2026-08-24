#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace quant_stage1 {

__global__ void per_row_kernel(const __half* x, int8_t* q, float* scales,
                               int cols) {
  const int row = blockIdx.x;
  const size_t base = static_cast<size_t>(row) * cols;
  __shared__ float scratch[256];
  float local = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x)
    local = fmaxf(local, fabsf(__half2float(x[base + col])));
  scratch[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      scratch[threadIdx.x] =
          fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scratch[0] = fmaxf(scratch[0] / 127.0f, 1.0e-8f);
    scales[row] = scratch[0];
  }
  __syncthreads();
  const float inv_scale = 1.0f / scratch[0];
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    int value = __float2int_rn(__half2float(x[base + col]) * inv_scale);
    value = max(-127, min(127, value));
    q[base + col] = static_cast<int8_t>(value);
  }
}

inline void launch(const __half* x, int8_t* q, float* scales, int rows,
                   int cols) {
  per_row_kernel<<<rows, 256>>>(x, q, scales, cols);
}

// A row-major [out_channels, in_features] weight matrix uses the exact same
// reduction axis: one scale for each output channel.
inline void launch_per_output_channel_weight(const __half* weights, int8_t* q,
                                             float* channel_scales,
                                             int out_channels,
                                             int in_features) {
  launch(weights, q, channel_scales, out_channels, in_features);
}

}  // namespace quant_stage1
