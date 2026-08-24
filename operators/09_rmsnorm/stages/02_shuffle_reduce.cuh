#pragma once

namespace rmsnorm_stage2 {

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}

__device__ __forceinline__ float block_sum(float value) {
  __shared__ float warp_totals[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_sum(value);
  if (lane == 0) warp_totals[warp] = value;
  __syncthreads();
  value = threadIdx.x < 8 ? warp_totals[lane] : 0.0f;
  if (warp == 0) value = warp_sum(value);
  if (threadIdx.x == 0) warp_totals[0] = value;
  __syncthreads();
  return warp_totals[0];
}

__global__ void kernel(const __half* x, const __half* residual,
                       const __half* gamma, __half* residual_out, __half* y,
                       int rows, int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const size_t base = static_cast<size_t>(row) * cols;
  float sumsq = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float z = __half2float(x[base + col]) +
                    __half2float(residual[base + col]);
    residual_out[base + col] = __float2half_rn(z);
    sumsq = fmaf(z, z, sumsq);
  }
  sumsq = block_sum(sumsq);
  const float inv_rms = rsqrtf(sumsq / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float z = __half2float(x[base + col]) +
                    __half2float(residual[base + col]);
    y[base + col] =
        __float2half_rn(z * inv_rms * __half2float(gamma[col]));
  }
}

inline void launch(const __half* x, const __half* residual,
                   const __half* gamma, __half* residual_out, __half* y,
                   int rows, int cols, float eps) {
  kernel<<<rows, 256>>>(x, residual, gamma, residual_out, y, rows, cols, eps);
}

}  // namespace rmsnorm_stage2
