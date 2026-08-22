#pragma once

namespace layernorm_stage3 {
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float block_sum(float v, float* shared) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
  __syncthreads();
  v = threadIdx.x < 8 ? shared[threadIdx.x] : 0.0f;
  if (threadIdx.x < 32) v = warp_sum(v);
  if (threadIdx.x == 0) shared[0] = v;
  __syncthreads();
  return shared[0];
}
__global__ void kernel(const float4* x, const float4* gamma, const float4* beta,
                       float4* y, int rows, int cols4, float eps) {
  const int row = blockIdx.x;
  __shared__ float shared[8];
  float sum = 0.0f, sq = 0.0f;
  for (int j = threadIdx.x; j < cols4; j += blockDim.x) {
    const float4 v = x[static_cast<size_t>(row) * cols4 + j];
    sum += v.x + v.y + v.z + v.w;
    sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  sum = block_sum(sum, shared);
  sq = block_sum(sq, shared);
  const float mean = sum / (cols4 * 4);
  const float inv = rsqrtf(fmaxf(sq / (cols4 * 4) - mean * mean, 0.0f) + eps);
  for (int j = threadIdx.x; j < cols4; j += blockDim.x) {
    const size_t i = static_cast<size_t>(row) * cols4 + j;
    const float4 v = x[i], g = gamma[j], b = beta[j];
    y[i] = make_float4((v.x - mean) * inv * g.x + b.x,
                       (v.y - mean) * inv * g.y + b.y,
                       (v.z - mean) * inv * g.z + b.z,
                       (v.w - mean) * inv * g.w + b.w);
  }
}
inline void launch(const float* x, const float* gamma, const float* beta,
                   float* y, int rows, int cols, float eps) {
  if (cols % 4) { layernorm_stage2::launch(x, gamma, beta, y, rows, cols, eps); return; }
  kernel<<<rows, 256>>>(reinterpret_cast<const float4*>(x),
                        reinterpret_cast<const float4*>(gamma),
                        reinterpret_cast<const float4*>(beta),
                        reinterpret_cast<float4*>(y), rows, cols / 4, eps);
}
}  // namespace layernorm_stage3

