#pragma once

// Shape-specialized reload policy for N <= 1024: each thread keeps at most
// one float4 of X live across the statistics reduction.  This removes the
// second HBM read of X at the cost of four extra registers per active thread.
namespace layernorm_stage4 {
__global__ void kernel(const float4* x, const float4* gamma,
                       const float4* beta, float4* y, int rows, int cols4,
                       float eps) {
  const int row = blockIdx.x;
  const int j = threadIdx.x;
  __shared__ float shared[8];

  const bool valid = j < cols4;
  const float4 v = valid ? x[static_cast<size_t>(row) * cols4 + j]
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float sum = v.x + v.y + v.z + v.w;
  float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  sum = layernorm_stage3::block_sum(sum, shared);
  sq = layernorm_stage3::block_sum(sq, shared);

  const float count = static_cast<float>(cols4 * 4);
  const float mean = sum / count;
  const float inv = rsqrtf(fmaxf(sq / count - mean * mean, 0.0f) + eps);
  if (valid) {
    const float4 g = gamma[j];
    const float4 b = beta[j];
    y[static_cast<size_t>(row) * cols4 + j] =
        make_float4((v.x - mean) * inv * g.x + b.x,
                    (v.y - mean) * inv * g.y + b.y,
                    (v.z - mean) * inv * g.z + b.z,
                    (v.w - mean) * inv * g.w + b.w);
  }
}

inline void launch(const float* x, const float* gamma, const float* beta,
                   float* y, int rows, int cols, float eps) {
  if (cols % 4 != 0 || cols > 1024) {
    layernorm_stage3::launch(x, gamma, beta, y, rows, cols, eps);
    return;
  }
  kernel<<<rows, 256>>>(reinterpret_cast<const float4*>(x),
                        reinterpret_cast<const float4*>(gamma),
                        reinterpret_cast<const float4*>(beta),
                        reinterpret_cast<float4*>(y), rows, cols / 4, eps);
}
}  // namespace layernorm_stage4
