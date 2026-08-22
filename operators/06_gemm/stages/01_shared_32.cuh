#pragma once

namespace gemm_stage1 {
__global__ void kernel(const float* a, const float* b, float* c, int m, int n, int k) {
  __shared__ float as[32][32];
  __shared__ float bs[32][32];
  const int row = blockIdx.y * 32 + threadIdx.y;
  const int col = blockIdx.x * 32 + threadIdx.x;
  float sum = 0.0f;
  for (int tile = 0; tile < k; tile += 32) {
    as[threadIdx.y][threadIdx.x] = row < m && tile + threadIdx.x < k ? a[static_cast<size_t>(row) * k + tile + threadIdx.x] : 0.0f;
    bs[threadIdx.y][threadIdx.x] = tile + threadIdx.y < k && col < n ? b[static_cast<size_t>(tile + threadIdx.y) * n + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 32; ++p) sum += as[threadIdx.y][p] * bs[p][threadIdx.x];
    __syncthreads();
  }
  if (row < m && col < n) c[static_cast<size_t>(row) * n + col] = sum;
}
inline void launch(const float* a, const float* b, float* c, int m, int n, int k) {
  kernel<<<dim3((n + 31) / 32, (m + 31) / 32), dim3(32, 32)>>>(a, b, c, m, n, k);
}
}  // namespace gemm_stage1

