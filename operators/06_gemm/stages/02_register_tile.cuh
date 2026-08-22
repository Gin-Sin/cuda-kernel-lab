#pragma once

namespace gemm_stage2 {
__global__ void kernel(const float* a, const float* b, float* c, int m, int n, int k) {
  __shared__ float as[64][17];
  __shared__ float bs[16][65];
  const int tid = threadIdx.y * 16 + threadIdx.x;
  float acc[4][4] = {};
  for (int tile = 0; tile < k; tile += 16) {
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      const int r = idx / 16, q = idx % 16;
      const int gr = blockIdx.y * 64 + r, gk = tile + q;
      as[r][q] = gr < m && gk < k ? a[static_cast<size_t>(gr) * k + gk] : 0.0f;
    }
    for (int idx = tid; idx < 16 * 64; idx += 256) {
      const int q = idx / 64, col = idx % 64;
      const int gk = tile + q, gc = blockIdx.x * 64 + col;
      bs[q][col] = gk < k && gc < n ? b[static_cast<size_t>(gk) * n + gc] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 16; ++q) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] += as[threadIdx.y * 4 + i][q] * bs[q][threadIdx.x * 4 + j];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = blockIdx.y * 64 + threadIdx.y * 4 + i;
      const int col = blockIdx.x * 64 + threadIdx.x * 4 + j;
      if (row < m && col < n) c[static_cast<size_t>(row) * n + col] = acc[i][j];
    }
  }
}
inline void launch(const float* a, const float* b, float* c, int m, int n, int k) {
  kernel<<<dim3((n + 63) / 64, (m + 63) / 64), dim3(16, 16)>>>(a, b, c, m, n, k);
}
}  // namespace gemm_stage2

