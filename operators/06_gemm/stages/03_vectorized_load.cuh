#pragma once

namespace gemm_stage3 {
__global__ void kernel(const float* a, const float* b, float* c, int m, int n, int k) {
  __shared__ float as[64][17];
  __shared__ float bs[16][65];
  const int tid = threadIdx.y * 16 + threadIdx.x;
  float acc[4][4] = {};
  for (int tile = 0; tile < k; tile += 16) {
    for (int v = tid; v < 64 * 4; v += 256) {
      const int r = v / 4, q4 = (v % 4) * 4;
      const int gr = blockIdx.y * 64 + r;
      float4 x = make_float4(0, 0, 0, 0);
      if (gr < m && tile + q4 + 3 < k) x = *reinterpret_cast<const float4*>(&a[static_cast<size_t>(gr) * k + tile + q4]);
      as[r][q4] = x.x; as[r][q4 + 1] = x.y; as[r][q4 + 2] = x.z; as[r][q4 + 3] = x.w;
    }
    for (int v = tid; v < 16 * 16; v += 256) {
      const int q = v / 16, c4 = (v % 16) * 4;
      const int gc = blockIdx.x * 64 + c4;
      float4 x = make_float4(0, 0, 0, 0);
      if (tile + q < k && gc + 3 < n) x = *reinterpret_cast<const float4*>(&b[static_cast<size_t>(tile + q) * n + gc]);
      bs[q][c4] = x.x; bs[q][c4 + 1] = x.y; bs[q][c4 + 2] = x.z; bs[q][c4 + 3] = x.w;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] += as[threadIdx.y * 4 + i][q] * bs[q][threadIdx.x * 4 + j];
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = blockIdx.y * 64 + threadIdx.y * 4 + i;
      const int col = blockIdx.x * 64 + threadIdx.x * 4 + j;
      if (row < m && col < n) c[static_cast<size_t>(row) * n + col] = acc[i][j];
    }
}
inline void launch(const float* a, const float* b, float* c, int m, int n, int k) {
  if ((n | k) & 3) { gemm_stage2::launch(a, b, c, m, n, k); return; }
  kernel<<<dim3((n + 63) / 64, (m + 63) / 64), dim3(16, 16)>>>(a, b, c, m, n, k);
}
}  // namespace gemm_stage3

