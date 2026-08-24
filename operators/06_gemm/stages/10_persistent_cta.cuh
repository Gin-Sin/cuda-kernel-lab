#pragma once

// Reuse the stage-03 arithmetic tile but replace one-CTA-per-output-tile with a
// persistent tile scheduler.  A bounded set of CTAs walks the logical tile
// space, making scheduling a controlled experiment before tensor/TMA changes.
namespace gemm_stage10 {
__global__ void kernel(const float* a, const float* b, float* c, int m, int n,
                       int k, int tiles_x, int total_tiles) {
  __shared__ float as[64][17];
  __shared__ float bs[16][65];
  const int tid = threadIdx.y * 16 + threadIdx.x;
  for (int tile_id = blockIdx.x; tile_id < total_tiles;
       tile_id += gridDim.x) {
    const int block_x = tile_id % tiles_x;
    const int block_y = tile_id / tiles_x;
    float acc[4][4] = {};
    for (int ktile = 0; ktile < k; ktile += 16) {
      for (int v = tid; v < 64 * 4; v += 256) {
        const int r = v / 4, q4 = (v % 4) * 4;
        const int gr = block_y * 64 + r;
        float4 x = make_float4(0, 0, 0, 0);
        if (gr < m && ktile + q4 + 3 < k) {
          x = *reinterpret_cast<const float4*>(
              &a[static_cast<size_t>(gr) * k + ktile + q4]);
        }
        as[r][q4] = x.x;
        as[r][q4 + 1] = x.y;
        as[r][q4 + 2] = x.z;
        as[r][q4 + 3] = x.w;
      }
      for (int v = tid; v < 16 * 16; v += 256) {
        const int q = v / 16, c4 = (v % 16) * 4;
        const int gc = block_x * 64 + c4;
        float4 x = make_float4(0, 0, 0, 0);
        if (ktile + q < k && gc + 3 < n) {
          x = *reinterpret_cast<const float4*>(
              &b[static_cast<size_t>(ktile + q) * n + gc]);
        }
        bs[q][c4] = x.x;
        bs[q][c4 + 1] = x.y;
        bs[q][c4 + 2] = x.z;
        bs[q][c4 + 3] = x.w;
      }
      __syncthreads();
#pragma unroll
      for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            acc[i][j] +=
                as[threadIdx.y * 4 + i][q] * bs[q][threadIdx.x * 4 + j];
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int row = block_y * 64 + threadIdx.y * 4 + i;
        const int col = block_x * 64 + threadIdx.x * 4 + j;
        if (row < m && col < n)
          c[static_cast<size_t>(row) * n + col] = acc[i][j];
      }
    __syncthreads();
  }
}

inline void launch(const float* a, const float* b, float* c, int m, int n,
                   int k) {
  if ((n | k) & 3) {
    gemm_stage2::launch(a, b, c, m, n, k);
    return;
  }
  const int tiles_x = (n + 63) / 64;
  const int total_tiles = tiles_x * ((m + 63) / 64);
  static int persistent_ctas = [] {
    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    return prop.multiProcessorCount * 2;
  }();
  const int blocks = std::min(total_tiles, persistent_ctas);
  kernel<<<blocks, dim3(16, 16)>>>(a, b, c, m, n, k, tiles_x, total_tiles);
}
}  // namespace gemm_stage10
