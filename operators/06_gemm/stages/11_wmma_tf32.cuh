#pragma once

#include <mma.h>

// First Tensor Core stage.  It deliberately changes the numerical contract to
// TF32 inputs with FP32 accumulation and is therefore reported under a separate
// boundary/roof from stages 00--10.  Four independent warps compute four 16x16
// output tiles; no shared-memory pipeline is hidden in this step.
namespace gemm_stage11 {
namespace wmma = nvcuda::wmma;
constexpr int kWarpsPerBlock = 4;

__global__ void kernel(const float* a, const float* b, float* c, int m, int n,
                       int k, int tiles_x, int total_tiles) {
  const int warp = threadIdx.x >> 5;
  const int tile_id = blockIdx.x * kWarpsPerBlock + warp;
  if (tile_id >= total_tiles) return;
  const int tile_row = tile_id / tiles_x;
  const int tile_col = tile_id % tiles_x;
  wmma::fragment<wmma::accumulator, 16, 16, 8, float> accum;
  wmma::fill_fragment(accum, 0.0f);
  for (int q = 0; q < k; q += 8) {
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major>
        af;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major>
        bf;
    wmma::load_matrix_sync(af, a + static_cast<size_t>(tile_row * 16) * k + q,
                           k);
    wmma::load_matrix_sync(bf, b + static_cast<size_t>(q) * n + tile_col * 16,
                           n);
    wmma::mma_sync(accum, af, bf, accum);
  }
  wmma::store_matrix_sync(
      c + static_cast<size_t>(tile_row * 16) * n + tile_col * 16, accum, n,
      wmma::mem_row_major);
}

inline void launch(const float* a, const float* b, float* c, int m, int n,
                   int k) {
  if ((m & 15) || (n & 15) || (k & 7)) {
    gemm_stage10::launch(a, b, c, m, n, k);
    return;
  }
  const int tiles_x = n / 16;
  const int total_tiles = tiles_x * (m / 16);
  kernel<<<(total_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock,
           kWarpsPerBlock * 32>>>(a, b, c, m, n, k, tiles_x, total_tiles);
}
}  // namespace gemm_stage11
