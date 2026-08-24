#pragma once

// Compose Tensor Cores with CTA-level reuse.  Sixteen warps cover a 64x64
// output tile; for each K=8 slice the CTA loads A[64,8] and B[8,64] once into
// shared memory, so every value feeds four MMA tiles instead of being fetched
// independently by four warps as in stage 11.
namespace gemm_stage12 {
namespace wmma = nvcuda::wmma;

__global__ void kernel(const float* a, const float* b, float* c, int m, int n,
                       int k) {
  __shared__ float as[64][8];
  __shared__ float bs[8][64];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int warp_row = warp >> 2;
  const int warp_col = warp & 3;
  wmma::fragment<wmma::accumulator, 16, 16, 8, float> accum;
  wmma::fill_fragment(accum, 0.0f);

  for (int q0 = 0; q0 < k; q0 += 8) {
    const int ar = tid >> 3;
    const int aq = tid & 7;
    as[ar][aq] = a[static_cast<size_t>(blockIdx.y * 64 + ar) * k + q0 + aq];
    const int bq = tid >> 6;
    const int bc = tid & 63;
    bs[bq][bc] = b[static_cast<size_t>(q0 + bq) * n + blockIdx.x * 64 + bc];
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major>
        af;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major>
        bf;
    wmma::load_matrix_sync(af, &as[warp_row * 16][0], 8);
    wmma::load_matrix_sync(bf, &bs[0][warp_col * 16], 64);
    wmma::mma_sync(accum, af, bf, accum);
    __syncthreads();
  }
  wmma::store_matrix_sync(
      c + static_cast<size_t>(blockIdx.y * 64 + warp_row * 16) * n +
          blockIdx.x * 64 + warp_col * 16,
      accum, n, wmma::mem_row_major);
}

inline void launch(const float* a, const float* b, float* c, int m, int n,
                   int k) {
  if ((m & 63) || (n & 63) || (k & 7)) {
    gemm_stage11::launch(a, b, c, m, n, k);
    return;
  }
  kernel<<<dim3(n / 64, m / 64), 512>>>(a, b, c, m, n, k);
}
}  // namespace gemm_stage12
