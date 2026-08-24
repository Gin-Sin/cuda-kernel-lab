#pragma once

// The logical tile stays 32 x 32.  Instead of changing its pitch to 33, map
// logical (row, col) to physical (row, col ^ row).  For a column access the
// 32 lanes then land in 32 distinct banks, while the inverse mapping is the
// same XOR.  This is an alternative to padding, not an automatic speedup.
namespace transpose_stage3 {
__device__ __forceinline__ int swizzle_col(int row, int col) {
  return col ^ row;
}

__global__ void kernel(const float* in, float* out, int rows, int cols) {
  __shared__ float tile[32][32];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int logical_row = threadIdx.y + j;
    if (x < cols && y + j < rows) {
      tile[logical_row][swizzle_col(logical_row, threadIdx.x)] =
          in[static_cast<size_t>(y + j) * cols + x];
    }
  }
  __syncthreads();

  x = blockIdx.y * 32 + threadIdx.x;
  y = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int logical_col = threadIdx.y + j;
    if (x < rows && y + j < cols) {
      out[static_cast<size_t>(y + j) * rows + x] =
          tile[threadIdx.x][swizzle_col(threadIdx.x, logical_col)];
    }
  }
}

inline void launch(const float* in, float* out, int rows, int cols) {
  kernel<<<dim3((cols + 31) / 32, (rows + 31) / 32), dim3(32, 8)>>>(
      in, out, rows, cols);
}
}  // namespace transpose_stage3
