#pragma once

namespace prefix_sum_stage1 {
constexpr int kCols = 1024;

__global__ void kernel(const int* x, int* y, int rows) {
  const int row = blockIdx.x;
  __shared__ int buffer[2][kCols];
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int col = threadIdx.x + item * blockDim.x;
    buffer[0][col] = x[static_cast<size_t>(row) * kCols + col];
  }
  __syncthreads();

  int src = 0;
  int dst = 1;
  for (int offset = 1; offset < kCols; offset <<= 1) {
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int col = threadIdx.x + item * blockDim.x;
      const int left = col >= offset ? buffer[src][col - offset] : 0;
      buffer[dst][col] = buffer[src][col] + left;
    }
    __syncthreads();
    const int tmp = src;
    src = dst;
    dst = tmp;
  }

#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int col = threadIdx.x + item * blockDim.x;
    y[static_cast<size_t>(row) * kCols + col] = buffer[src][col];
  }
}

inline void launch(const int* x, int* y, int rows, int cols) {
  if (cols != kCols) {
    prefix_sum_stage0::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, 256>>>(x, y, rows);
}
}  // namespace prefix_sum_stage1
