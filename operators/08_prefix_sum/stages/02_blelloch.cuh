#pragma once

namespace prefix_sum_stage2 {
__global__ void kernel(const int* x, int* y, int rows) {
  const int row = blockIdx.x;
  __shared__ int scan[prefix_sum_stage1::kCols];
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int col = threadIdx.x + item * blockDim.x;
    scan[col] = x[static_cast<size_t>(row) * prefix_sum_stage1::kCols + col];
  }
  __syncthreads();

  // Upsweep: build the reduction tree.
  for (int stride = 1; stride < prefix_sum_stage1::kCols; stride <<= 1) {
    const int nodes = prefix_sum_stage1::kCols / (stride << 1);
    for (int node = threadIdx.x; node < nodes; node += blockDim.x) {
      const int right = (node + 1) * (stride << 1) - 1;
      scan[right] += scan[right - stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) scan[prefix_sum_stage1::kCols - 1] = 0;
  __syncthreads();

  // Downsweep: turn the tree into an exclusive prefix.
  for (int stride = prefix_sum_stage1::kCols >> 1; stride >= 1; stride >>= 1) {
    const int nodes = prefix_sum_stage1::kCols / (stride << 1);
    for (int node = threadIdx.x; node < nodes; node += blockDim.x) {
      const int right = (node + 1) * (stride << 1) - 1;
      const int left_value = scan[right - stride];
      scan[right - stride] = scan[right];
      scan[right] += left_value;
    }
    __syncthreads();
  }

#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int col = threadIdx.x + item * blockDim.x;
    const size_t index = static_cast<size_t>(row) * prefix_sum_stage1::kCols + col;
    y[index] = scan[col] + x[index];
  }
}

inline void launch(const int* x, int* y, int rows, int cols) {
  if (cols != prefix_sum_stage1::kCols) {
    prefix_sum_stage0::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, 256>>>(x, y, rows);
}
}  // namespace prefix_sum_stage2
