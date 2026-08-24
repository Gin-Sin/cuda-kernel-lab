#pragma once

namespace prefix_sum_stage0 {
__global__ void kernel(const int* x, int* y, int rows, int cols) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const int* input = x + static_cast<size_t>(row) * cols;
  int* output = y + static_cast<size_t>(row) * cols;
  int running = 0;
  for (int col = 0; col < cols; ++col) {
    running += input[col];
    output[col] = running;
  }
}

inline void launch(const int* x, int* y, int rows, int cols) {
  kernel<<<(rows + 255) / 256, 256>>>(x, y, rows, cols);
}
}  // namespace prefix_sum_stage0
