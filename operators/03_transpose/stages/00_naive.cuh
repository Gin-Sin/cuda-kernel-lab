#pragma once

namespace transpose_stage0 {
__global__ void kernel(const float* in, float* out, int rows, int cols) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < cols && y < rows) out[static_cast<size_t>(x) * rows + y] = in[static_cast<size_t>(y) * cols + x];
}
inline void launch(const float* in, float* out, int rows, int cols) {
  dim3 block(32, 8);
  kernel<<<dim3((cols + 31) / 32, (rows + 7) / 8), block>>>(in, out, rows, cols);
}
}  // namespace transpose_stage0

