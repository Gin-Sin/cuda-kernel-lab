#pragma once

namespace vector_add_stage1 {
__global__ void kernel(const float* a, const float* b, float* c, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    c[i] = a[i] + b[i];
  }
}
inline void launch(const float* a, const float* b, float* c, size_t n) {
  const int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 4096));
  kernel<<<blocks, 256>>>(a, b, c, n);
}
}  // namespace vector_add_stage1

