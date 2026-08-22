#pragma once

namespace vector_add_stage0 {
__global__ void kernel(const float* a, const float* b, float* c, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
inline void launch(const float* a, const float* b, float* c, size_t n) {
  kernel<<<(n + 255) / 256, 256>>>(a, b, c, n);
}
}  // namespace vector_add_stage0

