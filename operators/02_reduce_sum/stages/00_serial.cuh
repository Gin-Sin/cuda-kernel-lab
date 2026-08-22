#pragma once

namespace reduce_stage0 {
__global__ void kernel(const float* x, float* out, size_t n) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += x[i];
    out[0] = sum;
  }
}
inline void launch(const float* x, float* partial, float* out, size_t n, int) {
  kernel<<<1, 1>>>(x, out, n);
}
}  // namespace reduce_stage0

