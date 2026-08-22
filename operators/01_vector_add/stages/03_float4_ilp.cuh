#pragma once

namespace vector_add_stage3 {
__global__ void kernel(const float4* a, const float4* b, float4* c, size_t n4) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t base = tid; base < n4; base += stride * 4) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const size_t i = base + static_cast<size_t>(k) * stride;
      if (i < n4) {
        const float4 av = a[i];
        const float4 bv = b[i];
        c[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
      }
    }
  }
}
inline void launch(const float* a, const float* b, float* c, size_t n) {
  const size_t n4 = n / 4;
  const int blocks = static_cast<int>(std::min<size_t>((n4 + 255) / 256, 2048));
  kernel<<<blocks, 256>>>(reinterpret_cast<const float4*>(a),
                          reinterpret_cast<const float4*>(b),
                          reinterpret_cast<float4*>(c), n4);
  if (n4 * 4 != n) vector_add_stage0::launch(a + n4 * 4, b + n4 * 4,
                                             c + n4 * 4, n - n4 * 4);
}
}  // namespace vector_add_stage3

