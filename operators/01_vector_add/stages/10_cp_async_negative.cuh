#pragma once

// cp.async is a modern mechanism, but it is not automatically useful.  This
// stage deliberately routes a pure streaming add through shared memory.  It is
// a runnable negative control: the extra copy/wait/barrier should lose to the
// direct float4 kernel unless shared-memory reuse is introduced by fusion.
namespace vector_add_stage10 {
__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
#if __CUDA_ARCH__ >= 800
  const unsigned dst_shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                   "r"(dst_shared), "l"(src));
#endif
}

__global__ void kernel(const float4* a, const float4* b, float4* c, size_t n4) {
  __shared__ float4 as[256];
  __shared__ float4 bs[256];
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    cp_async_16(&as[threadIdx.x], &a[i]);
    cp_async_16(&bs[threadIdx.x], &b[i]);
  }
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;");
#endif
  __syncthreads();
  if (i < n4) {
    const float4 av = as[threadIdx.x];
    const float4 bv = bs[threadIdx.x];
    c[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
  }
}

inline void launch(const float* a, const float* b, float* c, size_t n) {
  const size_t n4 = n / 4;
  if (n4) {
    kernel<<<(n4 + 255) / 256, 256>>>(reinterpret_cast<const float4*>(a),
                                      reinterpret_cast<const float4*>(b),
                                      reinterpret_cast<float4*>(c), n4);
  }
  if (n4 * 4 != n) {
    vector_add_stage0::launch(a + n4 * 4, b + n4 * 4, c + n4 * 4,
                              n - n4 * 4);
  }
}
}  // namespace vector_add_stage10
