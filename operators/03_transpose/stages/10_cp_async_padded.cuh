#pragma once

// Legacy cp.async remains useful as a teaching bridge to TMA: it separates the
// global->shared copy from the consumer instructions.  A single transpose tile
// has no next tile to overlap, so this stage tests the mechanism honestly rather
// than promising a pipeline win.  Padding still supplies the bank-conflict fix.
namespace transpose_stage10 {
__device__ __forceinline__ void cp_async_4(void* dst, const void* src) {
#if __CUDA_ARCH__ >= 800
  const unsigned dst_shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::
                   "r"(dst_shared), "l"(src));
#endif
}

__global__ void kernel(const float* in, float* out, int rows, int cols) {
  __shared__ float tile[32][33];
  const int in_x = blockIdx.x * 32 + threadIdx.x;
  const int in_y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    cp_async_4(&tile[threadIdx.y + j][threadIdx.x],
               &in[static_cast<size_t>(in_y + j) * cols + in_x]);
  }
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;");
#endif
  __syncthreads();

  const int out_x = blockIdx.y * 32 + threadIdx.x;
  const int out_y = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    out[static_cast<size_t>(out_y + j) * rows + out_x] =
        tile[threadIdx.x][threadIdx.y + j];
  }
}

inline void launch(const float* in, float* out, int rows, int cols) {
  // Avoid predicated zero-fill obscuring this first cp.async lesson.
  if ((rows & 31) || (cols & 31)) {
    transpose_stage2::launch(in, out, rows, cols);
    return;
  }
  kernel<<<dim3(cols / 32, rows / 32), dim3(32, 8)>>>(in, out, rows, cols);
}
}  // namespace transpose_stage10
