#pragma once

// Combine QuACK-style 128-bit movement with the online (m,d) monoid.  For the
// teaching shape N=1024, one thread owns one float4 and keeps it live until the
// normalized store.  This isolates vectorization from the later cluster stage.
namespace softmax_stage10 {
__global__ void kernel(const float4* x, float4* y, int rows, int cols4) {
  const int row = blockIdx.x;
  const int col4 = threadIdx.x;
  __shared__ softmax_stage4::Pair warp_states[8];
  const bool valid = col4 < cols4;
  const float4 v = valid ? x[static_cast<size_t>(row) * cols4 + col4]
                         : make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX);
  softmax_stage4::Pair state{-FLT_MAX, 0.0f};
  if (valid) {
    state = softmax_stage4::merge(state, {v.x, 1.0f});
    state = softmax_stage4::merge(state, {v.y, 1.0f});
    state = softmax_stage4::merge(state, {v.z, 1.0f});
    state = softmax_stage4::merge(state, {v.w, 1.0f});
  }
  state = softmax_stage4::warp_reduce(state);
  if ((threadIdx.x & 31) == 0) warp_states[threadIdx.x >> 5] = state;
  __syncthreads();
  if (threadIdx.x < 32) {
    state = threadIdx.x < 8 ? warp_states[threadIdx.x]
                             : softmax_stage4::Pair{-FLT_MAX, 0.0f};
    state = softmax_stage4::warp_reduce(state);
    if (threadIdx.x == 0) warp_states[0] = state;
  }
  __syncthreads();
  if (valid) {
    const softmax_stage4::Pair total = warp_states[0];
    const float inv = 1.0f / total.d;
    y[static_cast<size_t>(row) * cols4 + col4] =
        make_float4(expf(v.x - total.m) * inv, expf(v.y - total.m) * inv,
                    expf(v.z - total.m) * inv, expf(v.w - total.m) * inv);
  }
}

inline void launch(const float* x, float* y, int rows, int cols) {
  if ((cols & 3) || cols > 1024) {
    softmax_stage4::launch(x, y, rows, cols);
    return;
  }
  kernel<<<rows, 256>>>(reinterpret_cast<const float4*>(x),
                        reinterpret_cast<float4*>(y), rows, cols / 4);
}
}  // namespace softmax_stage10
