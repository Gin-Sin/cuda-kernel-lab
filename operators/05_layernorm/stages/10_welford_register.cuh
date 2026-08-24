#pragma once

// A numerically stable counterpart to stage 04: keep one float4 resident, but
// merge Welford states instead of using E[x^2]-E[x]^2.  The comparison makes
// the speed/stability trade visible under the same memory boundary.
namespace layernorm_stage10 {
struct State {
  float mean;
  float m2;
  int count;
};

__device__ __forceinline__ void consume(State& s, float value) {
  ++s.count;
  const float delta = value - s.mean;
  s.mean += delta / s.count;
  s.m2 += delta * (value - s.mean);
}

__device__ __forceinline__ State merge(State a, State b) {
  layernorm_stage2::combine(a.mean, a.m2, a.count, b.mean, b.m2, b.count);
  return a;
}

__device__ __forceinline__ State warp_reduce(State state) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    State peer{__shfl_down_sync(0xffffffff, state.mean, offset),
               __shfl_down_sync(0xffffffff, state.m2, offset),
               __shfl_down_sync(0xffffffff, state.count, offset)};
    if (lane < offset) state = merge(state, peer);
  }
  return state;
}

__device__ __forceinline__ State block_reduce(State state, State* shared) {
  state = warp_reduce(state);
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = state;
  __syncthreads();
  if (threadIdx.x < 32) {
    state = threadIdx.x < 8 ? shared[threadIdx.x] : State{0.0f, 0.0f, 0};
    state = warp_reduce(state);
    if (threadIdx.x == 0) shared[0] = state;
  }
  __syncthreads();
  return shared[0];
}

__global__ void kernel(const float4* x, const float4* gamma,
                       const float4* beta, float4* y, int cols4, float eps) {
  const int row = blockIdx.x;
  const int col4 = threadIdx.x;
  __shared__ State shared[8];
  const bool valid = col4 < cols4;
  const float4 v = valid ? x[static_cast<size_t>(row) * cols4 + col4]
                         : make_float4(0, 0, 0, 0);
  State state{0.0f, 0.0f, 0};
  if (valid) {
    consume(state, v.x);
    consume(state, v.y);
    consume(state, v.z);
    consume(state, v.w);
  }
  const State total = block_reduce(state, shared);
  if (valid) {
    const float inv = rsqrtf(total.m2 / total.count + eps);
    const float4 g = gamma[col4];
    const float4 b = beta[col4];
    y[static_cast<size_t>(row) * cols4 + col4] =
        make_float4((v.x - total.mean) * inv * g.x + b.x,
                    (v.y - total.mean) * inv * g.y + b.y,
                    (v.z - total.mean) * inv * g.z + b.z,
                    (v.w - total.mean) * inv * g.w + b.w);
  }
}

inline void launch(const float* x, const float* gamma, const float* beta,
                   float* y, int rows, int cols, float eps) {
  if ((cols & 3) || cols > 1024) {
    layernorm_stage2::launch(x, gamma, beta, y, rows, cols, eps);
    return;
  }
  kernel<<<rows, 256>>>(reinterpret_cast<const float4*>(x),
                        reinterpret_cast<const float4*>(gamma),
                        reinterpret_cast<const float4*>(beta),
                        reinterpret_cast<float4*>(y), cols / 4, eps);
}
}  // namespace layernorm_stage10
