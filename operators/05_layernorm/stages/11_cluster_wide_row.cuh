#pragma once

#include <cooperative_groups.h>

// Eight CTAs cooperate on a wide row.  Local Welford states stay in shared
// memory and rank 0 merges them through DSMEM; X is then reloaded once for the
// affine epilogue.  This is the wide-row policy paired with stage 10's
// register-resident narrow-row policy.
namespace layernorm_stage11 {
namespace cg = cooperative_groups;
constexpr int kClusterBlocks = 8;

__global__ void kernel(const float* x, const float* gamma, const float* beta, float* y,
       int rows, int cols, float eps) {
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int row = blockIdx.x / kClusterBlocks;
  __shared__ layernorm_stage10::State warp_states[8];
  __shared__ layernorm_stage10::State cluster_state;
  const int segment = (cols + kClusterBlocks - 1) / kClusterBlocks;
  const int begin = rank * segment;
  const int end = min(begin + segment, cols);

  layernorm_stage10::State state{0.0f, 0.0f, 0};
  for (int col = begin + threadIdx.x; col < end; col += blockDim.x) {
    layernorm_stage10::consume(
        state, x[static_cast<size_t>(row) * cols + col]);
  }
  state = layernorm_stage10::block_reduce(state, warp_states);
  if (threadIdx.x == 0) cluster_state = state;
  __syncthreads();
  cluster.sync();

  if (rank == 0 && threadIdx.x == 0) {
    layernorm_stage10::State total{0.0f, 0.0f, 0};
#pragma unroll
    for (int peer_rank = 0; peer_rank < kClusterBlocks; ++peer_rank) {
      const layernorm_stage10::State* peer =
          cluster.map_shared_rank(&cluster_state, peer_rank);
      total = layernorm_stage10::merge(total, *peer);
    }
    cluster_state = total;
  }
  cluster.sync();
  const layernorm_stage10::State* total_ptr =
      cluster.map_shared_rank(&cluster_state, 0);
  const layernorm_stage10::State total = *total_ptr;
  // Keep rank 0 alive until every CTA has copied its DSMEM result.
  cluster.sync();
  const float inv = rsqrtf(total.m2 / total.count + eps);
  for (int col = begin + threadIdx.x; col < end; col += blockDim.x) {
    const size_t i = static_cast<size_t>(row) * cols + col;
    y[i] = (x[i] - total.mean) * inv * gamma[col] + beta[col];
  }
}

inline void launch(const float* x, const float* gamma, const float* beta,
                   float* y, int rows, int cols, float eps) {
  if (cols <= 1024) {
    layernorm_stage10::launch(x, gamma, beta, y, rows, cols, eps);
    return;
  }
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kClusterBlocks;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(rows * kClusterBlocks, 1, 1);
  config.blockDim = dim3(256, 1, 1);
  config.attrs = &attribute;
  config.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, x, gamma, beta, y, rows, cols,
                                eps));
}
}  // namespace layernorm_stage11
