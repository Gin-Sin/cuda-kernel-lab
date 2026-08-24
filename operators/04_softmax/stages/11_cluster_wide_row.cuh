#pragma once

#include <cooperative_groups.h>

// Wide rows are split across an 8-CTA cluster.  Each CTA builds a local online
// state, rank 0 merges states directly from DSMEM, and every CTA reloads only
// its segment for normalization.  This is intentionally shape-gated: a cluster
// is unnecessary overhead for the default 1024-column row.
namespace softmax_stage11 {
namespace cg = cooperative_groups;
constexpr int kClusterBlocks = 8;

__global__ void kernel(const float* x, float* y, int rows, int cols) {
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int row = blockIdx.x / kClusterBlocks;
  __shared__ softmax_stage4::Pair warp_states[8];
  __shared__ softmax_stage4::Pair cluster_state;

  const int segment = (cols + kClusterBlocks - 1) / kClusterBlocks;
  const int begin = rank * segment;
  const int end = min(begin + segment, cols);
  softmax_stage4::Pair state{-FLT_MAX, 0.0f};
  for (int col = begin + threadIdx.x; col < end; col += blockDim.x) {
    state = softmax_stage4::merge(
        state, {x[static_cast<size_t>(row) * cols + col], 1.0f});
  }
  state = softmax_stage4::warp_reduce(state);
  if ((threadIdx.x & 31) == 0) warp_states[threadIdx.x >> 5] = state;
  __syncthreads();
  if (threadIdx.x < 32) {
    state = threadIdx.x < 8 ? warp_states[threadIdx.x]
                             : softmax_stage4::Pair{-FLT_MAX, 0.0f};
    state = softmax_stage4::warp_reduce(state);
    if (threadIdx.x == 0) cluster_state = state;
  }
  __syncthreads();
  cluster.sync();

  if (rank == 0 && threadIdx.x == 0) {
    softmax_stage4::Pair total{-FLT_MAX, 0.0f};
#pragma unroll
    for (int peer_rank = 0; peer_rank < kClusterBlocks; ++peer_rank) {
      const softmax_stage4::Pair* peer =
          cluster.map_shared_rank(&cluster_state, peer_rank);
      total = softmax_stage4::merge(total, *peer);
    }
    cluster_state = total;
  }
  cluster.sync();
  const softmax_stage4::Pair* total_ptr =
      cluster.map_shared_rank(&cluster_state, 0);
  const softmax_stage4::Pair total = *total_ptr;
  // Keep rank 0 alive until every CTA has copied its DSMEM result.
  cluster.sync();
  const float inv = 1.0f / total.d;
  for (int col = begin + threadIdx.x; col < end; col += blockDim.x) {
    const size_t i = static_cast<size_t>(row) * cols + col;
    y[i] = expf(x[i] - total.m) * inv;
  }
}

inline void launch(const float* x, float* y, int rows, int cols) {
  if (cols <= 1024) {
    softmax_stage10::launch(x, y, rows, cols);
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
  CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, x, y, rows, cols));
}
}  // namespace softmax_stage11
