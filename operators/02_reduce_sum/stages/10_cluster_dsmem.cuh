#pragma once

#include <cooperative_groups.h>

// One 8-CTA cluster performs a device-wide reduction.  Each CTA first reduces
// a grid-stride slice, then rank 0 reads the other CTAs' shared-memory totals
// through distributed shared memory (DSMEM).  This removes the global partial
// array and the second launch used by stages 01--03.
namespace reduce_stage10 {
namespace cg = cooperative_groups;
constexpr int kClusterBlocks = 8;

__global__ void kernel(const float4* x, float* out, size_t n4) {
  __shared__ float warp_sums[8];
  __shared__ float block_total;
  float sum = 0.0f;
  const size_t global_thread =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = global_thread; i < n4; i += stride) {
    const float4 v = x[i];
    sum += v.x + v.y + v.z + v.w;
  }
  sum = reduce_stage3::warp_sum(sum);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < 8 ? warp_sums[threadIdx.x] : 0.0f;
    v = reduce_stage3::warp_sum(v);
    if (threadIdx.x == 0) block_total = v;
  }
  __syncthreads();

  cg::cluster_group cluster = cg::this_cluster();
  cluster.sync();
  if (cluster.block_rank() == 0 && threadIdx.x == 0) {
    float total = 0.0f;
#pragma unroll
    for (int rank = 0; rank < kClusterBlocks; ++rank) {
      const float* peer = cluster.map_shared_rank(&block_total, rank);
      total += *peer;
    }
    *out = total;
  }
  // A peer CTA may not exit while rank 0 is still dereferencing its DSMEM.
  cluster.sync();
}

inline void launch(const float* x, float*, float* out, size_t n, int) {
  if ((n & 3) != 0) {
    // The teaching benchmark uses aligned sizes.  Keep arbitrary tails correct.
    reduce_stage0::launch(x, nullptr, out, n, 1);
    return;
  }
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kClusterBlocks;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kClusterBlocks, 1, 1);
  config.blockDim = dim3(256, 1, 1);
  config.attrs = &attribute;
  config.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&config, kernel,
                                reinterpret_cast<const float4*>(x), out,
                                n / 4));
}
}  // namespace reduce_stage10
