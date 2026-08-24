#include "bench.cuh"
#include "stages/00_serial.cuh"
#include "stages/01_interleaved_shared.cuh"
#include "stages/02_sequential_shared.cuh"
#include "stages/03_vectorized_shuffle.cuh"
#include "stages/10_cluster_dsmem.cuh"

__global__ void fill_ones(float* x, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) x[i] = 1.0f;
}

int main(int argc, char** argv) {
  lab::print_device();
  const size_t n = static_cast<size_t>(lab::positional_int(argc, argv, 1, 1 << 22));
  const int blocks = static_cast<int>((n + 255) / 256);
  const int vector_blocks = std::min(2048, static_cast<int>((n / 4 + 255) / 256));
  float *x, *partial, *out;
  CUDA_CHECK(cudaMalloc(&x, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&partial, blocks * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&out, sizeof(float)));
  fill_ones<<<std::min(blocks, 4096), 256>>>(x, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  auto valid = [&] {
    float got = 0.0f;
    CUDA_CHECK(cudaMemcpy(&got, out, sizeof(float), cudaMemcpyDeviceToHost));
    return std::abs(got - static_cast<float>(n)) <= std::max(1.0f, n * 1e-6f);
  };
  const double flops = static_cast<double>(n - 1);

#define RUN_STAGE(label, launcher, block_count, byte_count, warm, iters) do {    \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, partial, out, n, block_count);                                    \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = valid();                                                      \
  auto timing = lab::time_cuda([&] { launcher(x, partial, out, n, block_count); },\
                               warm, iters);                                    \
  lab::print_result("reduce_sum", label, timing, flops, byte_count, ok);        \
} while (0)

  RUN_STAGE("00_serial", reduce_stage0::launch, blocks, n * 4.0 + 4.0, 3, 20);
  const double staged_bytes = n * 4.0 + blocks * 8.0 + 4.0;
  RUN_STAGE("01_interleaved_shared", reduce_stage1::launch, blocks, staged_bytes, 10, 50);
  RUN_STAGE("02_sequential_shared", reduce_stage2::launch, blocks, staged_bytes, 10, 50);
  const double vector_bytes = n * 4.0 + vector_blocks * 8.0 + 4.0;
  RUN_STAGE("03_float4_shuffle", reduce_stage3::launch, vector_blocks, vector_bytes, 20, 100);
  RUN_STAGE("10_cluster_dsmem_single_launch", reduce_stage10::launch,
            reduce_stage10::kClusterBlocks, n * 4.0 + 4.0, 20, 100);

  CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(partial)); CUDA_CHECK(cudaFree(out));
}
