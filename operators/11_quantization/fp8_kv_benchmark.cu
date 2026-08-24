#include "bench.cuh"
#include "stages/20_fp8_kv.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.hpp>

namespace {
__global__ void fill_half(__half* x, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    x[i] = __float2half_rn(
        static_cast<float>(static_cast<int>(i % 251) - 125) * 0.01f);
}

bool validate(const __half* x, const __nv_fp8_e4m3* q, const float* scales,
              int vectors, int dim) {
  const int check_vectors = std::min(vectors, 8);
  const size_t count = static_cast<size_t>(check_vectors) * dim;
  std::vector<__half> hx(count);
  std::vector<__nv_fp8_e4m3> hq(count);
  std::vector<float> hs(check_vectors);
  CUDA_CHECK(cudaMemcpy(hx.data(), x, count * sizeof(__half),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq.data(), q, count * sizeof(__nv_fp8_e4m3),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs.data(), scales, check_vectors * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (int vector = 0; vector < check_vectors; ++vector) {
    if (!(hs[vector] > 0.0f)) return false;
    for (int i = 0; i < dim; ++i) {
      const size_t index = static_cast<size_t>(vector) * dim + i;
      const float ref = __half2float(hx[index]);
      const float got = static_cast<float>(hq[index]) * hs[vector];
      if (std::abs(got - ref) > 0.08f + 0.03f * std::abs(ref)) return false;
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  lab::print_device();
  const int tokens = lab::positional_int(argc, argv, 1, 16384);
  const int kv_heads = lab::positional_int(argc, argv, 2, 8);
  const int dim = lab::positional_int(argc, argv, 3, 128);
  if (dim % 2 != 0) {
    std::fprintf(stderr, "head_dim must be even for the half2 stage\n");
    return 2;
  }
  // Each token has one K and one V vector per KV head.
  const int vectors = tokens * 2 * kv_heads;
  const size_t n = static_cast<size_t>(vectors) * dim;
  __half* x;
  __nv_fp8_e4m3* q;
  float* scales;
  CUDA_CHECK(cudaMalloc(&x, n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&q, n * sizeof(__nv_fp8_e4m3)));
  CUDA_CHECK(cudaMalloc(&scales, vectors * sizeof(float)));
  fill_half<<<static_cast<int>(std::min<size_t>((n + 255) / 256, 65535)),
              256>>>(x, n);
  const double useful_ops = static_cast<double>(n) * 3.0;
  const double bytes = static_cast<double>(n) * 3.0 + vectors * 4.0;

#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, q, scales, vectors, dim);                                         \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = validate(x, q, scales, vectors, dim);                         \
  const auto timing = lab::time_cuda([&] { launcher(x, q, scales, vectors, dim); });\
  lab::print_result("quant_fp8_kv", label, timing, useful_ops, bytes, ok,       \
                    "fp16_to_e4m3_per_token_head_kv_vector");                  \
} while (0)
  RUN_STAGE("20_thread_per_vector", quant_fp8_kv::launch_thread);
  RUN_STAGE("21_warp_per_vector", quant_fp8_kv::launch_warp);
  RUN_STAGE("22_warp_half2_fp8x2", quant_fp8_kv::launch_half2);

  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(q));
  CUDA_CHECK(cudaFree(scales));
}
