#include "bench.cuh"
#include "stages/00_naive.cuh"
#include "stages/01_shared_32.cuh"
#include "stages/02_register_tile.cuh"
#include "stages/03_vectorized_load.cuh"
#include "stages/10_persistent_cta.cuh"
#include "stages/11_wmma_tf32.cuh"
#include "stages/12_wmma_shared_reuse.cuh"

int main(int argc, char** argv) {
  lab::print_device();
  const int m = lab::positional_int(argc, argv, 1, 1024);
  const int n = lab::positional_int(argc, argv, 2, m);
  const int k = lab::positional_int(argc, argv, 3, m);
  float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, static_cast<size_t>(m) * k * 4));
  CUDA_CHECK(cudaMalloc(&b, static_cast<size_t>(k) * n * 4));
  CUDA_CHECK(cudaMalloc(&c, static_cast<size_t>(m) * n * 4));
  lab::fill_pattern(a, static_cast<size_t>(m) * k, 0.001953125f);
  lab::fill_pattern(b, static_cast<size_t>(k) * n, -0.0009765625f);
  auto expected = [=](size_t idx) {
    const int row = idx / n, col = idx % n;
    double sum = 0.0;
    for (int q = 0; q < k; ++q) {
      const float av = static_cast<float>(static_cast<int>((static_cast<size_t>(row) * k + q) % 251) - 125) * 0.001953125f;
      const float bv = static_cast<float>(static_cast<int>((static_cast<size_t>(q) * n + col) % 251) - 125) * -0.0009765625f;
      sum += av * bv;
    }
    return static_cast<float>(sum);
  };
  const double flops = 2.0 * m * n * k;
  const double bytes = (static_cast<double>(m) * k + static_cast<double>(k) * n + static_cast<double>(m) * n) * 4.0;
#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(a, b, c, m, n, k); CUDA_CHECK(cudaDeviceSynchronize());              \
  const bool ok = lab::all_close_prefix(c, static_cast<size_t>(m) * n, expected, 2e-3f, 2e-3f); \
  auto timing = lab::time_cuda([&] { launcher(a, b, c, m, n, k); }, 10, 50);    \
  lab::print_result("gemm", label, timing, flops, bytes, ok);                   \
} while (0)
#define RUN_STAGE_MODE(label, launcher, mode) do {                              \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(a, b, c, m, n, k); CUDA_CHECK(cudaDeviceSynchronize());              \
  const bool ok = lab::all_close_prefix(c, static_cast<size_t>(m) * n, expected, 2e-3f, 2e-3f); \
  auto timing = lab::time_cuda([&] { launcher(a, b, c, m, n, k); }, 10, 50);    \
  lab::print_result("gemm", label, timing, flops, bytes, ok, mode);            \
} while (0)
  RUN_STAGE("00_naive", gemm_stage0::launch);
  RUN_STAGE("01_shared_32", gemm_stage1::launch);
  RUN_STAGE("02_register_4x4", gemm_stage2::launch);
  RUN_STAGE("03_float4_load", gemm_stage3::launch);
  RUN_STAGE("10_persistent_cta", gemm_stage10::launch);
  RUN_STAGE_MODE("11_wmma_tf32_tensor_core", gemm_stage11::launch,
                 "kernel_only_hot_tf32_input_fp32_accumulate");
  RUN_STAGE_MODE("12_wmma_shared_reuse", gemm_stage12::launch,
                 "kernel_only_hot_tf32_input_fp32_accumulate");
  CUDA_CHECK(cudaFree(a)); CUDA_CHECK(cudaFree(b)); CUDA_CHECK(cudaFree(c));
}
