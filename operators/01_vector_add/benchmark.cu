#include "bench.cuh"
#include "stages/00_scalar.cuh"
#include "stages/01_grid_stride.cuh"
#include "stages/02_float4.cuh"
#include "stages/03_float4_ilp.cuh"
#include "stages/10_cp_async_negative.cuh"

int main(int argc, char** argv) {
  lab::print_device();
  const size_t n = static_cast<size_t>(lab::positional_int(argc, argv, 1, 1 << 26));
  float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&b, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&c, n * sizeof(float)));
  lab::fill_pattern(a, n, 0.0078125f, 0.0f);
  lab::fill_pattern(b, n, -0.00390625f, 1.0f);

  auto expected = [](size_t i) {
    const float p = static_cast<float>(static_cast<int>(i % 251) - 125);
    return p * 0.0078125f + p * -0.00390625f + 1.0f;
  };
  const double flops = static_cast<double>(n);
  const double bytes = static_cast<double>(n) * 3.0 * sizeof(float);

#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(a, b, c, n);                                                        \
  CUDA_CHECK(cudaDeviceSynchronize());                                         \
  const bool ok = lab::all_close_prefix(c, n, expected);                        \
  auto timing = lab::time_cuda([&] { launcher(a, b, c, n); }, 20, 100);         \
  lab::print_result("vector_add", label, timing, flops, bytes, ok);             \
} while (0)

  RUN_STAGE("00_scalar", vector_add_stage0::launch);
  RUN_STAGE("01_grid_stride", vector_add_stage1::launch);
  RUN_STAGE("02_float4", vector_add_stage2::launch);
  RUN_STAGE("03_float4_ilp4", vector_add_stage3::launch);
  RUN_STAGE("10_cp_async_shared_negative", vector_add_stage10::launch);

  CUDA_CHECK(cudaFree(a));
  CUDA_CHECK(cudaFree(b));
  CUDA_CHECK(cudaFree(c));
}
