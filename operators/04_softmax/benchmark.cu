#include "bench.cuh"
#include "stages/00_one_thread_per_row.cuh"
#include "stages/01_block_reduction.cuh"
#include "stages/02_warp_per_row.cuh"
#include "stages/03_register_cache.cuh"
#include "stages/04_online_pair.cuh"
#include "stages/10_online_float4.cuh"
#include "stages/11_cluster_wide_row.cuh"

bool validate_softmax(const float* x, const float* y, int rows, int cols) {
  const int check_rows = std::min(rows, 4);
  std::vector<float> hx(static_cast<size_t>(check_rows) * cols);
  std::vector<float> hy(hx.size());
  CUDA_CHECK(cudaMemcpy(hx.data(), x, hx.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost));
  for (int r = 0; r < check_rows; ++r) {
    float m = -FLT_MAX, s = 0.0f;
    for (int c = 0; c < cols; ++c) m = std::max(m, hx[static_cast<size_t>(r) * cols + c]);
    for (int c = 0; c < cols; ++c) s += std::exp(hx[static_cast<size_t>(r) * cols + c] - m);
    for (int c = 0; c < cols; ++c) {
      const float ref = std::exp(hx[static_cast<size_t>(r) * cols + c] - m) / s;
      if (std::abs(hy[static_cast<size_t>(r) * cols + c] - ref) > 2e-5f) return false;
    }
  }
  return true;
}

int main(int argc, char** argv) {
  lab::print_device();
  const int rows = lab::positional_int(argc, argv, 1, 32768);
  const int cols = lab::positional_int(argc, argv, 2, 1024);
  const size_t n = static_cast<size_t>(rows) * cols;
  float *x, *y;
  CUDA_CHECK(cudaMalloc(&x, n * 4)); CUDA_CHECK(cudaMalloc(&y, n * 4));
  lab::fill_pattern(x, n, 0.03125f);
  const double flops = n * 5.0;  // comparison/sub/exp/add/div convention
  const double bytes = n * 8.0;
#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, y, rows, cols); CUDA_CHECK(cudaDeviceSynchronize());              \
  const bool ok = validate_softmax(x, y, rows, cols);                            \
  auto timing = lab::time_cuda([&] { launcher(x, y, rows, cols); });             \
  lab::print_result("softmax", label, timing, flops, bytes, ok);                \
} while (0)
  RUN_STAGE("00_one_thread_per_row", softmax_stage0::launch);
  RUN_STAGE("01_block_shared", softmax_stage1::launch);
  RUN_STAGE("02_warp_per_row", softmax_stage2::launch);
  RUN_STAGE("03_register_cache", softmax_stage3::launch);
  RUN_STAGE("04_online_pair_reduce", softmax_stage4::launch);
  RUN_STAGE("10_online_float4", softmax_stage10::launch);
  RUN_STAGE("11_cluster_wide_row", softmax_stage11::launch);
  CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(y));
}
