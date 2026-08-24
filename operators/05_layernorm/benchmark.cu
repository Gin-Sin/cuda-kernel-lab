#include "bench.cuh"
#include "stages/00_one_thread_per_row.cuh"
#include "stages/01_block_sumsq.cuh"
#include "stages/02_welford.cuh"
#include "stages/03_float4_shuffle.cuh"
#include "stages/04_register_resident.cuh"
#include "stages/10_welford_register.cuh"
#include "stages/11_cluster_wide_row.cuh"

bool validate_layernorm(const float* x, const float* g, const float* b, const float* y,
                        int rows, int cols, float eps) {
  const int rcheck = std::min(rows, 4);
  std::vector<float> hx(static_cast<size_t>(rcheck) * cols), hg(cols), hb(cols), hy(hx.size());
  CUDA_CHECK(cudaMemcpy(hx.data(), x, hx.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hg.data(), g, cols * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hb.data(), b, cols * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost));
  for (int r = 0; r < rcheck; ++r) {
    double sum = 0.0, var = 0.0;
    for (int c = 0; c < cols; ++c) sum += hx[static_cast<size_t>(r) * cols + c];
    const double mean = sum / cols;
    for (int c = 0; c < cols; ++c) { double d = hx[static_cast<size_t>(r) * cols + c] - mean; var += d * d; }
    const double inv = 1.0 / std::sqrt(var / cols + eps);
    for (int c = 0; c < cols; ++c) {
      const float ref = static_cast<float>((hx[static_cast<size_t>(r) * cols + c] - mean) * inv * hg[c] + hb[c]);
      if (std::abs(hy[static_cast<size_t>(r) * cols + c] - ref) > 3e-4f + 3e-4f * std::abs(ref)) return false;
    }
  }
  return true;
}

int main(int argc, char** argv) {
  lab::print_device();
  const int rows = lab::positional_int(argc, argv, 1, 32768);
  const int cols = lab::positional_int(argc, argv, 2, 1024);
  const float eps = 1e-5f;
  const size_t n = static_cast<size_t>(rows) * cols;
  float *x, *g, *b, *y;
  CUDA_CHECK(cudaMalloc(&x, n * 4)); CUDA_CHECK(cudaMalloc(&g, cols * 4));
  CUDA_CHECK(cudaMalloc(&b, cols * 4)); CUDA_CHECK(cudaMalloc(&y, n * 4));
  lab::fill_pattern(x, n, 0.00390625f, 0.25f);
  lab::fill_pattern(g, cols, 0.001953125f, 1.0f);
  lab::fill_pattern(b, cols, 0.0009765625f, 0.0f);
  const double flops = n * 8.0;
  const double bytes = n * 8.0 + cols * 8.0;
#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, g, b, y, rows, cols, eps); CUDA_CHECK(cudaDeviceSynchronize());   \
  const bool ok = validate_layernorm(x, g, b, y, rows, cols, eps);               \
  auto timing = lab::time_cuda([&] { launcher(x, g, b, y, rows, cols, eps); });  \
  lab::print_result("layernorm", label, timing, flops, bytes, ok);              \
} while (0)
  RUN_STAGE("00_one_thread_per_row", layernorm_stage0::launch);
  RUN_STAGE("01_block_sumsq", layernorm_stage1::launch);
  RUN_STAGE("02_welford", layernorm_stage2::launch);
  RUN_STAGE("03_float4_shuffle", layernorm_stage3::launch);
  RUN_STAGE("04_register_resident_x", layernorm_stage4::launch);
  RUN_STAGE("10_welford_register_x", layernorm_stage10::launch);
  RUN_STAGE("11_cluster_wide_row", layernorm_stage11::launch);
  CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(g)); CUDA_CHECK(cudaFree(b)); CUDA_CHECK(cudaFree(y));
}
