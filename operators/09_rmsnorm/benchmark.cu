#include "bench.cuh"
#include "stages/00_serial_fused.cuh"
#include "stages/01_shared_reduce.cuh"
#include "stages/02_shuffle_reduce.cuh"
#include "stages/03_half2_register.cuh"

#include <cuda_fp16.h>

namespace {
__global__ void fill_half(__half* x, size_t n, float scale, float bias) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const float value = static_cast<float>(static_cast<int>(i % 251) - 125) *
                            scale +
                        bias;
    x[i] = __float2half_rn(value);
  }
}

bool validate(const __half* x, const __half* residual, const __half* gamma,
              const __half* residual_out, const __half* y, int rows, int cols,
              float eps) {
  const int check_rows = std::min(rows, 4);
  const size_t count = static_cast<size_t>(check_rows) * cols;
  std::vector<__half> hx(count), hr(count), hg(cols), hz(count), hy(count);
  CUDA_CHECK(cudaMemcpy(hx.data(), x, count * sizeof(__half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hr.data(), residual, count * sizeof(__half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hg.data(), gamma, cols * sizeof(__half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hz.data(), residual_out, count * sizeof(__half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy.data(), y, count * sizeof(__half), cudaMemcpyDeviceToHost));
  for (int row = 0; row < check_rows; ++row) {
    double sumsq = 0.0;
    for (int col = 0; col < cols; ++col) {
      const size_t i = static_cast<size_t>(row) * cols + col;
      const float z = __half2float(hx[i]) + __half2float(hr[i]);
      sumsq += static_cast<double>(z) * z;
      if (std::abs(__half2float(hz[i]) - z) > 2e-3f) return false;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sumsq / cols) + eps);
    for (int col = 0; col < cols; ++col) {
      const size_t i = static_cast<size_t>(row) * cols + col;
      const float z = __half2float(hx[i]) + __half2float(hr[i]);
      const float ref = z * inv * __half2float(hg[col]);
      if (std::abs(__half2float(hy[i]) - ref) > 4e-3f + 2e-3f * std::abs(ref))
        return false;
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  lab::print_device();
  const int rows = lab::positional_int(argc, argv, 1, 32768);
  const int cols = lab::positional_int(argc, argv, 2, 1024);
  const float eps = 1e-5f;
  const size_t n = static_cast<size_t>(rows) * cols;
  __half *x, *residual, *gamma, *residual_out, *y;
  CUDA_CHECK(cudaMalloc(&x, n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&residual, n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&gamma, cols * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&residual_out, n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&y, n * sizeof(__half)));
  fill_half<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(x, n, 0.002f, 0.1f);
  fill_half<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(residual, n, 0.001f, -0.05f);
  fill_half<<<(cols + 255) / 256, 256>>>(gamma, cols, 0.0005f, 1.0f);
  CUDA_CHECK(cudaGetLastError());
  const double flops = static_cast<double>(n) * 5.0;
  const double ideal_bytes = static_cast<double>(n) * 8.0 + cols * 2.0;

#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, residual, gamma, residual_out, y, rows, cols, eps);               \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = validate(x, residual, gamma, residual_out, y, rows, cols, eps);\
  auto timing = lab::time_cuda([&] {                                            \
    launcher(x, residual, gamma, residual_out, y, rows, cols, eps);             \
  });                                                                            \
  lab::print_result("rmsnorm", label, timing, flops, ideal_bytes, ok,           \
                    "fused_residual_fp16_io_fp32_acc");                        \
} while (0)
  RUN_STAGE("00_serial_fused", rmsnorm_stage0::launch);
  RUN_STAGE("01_shared_reduce", rmsnorm_stage1::launch);
  RUN_STAGE("02_shuffle_reduce", rmsnorm_stage2::launch);
  RUN_STAGE("03_half2_register", rmsnorm_stage3::launch);
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(residual));
  CUDA_CHECK(cudaFree(gamma));
  CUDA_CHECK(cudaFree(residual_out));
  CUDA_CHECK(cudaFree(y));
}
