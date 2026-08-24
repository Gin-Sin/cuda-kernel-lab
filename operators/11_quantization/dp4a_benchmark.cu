#include "bench.cuh"
#include "stages/10_dp4a.cuh"

namespace {
__global__ void fill_int8(int8_t* x, size_t n, int period) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    x[i] = static_cast<int8_t>(static_cast<int>(i % period) - period / 2);
}

__global__ void fill_scales(float* scales, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x)
    scales[i] = 0.01f + static_cast<float>(i % 7) * 0.001f;
}

bool validate(const int8_t* weights, const int8_t* x,
              const float* weight_scales, const float* x_scale,
              const float* y, int rows, int k) {
  const int check_rows = std::min(rows, 8);
  std::vector<int8_t> hw(static_cast<size_t>(check_rows) * k), hx(k);
  std::vector<float> hws(check_rows), hy(check_rows);
  float hxs = 0.0f;
  CUDA_CHECK(cudaMemcpy(hw.data(), weights, hw.size() * sizeof(int8_t),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hx.data(), x, hx.size() * sizeof(int8_t),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hws.data(), weight_scales,
                        hws.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&hxs, x_scale, sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy.data(), y, hy.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (int row = 0; row < check_rows; ++row) {
    int acc = 0;
    for (int col = 0; col < k; ++col)
      acc += static_cast<int>(hw[static_cast<size_t>(row) * k + col]) *
             static_cast<int>(hx[col]);
    const float ref = acc * hws[row] * hxs;
    if (std::abs(hy[row] - ref) > 1e-4f + 1e-5f * std::abs(ref)) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  lab::print_device();
  const int rows = lab::positional_int(argc, argv, 1, 16384);
  const int k = lab::positional_int(argc, argv, 2, 4096);
  if (k % 4 != 0) {
    std::fprintf(stderr, "K must be divisible by four for DP4A\n");
    return 2;
  }
  const size_t weight_count = static_cast<size_t>(rows) * k;
  int8_t *weights, *x;
  float *weight_scales, *x_scale, *y;
  CUDA_CHECK(cudaMalloc(&weights, weight_count));
  CUDA_CHECK(cudaMalloc(&x, k));
  CUDA_CHECK(cudaMalloc(&weight_scales, rows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&x_scale, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&y, rows * sizeof(float)));
  fill_int8<<<65535, 256>>>(weights, weight_count, 15);
  fill_int8<<<(k + 255) / 256, 256>>>(x, k, 13);
  fill_scales<<<(rows + 255) / 256, 256>>>(weight_scales, rows);
  const float host_x_scale = 0.0125f;
  CUDA_CHECK(cudaMemcpy(x_scale, &host_x_scale, sizeof(float),
                        cudaMemcpyHostToDevice));
  const double ops = 2.0 * rows * static_cast<double>(k);
  const double bytes = weight_count + k + rows * 8.0 + 4.0;

#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(weights, x, weight_scales, x_scale, y, rows, k);                     \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = validate(weights, x, weight_scales, x_scale, y, rows, k);     \
  const auto timing = lab::time_cuda([&] {                                      \
    launcher(weights, x, weight_scales, x_scale, y, rows, k);                   \
  });                                                                            \
  lab::print_result("quant_dp4a_gemv", label, timing, ops, bytes, ok,           \
                    "w8a8_gemv_prequantized_inputs_dequant_output");           \
} while (0)
  RUN_STAGE("10_scalar_int8_mac", quant_dp4a::launch_scalar);
  RUN_STAGE("11_warp_dp4a", quant_dp4a::launch_dp4a);

  CUDA_CHECK(cudaFree(weights));
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(weight_scales));
  CUDA_CHECK(cudaFree(x_scale));
  CUDA_CHECK(cudaFree(y));
}
