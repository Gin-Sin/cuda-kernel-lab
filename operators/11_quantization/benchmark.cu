#include "bench.cuh"
#include "stages/00_per_tensor.cuh"
#include "stages/01_per_row_shared.cuh"
#include "stages/02_per_row_packed.cuh"

#include <cuda_fp16.h>

namespace {
__global__ void fill_half(__half* x, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    x[i] = __float2half_rn(
        static_cast<float>(static_cast<int>(i % 251) - 125) * 0.01f);
}

bool validate(const __half* x, const int8_t* q, const float* scales, int rows,
              int cols, bool per_row) {
  const int check_rows = std::min(rows, 4);
  const size_t count = static_cast<size_t>(check_rows) * cols;
  std::vector<__half> hx(count);
  std::vector<int8_t> hq(count);
  std::vector<float> hs(per_row ? check_rows : 1);
  CUDA_CHECK(cudaMemcpy(hx.data(), x, count * sizeof(__half),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq.data(), q, count * sizeof(int8_t),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs.data(), scales, hs.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (int row = 0; row < check_rows; ++row) {
    const float scale = hs[per_row ? row : 0];
    if (!(scale >= 1.24f / 127.0f && scale <= 1.26f / 127.0f)) return false;
    for (int col = 0; col < cols; ++col) {
      const size_t i = static_cast<size_t>(row) * cols + col;
      int ref = static_cast<int>(std::nearbyint(__half2float(hx[i]) / scale));
      ref = std::max(-127, std::min(127, ref));
      if (hq[i] != static_cast<int8_t>(ref)) return false;
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  lab::print_device();
  const int rows = lab::positional_int(argc, argv, 1, 32768);
  const int cols = lab::positional_int(argc, argv, 2, 1024);
  const size_t n = static_cast<size_t>(rows) * cols;
  __half* x;
  int8_t* q;
  float* scales;
  CUDA_CHECK(cudaMalloc(&x, n * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&q, n * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&scales, rows * sizeof(float)));
  fill_half<<<static_cast<int>(std::min<size_t>((n + 255) / 256, 65535)),
              256>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
  const double useful_ops = static_cast<double>(n) * 3.0;
  // Ideal unique payload is one FP16 read + one INT8 write + scale metadata.
  // Stage 00/01 reread X internally; that algorithmic traffic is discussed
  // separately and must not be folded into the Roofline x-coordinate.
  const double tensor_bytes = static_cast<double>(n) * 3.0 + 4.0;
  const double row_bytes = static_cast<double>(n) * 3.0 + rows * 4.0;

#define RUN_STAGE(label, launcher, rowwise, bytes, contract) do {               \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, q, scales, rows, cols);                                           \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = validate(x, q, scales, rows, cols, rowwise);                  \
  const auto timing = lab::time_cuda([&] { launcher(x, q, scales, rows, cols); });\
  lab::print_result("quantization", label, timing, useful_ops, bytes, ok,       \
                    contract);                                                  \
} while (0)
  RUN_STAGE("00_per_tensor_three_pass", quant_stage0::launch, false,
            tensor_bytes, "fp16_to_int8_per_tensor_dynamic");
  RUN_STAGE("01_per_row_shared", quant_stage1::launch, true, row_bytes,
            "fp16_to_int8_per_row_dynamic");
  RUN_STAGE("02_per_row_half2_pack4", quant_stage2::launch, true, row_bytes,
            "fp16_to_int8_per_row_dynamic_cols1024");

  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(q));
  CUDA_CHECK(cudaFree(scales));
}
