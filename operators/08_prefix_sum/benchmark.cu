#include "bench.cuh"
#include "stages/00_serial_row.cuh"
#include "stages/01_hillis_steele.cuh"
#include "stages/02_blelloch.cuh"
#include "stages/03_warp_hierarchical.cuh"
#include "stages/04_cub_block_scan.cuh"
#include "stages/10_vectorized_warp_scan.cuh"
#include "stages/11_reusable_scan.cuh"

namespace {
__global__ void fill_scan_input(int* x, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    x[i] = static_cast<int>(i % 7) - 3;
  }
}

bool validate(const int* x, const int* y, int rows, int cols) {
  const int check_rows = std::min(rows, 4);
  const size_t count = static_cast<size_t>(check_rows) * cols;
  std::vector<int> hx(count), hy(count);
  CUDA_CHECK(cudaMemcpy(hx.data(), x, count * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy.data(), y, count * sizeof(int), cudaMemcpyDeviceToHost));
  for (int row = 0; row < check_rows; ++row) {
    int running = 0;
    for (int col = 0; col < cols; ++col) {
      running += hx[static_cast<size_t>(row) * cols + col];
      if (hy[static_cast<size_t>(row) * cols + col] != running) return false;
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
  int *x, *y;
  CUDA_CHECK(cudaMalloc(&x, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&y, n * sizeof(int)));
  fill_scan_input<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
  const double useful_adds = static_cast<double>(rows) * (cols - 1);
  const double bytes = n * 2.0 * sizeof(int);

#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, y, rows, cols);                                                   \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = validate(x, y, rows, cols);                                   \
  auto timing = lab::time_cuda([&] { launcher(x, y, rows, cols); });            \
  lab::print_result("prefix_sum", label, timing, useful_adds, bytes, ok,      \
                    "kernel_only_hot_rowwise_inclusive_1024");                \
} while (0)
  RUN_STAGE("00_serial_row", prefix_sum_stage0::launch);
  RUN_STAGE("01_hillis_steele", prefix_sum_stage1::launch);
  RUN_STAGE("02_blelloch_work_efficient", prefix_sum_stage2::launch);
  RUN_STAGE("03_warp_hierarchical", prefix_sum_stage3::launch);
  RUN_STAGE("04_cub_block_scan", prefix_sum_stage4::launch);
  RUN_STAGE("10_vectorized_warp_scan", prefix_sum_stage10::launch);
  RUN_STAGE("11_reusable_inclusive_exclusive", prefix_sum_stage11::launch);
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(y));
}
