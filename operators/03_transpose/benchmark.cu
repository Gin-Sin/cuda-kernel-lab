#include "bench.cuh"
#include "stages/00_naive.cuh"
#include "stages/01_shared_tile.cuh"
#include "stages/02_padded_tile.cuh"
#include "stages/03_xor_swizzle.cuh"
#include "stages/10_cp_async_padded.cuh"

int main(int argc, char** argv) {
  lab::print_device();
  const int rows = lab::positional_int(argc, argv, 1, 8192);
  const int cols = lab::positional_int(argc, argv, 2, rows);
  const size_t n = static_cast<size_t>(rows) * cols;
  float *in, *out;
  CUDA_CHECK(cudaMalloc(&in, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&out, n * sizeof(float)));
  lab::fill_pattern(in, n);
  auto expected = [=](size_t i) {
    const size_t out_row = i / rows;
    const size_t out_col = i % rows;
    const size_t src = out_col * static_cast<size_t>(cols) + out_row;
    return static_cast<float>(static_cast<int>(src % 251) - 125) * 0.0078125f;
  };
  const double bytes = n * 2.0 * sizeof(float);

#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(in, out, rows, cols);                                                \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = lab::all_close_prefix(out, n, expected);                       \
  auto timing = lab::time_cuda([&] { launcher(in, out, rows, cols); });          \
  lab::print_result("transpose", label, timing, 0.0, bytes, ok);                \
} while (0)
  RUN_STAGE("00_naive_strided_store", transpose_stage0::launch);
  RUN_STAGE("01_shared_32x32", transpose_stage1::launch);
  RUN_STAGE("02_shared_32x33", transpose_stage2::launch);
  RUN_STAGE("03_xor_swizzle_32x32", transpose_stage3::launch);
  RUN_STAGE("10_cp_async_padded", transpose_stage10::launch);
  CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(out));
}
