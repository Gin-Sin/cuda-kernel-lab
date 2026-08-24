#include "bench.cuh"
#include "stages/00_serial_insertion.cuh"
#include "stages/01_cub_block_radix.cuh"
#include "stages/02_warp_register_merge.cuh"
#include "stages/03_pruned_warp_merge.cuh"
#include "stages/04_adaptive_halfwarp_float4.cuh"
#include "stages/10_warp_kway_merge.cuh"
#include "stages/11_shape_dispatch.cuh"

#include <cstdint>

namespace {
__global__ void fill_topk(float* x, size_t n, int cols) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const uint32_t row = static_cast<uint32_t>(i / cols);
    const uint32_t col = static_cast<uint32_t>(i % cols);
    uint32_t h = col * 0x9e3779b9u ^ row * 0x85ebca6bu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    x[i] = static_cast<float>(h & 0x00ffffffu) * (1.0f / 16777216.0f);
  }
}

bool validate(const float* x, const float* values, const int* indices,
              int rows, int cols) {
  const int check_rows = std::min(rows, 4);
  const size_t input_count = static_cast<size_t>(check_rows) * cols;
  const size_t output_count =
      static_cast<size_t>(check_rows) * topk_stage0::kTopK;
  std::vector<float> hx(input_count), hv(output_count);
  std::vector<int> hi(output_count);
  CUDA_CHECK(cudaMemcpy(hx.data(), x, input_count * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hv.data(), values, output_count * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hi.data(), indices, output_count * sizeof(int),
                        cudaMemcpyDeviceToHost));
  for (int row = 0; row < check_rows; ++row) {
    std::vector<std::pair<float, int>> ref;
    ref.reserve(cols);
    for (int col = 0; col < cols; ++col)
      ref.emplace_back(hx[static_cast<size_t>(row) * cols + col], col);
    std::partial_sort(ref.begin(), ref.begin() + topk_stage0::kTopK, ref.end(),
                      [](const auto& a, const auto& b) {
                        return a.first > b.first ||
                               (a.first == b.first && a.second < b.second);
                      });
    for (int k = 0; k < topk_stage0::kTopK; ++k) {
      const size_t out = static_cast<size_t>(row) * topk_stage0::kTopK + k;
      if (hv[out] != ref[k].first || hi[out] != ref[k].second) return false;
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
  const size_t output_n = static_cast<size_t>(rows) * topk_stage0::kTopK;
  float *x, *values;
  int* indices;
  CUDA_CHECK(cudaMalloc(&x, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&values, output_n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&indices, output_n * sizeof(int)));
  fill_topk<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(x, n, cols);
  CUDA_CHECK(cudaGetLastError());
  const double bytes = n * sizeof(float) + output_n * (sizeof(float) + sizeof(int));

#define RUN_STAGE(label, launcher) do {                                         \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(x, values, indices, rows, cols);                                     \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = validate(x, values, indices, rows, cols);                     \
  auto timing = lab::time_cuda([&] { launcher(x, values, indices, rows, cols); }); \
  lab::print_result("topk", label, timing, 0.0, bytes, ok,                    \
                    "kernel_only_hot_rowsx1024_k8");                          \
} while (0)
  RUN_STAGE("00_serial_insertion", topk_stage0::launch);
  RUN_STAGE("01_cub_block_radix_sort", topk_stage1::launch);
  RUN_STAGE("02_warp_register_top8", topk_stage2::launch);
  RUN_STAGE("03_pruned_warp_merge", topk_stage3::launch);
  RUN_STAGE("04_adaptive_16thread_float4", topk_stage4::launch);
  RUN_STAGE("10_warp_kway_merge", topk_stage10::launch);
  RUN_STAGE("11_shape_dispatch", topk_stage11::launch);
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(values));
  CUDA_CHECK(cudaFree(indices));
}
