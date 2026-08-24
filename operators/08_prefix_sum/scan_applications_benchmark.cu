#include "bench.cuh"
#include "stages/00_serial_row.cuh"
#include "stages/01_hillis_steele.cuh"
#include "stages/03_warp_hierarchical.cuh"
#include "stages/10_vectorized_warp_scan.cuh"

#include <cub/block/block_scan.cuh>
#include <cstdint>

namespace {
constexpr int kCols = 1024;
constexpr int kThreads = 256;
constexpr int kItems = 4;

__global__ void fill_values(int* values, uint32_t* keys, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    values[i] = static_cast<int>((i * 17 + i / kCols * 13) % 11) - 5;
    uint32_t x = static_cast<uint32_t>(i * 0x9e3779b9u);
    x ^= x >> 16;
    keys[i] = x;
  }
}

__global__ void make_flags(const int* values, int* flags, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x)
    flags[i] = values[i] > 0;
}

__global__ void scatter_compacted(const int* values, const int* flags,
                                  const int* inclusive, int* output,
                                  int* counts, int rows) {
  const int row = blockIdx.x;
  const int col = threadIdx.x;
  const size_t index = static_cast<size_t>(row) * kCols + col;
  if (flags[index]) output[static_cast<size_t>(row) * kCols + inclusive[index] - 1] = values[index];
  if (col == kCols - 1) counts[row] = inclusive[index];
}

void launch_unfused_compaction(const int* values, int* flags, int* offsets,
                               int* output, int* counts, int rows) {
  const size_t n = static_cast<size_t>(rows) * kCols;
  make_flags<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(values, flags, n);
  prefix_sum_stage10::launch(flags, offsets, rows, kCols);
  scatter_compacted<<<rows, kCols>>>(values, flags, offsets, output, counts, rows);
}

__global__ void fused_compaction(const int* values, int* output, int* counts,
                                 int rows) {
  const int row = blockIdx.x;
  const int first = threadIdx.x * kItems;
  const size_t base = static_cast<size_t>(row) * kCols;
  int input[kItems], flags[kItems], local_rank[kItems];
  int thread_count = 0;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    input[i] = values[base + first + i];
    flags[i] = input[i] > 0;
    local_rank[i] = thread_count;
    thread_count += flags[i];
  }
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage storage;
  int thread_offset, aggregate;
  Scan(storage).ExclusiveSum(thread_count, thread_offset, aggregate);
#pragma unroll
  for (int i = 0; i < kItems; ++i)
    if (flags[i]) output[base + thread_offset + local_rank[i]] = input[i];
  if (threadIdx.x == 0) counts[row] = aggregate;
}

__global__ void fused_radix_split(const uint32_t* keys, uint32_t* output,
                                  int* zero_counts, int bit, int rows) {
  const int row = blockIdx.x;
  const int first = threadIdx.x * kItems;
  const size_t base = static_cast<size_t>(row) * kCols;
  uint32_t item[kItems];
  int zero[kItems], zero_before[kItems], zero_count;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    item[i] = keys[base + first + i];
    zero[i] = ((item[i] >> bit) & 1u) == 0u;
  }
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage storage;
  Scan(storage).ExclusiveSum(zero, zero_before, zero_count);
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    const int col = first + i;
    const int target = zero[i] ? zero_before[i]
                               : zero_count + col - zero_before[i];
    output[base + target] = item[i];
  }
  if (threadIdx.x == 0) zero_counts[row] = zero_count;
}

bool validate_compaction(const int* values, const int* output,
                         const int* counts, int rows) {
  const int check_rows = std::min(rows, 4);
  std::vector<int> hv(static_cast<size_t>(check_rows) * kCols);
  std::vector<int> ho(hv.size()), hc(check_rows);
  CUDA_CHECK(cudaMemcpy(hv.data(), values, hv.size() * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ho.data(), output, ho.size() * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hc.data(), counts, hc.size() * sizeof(int), cudaMemcpyDeviceToHost));
  for (int row = 0; row < check_rows; ++row) {
    int count = 0;
    for (int col = 0; col < kCols; ++col) {
      const int value = hv[static_cast<size_t>(row) * kCols + col];
      if (value > 0 && ho[static_cast<size_t>(row) * kCols + count++] != value) return false;
    }
    if (hc[row] != count) return false;
  }
  return true;
}

bool validate_radix(const uint32_t* keys, const uint32_t* output,
                    const int* zero_counts, int rows, int bit) {
  const int check_rows = std::min(rows, 4);
  std::vector<uint32_t> hk(static_cast<size_t>(check_rows) * kCols), ho(hk.size());
  std::vector<int> hc(check_rows);
  CUDA_CHECK(cudaMemcpy(hk.data(), keys, hk.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ho.data(), output, ho.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hc.data(), zero_counts, hc.size() * sizeof(int), cudaMemcpyDeviceToHost));
  for (int row = 0; row < check_rows; ++row) {
    std::vector<uint32_t> ref;
    for (int pass = 0; pass < 2; ++pass)
      for (int col = 0; col < kCols; ++col) {
        const uint32_t key = hk[static_cast<size_t>(row) * kCols + col];
        if (static_cast<int>((key >> bit) & 1u) == pass) ref.push_back(key);
      }
    if (hc[row] != static_cast<int>(std::count_if(
                       hk.begin() + static_cast<size_t>(row) * kCols,
                       hk.begin() + static_cast<size_t>(row + 1) * kCols,
                       [bit](uint32_t key) { return ((key >> bit) & 1u) == 0u; }))) return false;
    for (int col = 0; col < kCols; ++col)
      if (ho[static_cast<size_t>(row) * kCols + col] != ref[col]) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  lab::print_device();
  const int rows = lab::positional_int(argc, argv, 1, 32768);
  const size_t n = static_cast<size_t>(rows) * kCols;
  int *values, *flags, *offsets, *compacted, *counts;
  uint32_t *keys, *partitioned;
  CUDA_CHECK(cudaMalloc(&values, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&flags, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&offsets, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&compacted, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&counts, rows * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&keys, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&partitioned, n * sizeof(uint32_t)));
  fill_values<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(values, keys, n);
  CUDA_CHECK(cudaGetLastError());
  const double compaction_bytes = n * 8.0 + rows * 4.0;
  if (lab::stage_selected("30_unfused_compaction")) {
    launch_unfused_compaction(values, flags, offsets, compacted, counts, rows);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool ok = validate_compaction(values, compacted, counts, rows);
    auto timing = lab::time_cuda([&] { launch_unfused_compaction(values, flags, offsets, compacted, counts, rows); });
    lab::print_result("scan_application", "30_unfused_compaction", timing, n * 2.0,
                      compaction_bytes, ok, "three_kernel_flag_scan_scatter");
  }
  if (lab::stage_selected("31_fused_compaction")) {
    fused_compaction<<<rows, kThreads>>>(values, compacted, counts, rows);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool ok = validate_compaction(values, compacted, counts, rows);
    auto timing = lab::time_cuda([&] { fused_compaction<<<rows, kThreads>>>(values, compacted, counts, rows); });
    lab::print_result("scan_application", "31_fused_compaction", timing, n * 2.0,
                      compaction_bytes, ok, "single_kernel_predicate_scan_scatter");
  }
  if (lab::stage_selected("32_fused_radix_split")) {
    constexpr int bit = 11;
    fused_radix_split<<<rows, kThreads>>>(keys, partitioned, counts, bit, rows);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool ok = validate_radix(keys, partitioned, counts, rows, bit);
    auto timing = lab::time_cuda([&] { fused_radix_split<<<rows, kThreads>>>(keys, partitioned, counts, bit, rows); });
    lab::print_result("scan_application", "32_fused_radix_split", timing, n * 2.0,
                      n * 8.0 + rows * 4.0, ok, "single_bit_stable_partition");
  }
  CUDA_CHECK(cudaFree(values)); CUDA_CHECK(cudaFree(flags));
  CUDA_CHECK(cudaFree(offsets)); CUDA_CHECK(cudaFree(compacted));
  CUDA_CHECK(cudaFree(counts)); CUDA_CHECK(cudaFree(keys));
  CUDA_CHECK(cudaFree(partitioned));
}
