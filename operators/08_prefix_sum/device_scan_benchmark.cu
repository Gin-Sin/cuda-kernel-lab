#include "bench.cuh"
#include "stages/00_serial_row.cuh"
#include "stages/01_hillis_steele.cuh"
#include "stages/03_warp_hierarchical.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda/atomic>

namespace device_scan {
constexpr int kThreads = 256;
constexpr int kItems = 4;
constexpr int kTile = kThreads * kItems;

__global__ void fill_input(int* x, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    x[i] = static_cast<int>(i % 7) - 3;
}

__global__ void serial_kernel(const int* x, int* y, size_t n) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int sum = 0;
    for (size_t i = 0; i < n; ++i) {
      sum += x[i];
      y[i] = sum;
    }
  }
}

__global__ void lookback_kernel(const int* x, int* y, size_t n, int tiles,
                                int* states, int* aggregates, int* prefixes,
                                int* counter) {
  __shared__ int tile_shared;
  __shared__ int warp_totals[8];
  __shared__ int block_offset;
  if (threadIdx.x == 0) tile_shared = atomicAdd(counter, 1);
  __syncthreads();
  const int tile = tile_shared;
  if (tile >= tiles) return;
  const size_t base = static_cast<size_t>(tile) * kTile;
  const size_t item0 = base + threadIdx.x * kItems;
  int values[kItems];
#pragma unroll
  for (int i = 0; i < kItems; ++i)
    values[i] = item0 + i < n ? x[item0 + i] : 0;
#pragma unroll
  for (int i = 1; i < kItems; ++i) values[i] += values[i - 1];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int thread_total = values[kItems - 1];
  const int warp_inclusive =
      prefix_sum_stage3::warp_inclusive_sum(thread_total);
  if (lane == 31) warp_totals[warp] = warp_inclusive;
  __syncthreads();
  if (warp == 0) {
    int total = lane < 8 ? warp_totals[lane] : 0;
    total = prefix_sum_stage3::warp_inclusive_sum(total);
    if (lane < 8) warp_totals[lane] = total;
  }
  __syncthreads();
  const int warp_offset = warp == 0 ? 0 : warp_totals[warp - 1];
  const int thread_offset = warp_inclusive - thread_total + warp_offset;

  if (threadIdx.x == 0) {
    const int aggregate = warp_totals[7];
    if (tile == 0) {
      prefixes[0] = aggregate;
      cuda::atomic_ref<int, cuda::thread_scope_device>(states[0]).store(
          2, cuda::memory_order_release);  // inclusive prefix is ready
      block_offset = 0;
    } else {
      aggregates[tile] = aggregate;
      cuda::atomic_ref<int, cuda::thread_scope_device>(states[tile]).store(
          1, cuda::memory_order_release);  // aggregate is ready
      int offset = 0;
      int cursor = tile - 1;
      while (cursor >= 0) {
        const int state =
            cuda::atomic_ref<int, cuda::thread_scope_device>(states[cursor])
                .load(cuda::memory_order_acquire);
        if (state == 0) continue;
        if (state == 2) {
          offset += prefixes[cursor];
          break;
        }
        offset += aggregates[cursor];
        --cursor;
      }
      prefixes[tile] = offset + aggregate;
      cuda::atomic_ref<int, cuda::thread_scope_device>(states[tile]).store(
          2, cuda::memory_order_release);
      block_offset = offset;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kItems; ++i)
    if (item0 + i < n)
      y[item0 + i] = values[i] + thread_offset + block_offset;
}

int expected_prefix(size_t count) {
  const int rem = static_cast<int>(count % 7);
  return rem * (rem - 1) / 2 - 3 * rem;
}

bool validate(const int* y, size_t n) {
  const size_t check = std::min<size_t>(n, 4096);
  std::vector<int> host(check);
  CUDA_CHECK(cudaMemcpy(host.data(), y, check * sizeof(int),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < check; ++i)
    if (host[i] != expected_prefix(i + 1)) {
      std::fprintf(stderr, "scan mismatch at %zu: got=%d expected=%d\n", i,
                   host[i], expected_prefix(i + 1));
      return false;
    }
  int last = 0;
  CUDA_CHECK(cudaMemcpy(&last, y + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
  if (last != expected_prefix(n)) {
    std::fprintf(stderr, "scan mismatch at last: got=%d expected=%d\n", last,
                 expected_prefix(n));
    return false;
  }
  return true;
}
}  // namespace device_scan

int main(int argc, char** argv) {
  using namespace device_scan;
  lab::print_device();
  const size_t n =
      static_cast<size_t>(lab::positional_int(argc, argv, 1, 1 << 24));
  const int tiles = static_cast<int>((n + kTile - 1) / kTile);
  int *x = nullptr, *y = nullptr, *states = nullptr, *aggregates = nullptr,
      *prefixes = nullptr, *counter = nullptr;
  CUDA_CHECK(cudaMalloc(&x, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&y, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&states, tiles * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&aggregates, tiles * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&prefixes, tiles * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&counter, sizeof(int)));
  fill_input<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(x, n);

  size_t cub_bytes = 0;
  CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, cub_bytes, x, y, n));
  void* cub_temp = nullptr;
  CUDA_CHECK(cudaMalloc(&cub_temp, cub_bytes));
  const double adds = static_cast<double>(n - 1);

  if (lab::stage_selected("20_device_serial")) {
    const auto launch = [&] { serial_kernel<<<1, 1>>>(x, y, n); };
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool ok = validate(y, n);
    const auto timing = lab::time_cuda(launch, 2, 10);
    lab::print_result("prefix_sum_device", "20_device_serial", timing, adds,
                      n * 8.0, ok, "kernel_only_hot_devicewide_inclusive");
  }
  if (lab::stage_selected("21_cub_device_scan")) {
    const auto launch = [&] {
      CUDA_CHECK(cub::DeviceScan::InclusiveSum(cub_temp, cub_bytes, x, y, n));
    };
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool ok = validate(y, n);
    const auto timing = lab::time_cuda(launch, 20, 100);
    lab::print_result("prefix_sum_device", "21_cub_device_scan", timing, adds,
                      n * 8.0, ok, "kernel_only_hot_devicewide_inclusive");
  }
  if (lab::stage_selected("22_decoupled_lookback")) {
    const auto launch = [&] {
      CUDA_CHECK(cudaMemsetAsync(states, 0, tiles * sizeof(int)));
      CUDA_CHECK(cudaMemsetAsync(counter, 0, sizeof(int)));
      lookback_kernel<<<tiles, kThreads>>>(x, y, n, tiles, states, aggregates,
                                           prefixes, counter);
    };
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool ok = validate(y, n);
    const auto timing = lab::time_cuda(launch, 20, 100);
    const double ideal_bytes = n * 8.0 + tiles * 4.0 * sizeof(int) + sizeof(int);
    lab::print_result(
        "prefix_sum_device", "22_decoupled_lookback", timing, adds,
        ideal_bytes, ok,
        "state_reset_plus_kernel_hot_devicewide_inclusive");
  }

  CUDA_CHECK(cudaFree(cub_temp));
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(y));
  CUDA_CHECK(cudaFree(states));
  CUDA_CHECK(cudaFree(aggregates));
  CUDA_CHECK(cudaFree(prefixes));
  CUDA_CHECK(cudaFree(counter));
}
