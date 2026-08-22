#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                                   \
  cudaError_t err__ = (call);                                                   \
  if (err__ != cudaSuccess) {                                                   \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                 cudaGetErrorString(err__));                                    \
    std::exit(EXIT_FAILURE);                                                    \
  }                                                                             \
} while (0)

namespace lab {

struct Timing {
  double median_ms{};
  double p10_ms{};
  double p90_ms{};
  int iterations{};
};

inline double percentile(const std::vector<float>& sorted, double q) {
  if (sorted.empty()) return 0.0;
  const double p = q * (sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(p));
  const size_t hi = static_cast<size_t>(std::ceil(p));
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo);
}

template <class Launch>
Timing time_cuda(Launch launch, int warmup = 20, int iterations = 100) {
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> samples;
  samples.reserve(iterations);
  for (int i = 0; i < iterations; ++i) {
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    samples.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(samples.begin(), samples.end());
  return {percentile(samples, 0.5), percentile(samples, 0.1),
          percentile(samples, 0.9), iterations};
}

inline void print_result(const char* op, const char* stage, const Timing& t,
                         double useful_flops, double ideal_bytes, bool valid,
                         const char* boundary = "kernel_only_hot") {
  const double seconds = t.median_ms * 1e-3;
  const double tflops = useful_flops / seconds / 1e12;
  const double gbps = ideal_bytes / seconds / 1e9;
  const double ai = ideal_bytes > 0.0 ? useful_flops / ideal_bytes : 0.0;
  std::printf(
      "{\"op\":\"%s\",\"stage\":\"%s\",\"boundary\":\"%s\","
      "\"median_ms\":%.6f,\"p10_ms\":%.6f,\"p90_ms\":%.6f,"
      "\"iterations\":%d,\"useful_flops\":%.0f,\"ideal_bytes\":%.0f,"
      "\"ideal_ai\":%.9f,\"useful_tflops\":%.9f,"
      "\"ideal_payload_gbps\":%.3f,\"valid\":%s}\n",
      op, stage, boundary, t.median_ms, t.p10_ms, t.p90_ms, t.iterations,
      useful_flops, ideal_bytes, ai, tflops, gbps, valid ? "true" : "false");
}

inline int positional_int(int argc, char** argv, int index, int fallback) {
  return argc > index ? std::atoi(argv[index]) : fallback;
}

inline bool stage_selected(const char* label) {
  const char* selected = std::getenv("LAB_STAGE");
  return selected == nullptr || std::string(selected) == label;
}

__global__ void fill_pattern_kernel(float* x, size_t n, float scale, float bias) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    x[i] = static_cast<float>(static_cast<int>(i % 251) - 125) * scale + bias;
  }
}

inline void fill_pattern(float* x, size_t n, float scale = 0.0078125f,
                         float bias = 0.0f) {
  fill_pattern_kernel<<<std::min<size_t>((n + 255) / 256, 65535), 256>>>(
      x, n, scale, bias);
  CUDA_CHECK(cudaGetLastError());
}

inline bool all_close_prefix(const float* device, size_t n,
                             const std::function<float(size_t)>& expected,
                             float atol = 1e-4f, float rtol = 1e-4f) {
  const size_t count = std::min<size_t>(n, 4096);
  std::vector<float> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < count; ++i) {
    const float ref = expected(i);
    if (std::abs(host[i] - ref) > atol + rtol * std::abs(ref)) return false;
  }
  return true;
}

inline void print_device() {
  int dev = 0;
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  std::fprintf(stderr, "# device=%s cc=%d.%d sms=%d\n", p.name, p.major,
               p.minor, p.multiProcessorCount);
}

}  // namespace lab
