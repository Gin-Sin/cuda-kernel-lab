#include "bench.cuh"
#include "stages/00_on_the_fly.cuh"
#include "stages/01_cached_scalar.cuh"
#include "stages/02_cached_half2_split.cuh"
#include "stages/10_interleaved_half2.cuh"

#include <cuda_fp16.h>

namespace {
__global__ void fill_half(__half* x, size_t n, float scale) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(blockDim.x) * gridDim.x)
    x[i] = __float2half_rn((static_cast<int>(i % 251) - 125) * scale);
}
__global__ void fill_positions(int* positions, int tokens, int offset) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tokens;
       i += blockDim.x * gridDim.x) positions[i] = offset + i;
}
__global__ void fill_table(__half* cos_table, __half* sin_table, int max_pos,
                           int half, int rotary_dim, float base) {
  const size_t n = static_cast<size_t>(max_pos) * half;
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < n;
       index += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int pos = index / half;
    const int i = index % half;
    const float angle = pos * powf(base, -2.0f * i / rotary_dim);
    float s, c; sincosf(angle, &s, &c);
    cos_table[index] = __float2half_rn(c);
    sin_table[index] = __float2half_rn(s);
  }
}

bool validate_tensor(const __half* input, const __half* output,
                     const __half* cos_table, const __half* sin_table,
                     const int* positions, int tokens, int heads, int head_dim,
                     int rotary_dim, bool interleaved) {
  const int check_tokens = std::min(tokens, 4);
  const size_t count = static_cast<size_t>(check_tokens) * heads * head_dim;
  std::vector<__half> hi(count), ho(count);
  std::vector<int> hp(check_tokens);
  CUDA_CHECK(cudaMemcpy(hi.data(), input, count * sizeof(__half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ho.data(), output, count * sizeof(__half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hp.data(), positions, check_tokens * sizeof(int), cudaMemcpyDeviceToHost));
  const int half = rotary_dim / 2;
  for (int token = 0; token < check_tokens; ++token) {
    std::vector<__half> hc(half), hs(half);
    CUDA_CHECK(cudaMemcpy(hc.data(), cos_table + static_cast<size_t>(hp[token]) * half,
                          half * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs.data(), sin_table + static_cast<size_t>(hp[token]) * half,
                          half * sizeof(__half), cudaMemcpyDeviceToHost));
    for (int head = 0; head < heads; ++head) {
      const size_t base = (static_cast<size_t>(token) * heads + head) * head_dim;
      for (int i = 0; i < half; ++i) {
        const int a_idx = interleaved ? i * 2 : i;
        const int b_idx = interleaved ? i * 2 + 1 : i + half;
        const float a = __half2float(hi[base + a_idx]);
        const float b = __half2float(hi[base + b_idx]);
        const float c = __half2float(hc[i]), s = __half2float(hs[i]);
        const float ref_a = a * c - b * s, ref_b = a * s + b * c;
        if (std::abs(__half2float(ho[base + a_idx]) - ref_a) > 3e-3f ||
            std::abs(__half2float(ho[base + b_idx]) - ref_b) > 3e-3f) return false;
      }
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  lab::print_device();
  const int tokens = lab::positional_int(argc, argv, 1, 16384);
  const int q_heads = lab::positional_int(argc, argv, 2, 32);
  const int kv_heads = lab::positional_int(argc, argv, 3, 8);
  const int head_dim = lab::positional_int(argc, argv, 4, 128);
  const int rotary_dim = head_dim;
  const int position_offset = 128;
  const int max_pos = position_offset + tokens;
  const int half = rotary_dim / 2;
  const size_t qn = static_cast<size_t>(tokens) * q_heads * head_dim;
  const size_t kn = static_cast<size_t>(tokens) * kv_heads * head_dim;
  __half *q, *k, *q_out, *k_out, *cos_table, *sin_table;
  int* positions;
  CUDA_CHECK(cudaMalloc(&q, qn * sizeof(__half))); CUDA_CHECK(cudaMalloc(&k, kn * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&q_out, qn * sizeof(__half))); CUDA_CHECK(cudaMalloc(&k_out, kn * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&positions, tokens * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&cos_table, static_cast<size_t>(max_pos) * half * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&sin_table, static_cast<size_t>(max_pos) * half * sizeof(__half)));
  fill_half<<<std::min<size_t>((qn + 255) / 256, 65535), 256>>>(q, qn, 0.004f);
  fill_half<<<std::min<size_t>((kn + 255) / 256, 65535), 256>>>(k, kn, 0.003f);
  fill_positions<<<(tokens + 255) / 256, 256>>>(positions, tokens, position_offset);
  const size_t table_n = static_cast<size_t>(max_pos) * half;
  fill_table<<<std::min<size_t>((table_n + 255) / 256, 65535), 256>>>(
      cos_table, sin_table, max_pos, half, rotary_dim, 10000.0f);
  CUDA_CHECK(cudaGetLastError());
  const double pairs = static_cast<double>(tokens) * (q_heads + kv_heads) * half;
  const double flops = pairs * 6.0;
  const double base_bytes = (qn + kn) * 4.0 + tokens * 4.0;
  const double cached_bytes = base_bytes + static_cast<double>(tokens) * half * 4.0;

#define RUN_ROPE(label, launcher, layout, bytes, boundary_name) do {             \
  if (!lab::stage_selected(label)) break;                                       \
  launcher(q, k, q_out, k_out, positions, cos_table, sin_table, tokens,         \
           q_heads, kv_heads, head_dim, rotary_dim);                            \
  CUDA_CHECK(cudaDeviceSynchronize());                                          \
  const bool ok = validate_tensor(q, q_out, cos_table, sin_table, positions,     \
                                  tokens, q_heads, head_dim, rotary_dim, layout) &&\
                  validate_tensor(k, k_out, cos_table, sin_table, positions,     \
                                  tokens, kv_heads, head_dim, rotary_dim, layout);\
  auto timing = lab::time_cuda([&] {                                            \
    launcher(q, k, q_out, k_out, positions, cos_table, sin_table, tokens,       \
             q_heads, kv_heads, head_dim, rotary_dim);                          \
  });                                                                            \
  lab::print_result("rope", label, timing, flops, bytes, ok, boundary_name);    \
} while (0)
  RUN_ROPE("00_on_the_fly_split", rope_stage0::launch, false, base_bytes,
           "qk_gqa_split_half_fp16_on_the_fly");
  RUN_ROPE("01_cached_split_scalar", rope_stage1::launch_split, false,
           cached_bytes, "qk_gqa_split_half_fp16_cached");
  RUN_ROPE("02_cached_split_half2", rope_stage2::launch, false, cached_bytes,
           "qk_gqa_split_half_fp16_cached");
  RUN_ROPE("10_cached_interleaved_half2", rope_stage10::launch, true,
           cached_bytes, "qk_gqa_interleaved_fp16_cached");
  CUDA_CHECK(cudaFree(q)); CUDA_CHECK(cudaFree(k)); CUDA_CHECK(cudaFree(q_out));
  CUDA_CHECK(cudaFree(k_out)); CUDA_CHECK(cudaFree(positions));
  CUDA_CHECK(cudaFree(cos_table)); CUDA_CHECK(cudaFree(sin_table));
}
