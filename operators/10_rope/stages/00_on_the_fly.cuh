#pragma once

#include <cuda_fp16.h>

namespace rope_stage0 {

__device__ __forceinline__ void rotate(float a, float b, float c, float s,
                                       __half* out_a, __half* out_b) {
  *out_a = __float2half_rn(fmaf(-b, s, a * c));
  *out_b = __float2half_rn(fmaf(a, s, b * c));
}

__global__ void kernel(const __half* q, const __half* k, __half* q_out,
                       __half* k_out, const int* positions, int tokens,
                       int q_heads, int kv_heads, int head_dim,
                       int rotary_dim, float base) {
  const int token = blockIdx.x;
  const int half = rotary_dim / 2;
  const int total_heads = q_heads + kv_heads;
  const int pairs = total_heads * half;
  const int position = positions[token];
  for (int pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
    const int combined_head = pair / half;
    const int i = pair - combined_head * half;
    const bool is_q = combined_head < q_heads;
    const int head = is_q ? combined_head : combined_head - q_heads;
    const __half* input = is_q ? q : k;
    __half* output = is_q ? q_out : k_out;
    const int heads = is_q ? q_heads : kv_heads;
    const size_t offset =
        (static_cast<size_t>(token) * heads + head) * head_dim;
    const float angle = position * powf(base, -2.0f * i / rotary_dim);
    float s, c;
    sincosf(angle, &s, &c);
    rotate(__half2float(input[offset + i]),
           __half2float(input[offset + i + half]), c, s,
           output + offset + i, output + offset + i + half);
  }
}

inline void launch(const __half* q, const __half* k, __half* q_out,
                   __half* k_out, const int* positions, const __half*,
                   const __half*, int tokens, int q_heads, int kv_heads,
                   int head_dim, int rotary_dim) {
  kernel<<<tokens, 256>>>(q, k, q_out, k_out, positions, tokens, q_heads,
                          kv_heads, head_dim, rotary_dim, 10000.0f);
}
}  // namespace rope_stage0
