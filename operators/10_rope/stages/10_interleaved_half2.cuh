#pragma once

namespace rope_stage10 {
__global__ void kernel(const __half* q, const __half* k, __half* q_out,
                       __half* k_out, const int* positions, const __half* cos,
                       const __half* sin, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim) {
  const int token = blockIdx.x;
  const int half = rotary_dim / 2;
  const int total_heads = q_heads + kv_heads;
  const int position = positions[token];
  for (int pair = threadIdx.x; pair < total_heads * half;
       pair += blockDim.x) {
    const int combined_head = pair / half;
    const int i = pair - combined_head * half;
    const bool is_q = combined_head < q_heads;
    const int head = is_q ? combined_head : combined_head - q_heads;
    const int heads = is_q ? q_heads : kv_heads;
    const __half* input = is_q ? q : k;
    __half* output = is_q ? q_out : k_out;
    const size_t offset =
        (static_cast<size_t>(token) * heads + head) * head_dim + i * 2;
    const float2 value = __half22float2(
        reinterpret_cast<const __half2*>(input + offset)[0]);
    const size_t table = static_cast<size_t>(position) * half + i;
    const float c = __half2float(cos[table]);
    const float s = __half2float(sin[table]);
    reinterpret_cast<__half2*>(output + offset)[0] = __floats2half2_rn(
        fmaf(-value.y, s, value.x * c),
        fmaf(value.x, s, value.y * c));
  }
}

inline void launch(const __half* q, const __half* k, __half* q_out,
                   __half* k_out, const int* positions, const __half* cos,
                   const __half* sin, int tokens, int q_heads, int kv_heads,
                   int head_dim, int rotary_dim) {
  kernel<<<tokens, 256>>>(q, k, q_out, k_out, positions, cos, sin, tokens,
                          q_heads, kv_heads, head_dim, rotary_dim);
}
}  // namespace rope_stage10
