#pragma once

namespace rope_stage1 {

template <bool Interleaved>
__global__ void kernel(const __half* q, const __half* k, __half* q_out,
                       __half* k_out, const int* positions, const __half* cos,
                       const __half* sin, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim) {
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
    const int heads = is_q ? q_heads : kv_heads;
    const __half* input = is_q ? q : k;
    __half* output = is_q ? q_out : k_out;
    const size_t offset =
        (static_cast<size_t>(token) * heads + head) * head_dim;
    const int first = Interleaved ? i * 2 : i;
    const int second = Interleaved ? i * 2 + 1 : i + half;
    const size_t table = static_cast<size_t>(position) * half + i;
    rope_stage0::rotate(__half2float(input[offset + first]),
                        __half2float(input[offset + second]),
                        __half2float(cos[table]), __half2float(sin[table]),
                        output + offset + first, output + offset + second);
  }
}

inline void launch_split(const __half* q, const __half* k, __half* q_out,
                         __half* k_out, const int* positions,
                         const __half* cos, const __half* sin, int tokens,
                         int q_heads, int kv_heads, int head_dim,
                         int rotary_dim) {
  kernel<false><<<tokens, 256>>>(q, k, q_out, k_out, positions, cos, sin,
                                 tokens, q_heads, kv_heads, head_dim,
                                 rotary_dim);
}
}  // namespace rope_stage1
