#pragma once

namespace rope_stage2 {
__global__ void kernel(const __half* q, const __half* k, __half* q_out,
                       __half* k_out, const int* positions, const __half* cos,
                       const __half* sin, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim) {
  const int token = blockIdx.x;
  const int half = rotary_dim / 2;
  const int pairs2_per_head = half / 2;
  const int total_heads = q_heads + kv_heads;
  const int position = positions[token];
  for (int work = threadIdx.x; work < total_heads * pairs2_per_head;
       work += blockDim.x) {
    const int combined_head = work / pairs2_per_head;
    const int i = (work - combined_head * pairs2_per_head) * 2;
    const bool is_q = combined_head < q_heads;
    const int head = is_q ? combined_head : combined_head - q_heads;
    const int heads = is_q ? q_heads : kv_heads;
    const __half* input = is_q ? q : k;
    __half* output = is_q ? q_out : k_out;
    const size_t offset =
        (static_cast<size_t>(token) * heads + head) * head_dim;
    const float2 a = __half22float2(
        reinterpret_cast<const __half2*>(input + offset + i)[0]);
    const float2 b = __half22float2(
        reinterpret_cast<const __half2*>(input + offset + half + i)[0]);
    const size_t table = static_cast<size_t>(position) * half + i;
    const float2 c = __half22float2(
        reinterpret_cast<const __half2*>(cos + table)[0]);
    const float2 s = __half22float2(
        reinterpret_cast<const __half2*>(sin + table)[0]);
    reinterpret_cast<__half2*>(output + offset + i)[0] =
        __floats2half2_rn(fmaf(-b.x, s.x, a.x * c.x),
                          fmaf(-b.y, s.y, a.y * c.y));
    reinterpret_cast<__half2*>(output + offset + half + i)[0] =
        __floats2half2_rn(fmaf(a.x, s.x, b.x * c.x),
                          fmaf(a.y, s.y, b.y * c.y));
  }
}

inline void launch(const __half* q, const __half* k, __half* q_out,
                   __half* k_out, const int* positions, const __half* cos,
                   const __half* sin, int tokens, int q_heads, int kv_heads,
                   int head_dim, int rotary_dim) {
  if ((rotary_dim / 2) % 2 != 0) {
    rope_stage1::launch_split(q, k, q_out, k_out, positions, cos, sin, tokens,
                              q_heads, kv_heads, head_dim, rotary_dim);
    return;
  }
  kernel<<<tokens, 256>>>(q, k, q_out, k_out, positions, cos, sin, tokens,
                          q_heads, kv_heads, head_dim, rotary_dim);
}
}  // namespace rope_stage2
