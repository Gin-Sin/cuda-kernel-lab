#pragma once

namespace rmsnorm_stage3 {

__global__ void kernel(const __half* x, const __half* residual,
                       const __half* gamma, __half* residual_out, __half* y,
                       int rows, int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const size_t base = static_cast<size_t>(row) * cols;
  constexpr int kItems = 4;
  const int first = threadIdx.x * kItems;
  float cached[kItems] = {0.0f, 0.0f, 0.0f, 0.0f};
  float sumsq = 0.0f;

#pragma unroll
  for (int item = 0; item < kItems; item += 2) {
    const int col = first + item;
    if (col + 1 < cols) {
      const __half2 xv = reinterpret_cast<const __half2*>(x + base + col)[0];
      const __half2 rv =
          reinterpret_cast<const __half2*>(residual + base + col)[0];
      const float2 xf = __half22float2(xv);
      const float2 rf = __half22float2(rv);
      cached[item] = xf.x + rf.x;
      cached[item + 1] = xf.y + rf.y;
      sumsq = fmaf(cached[item], cached[item], sumsq);
      sumsq = fmaf(cached[item + 1], cached[item + 1], sumsq);
    } else {
      if (col < cols) {
        cached[item] = __half2float(x[base + col]) +
                       __half2float(residual[base + col]);
        sumsq = fmaf(cached[item], cached[item], sumsq);
      }
    }
  }
  sumsq = rmsnorm_stage2::block_sum(sumsq);
  const float inv_rms = rsqrtf(sumsq / cols + eps);

#pragma unroll
  for (int item = 0; item < kItems; item += 2) {
    const int col = first + item;
    if (col + 1 < cols) {
      const float2 gf = __half22float2(
          reinterpret_cast<const __half2*>(gamma + col)[0]);
      reinterpret_cast<__half2*>(residual_out + base + col)[0] =
          __floats2half2_rn(cached[item], cached[item + 1]);
      reinterpret_cast<__half2*>(y + base + col)[0] = __floats2half2_rn(
          cached[item] * inv_rms * gf.x,
          cached[item + 1] * inv_rms * gf.y);
    } else if (col < cols) {
      residual_out[base + col] = __float2half_rn(cached[item]);
      y[base + col] = __float2half_rn(
          cached[item] * inv_rms * __half2float(gamma[col]));
    }
  }
}

inline void launch(const __half* x, const __half* residual,
                   const __half* gamma, __half* residual_out, __half* y,
                   int rows, int cols, float eps) {
  if (cols <= 1024 && cols % 2 == 0) {
    kernel<<<rows, 256>>>(x, residual, gamma, residual_out, y, rows, cols, eps);
  } else {
    rmsnorm_stage2::launch(x, residual, gamma, residual_out, y, rows, cols,
                           eps);
  }
}

}  // namespace rmsnorm_stage3
