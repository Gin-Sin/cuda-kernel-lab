#include "bench.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#define CUBLAS_CHECK(call) do {                                                 \
  cublasStatus_t status__ = (call);                                             \
  if (status__ != CUBLAS_STATUS_SUCCESS) {                                      \
    std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,        \
                 static_cast<int>(status__));                                   \
    std::exit(EXIT_FAILURE);                                                    \
  }                                                                             \
} while (0)

__global__ void copy_kernel(const float4* src, float4* dst, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n4; i += static_cast<size_t>(blockDim.x) * gridDim.x) dst[i] = src[i];
}

__global__ void fill_half_kernel(__half* x, size_t n, float scale) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    x[i] = __float2half(static_cast<float>(static_cast<int>(i % 31) - 15) *
                        scale);
  }
}

int main(int argc, char** argv) {
  lab::print_device();
  const size_t copy_elements = static_cast<size_t>(lab::positional_int(argc, argv, 1, 1 << 28));
  float *src, *dst;
  CUDA_CHECK(cudaMalloc(&src, copy_elements * 4));
  CUDA_CHECK(cudaMalloc(&dst, copy_elements * 4));
  lab::fill_pattern(src, copy_elements);
  const int copy_blocks = static_cast<int>(std::min<size_t>((copy_elements / 4 + 255) / 256, 65535));
  auto hbm = lab::time_cuda([&] {
    copy_kernel<<<copy_blocks, 256>>>(reinterpret_cast<const float4*>(src),
                               reinterpret_cast<float4*>(dst), copy_elements / 4);
  }, 20, 50);
  const double hbm_gbps = copy_elements * 8.0 / (hbm.median_ms * 1e-3) / 1e9;
  std::printf("{\"calibration\":\"hbm_copy\",\"median_ms\":%.6f,"
              "\"p10_ms\":%.6f,\"p90_ms\":%.6f,\"working_set_bytes\":%.0f,"
              "\"traffic_bytes\":%.0f,\"blocks\":%d,\"sustained_gbps\":%.3f}\n",
              hbm.median_ms, hbm.p10_ms, hbm.p90_ms, copy_elements * 8.0,
              copy_elements * 8.0, copy_blocks, hbm_gbps);
  CUDA_CHECK(cudaFree(src)); CUDA_CHECK(cudaFree(dst));

  const int dim = lab::positional_int(argc, argv, 2, 8192);
  const size_t matrix_elems = static_cast<size_t>(dim) * dim;
  float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, matrix_elems * 4));
  CUDA_CHECK(cudaMalloc(&b, matrix_elems * 4));
  CUDA_CHECK(cudaMalloc(&c, matrix_elems * 4));
  lab::fill_pattern(a, matrix_elems, 0.0001f);
  lab::fill_pattern(b, matrix_elems, -0.0001f);
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  const float alpha = 1.0f, beta = 0.0f;
  auto compute = lab::time_cuda([&] {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                             &alpha, a, dim, b, dim, &beta, c, dim));
  }, 10, 30);
  const double flops = 2.0 * dim * dim * dim;
  const double tflops = flops / (compute.median_ms * 1e-3) / 1e12;
  std::printf("{\"calibration\":\"fp32_cublas_pedantic\",\"median_ms\":%.6f,"
              "\"p10_ms\":%.6f,\"p90_ms\":%.6f,\"flops\":%.0f,"
              "\"sustained_tflops\":%.6f,\"fma_flops\":2}\n",
              compute.median_ms, compute.p10_ms, compute.p90_ms, flops, tflops);

  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
  auto tf32_compute = lab::time_cuda([&] {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                             &alpha, a, dim, b, dim, &beta, c, dim));
  }, 10, 30);
  const double tf32_tflops =
      flops / (tf32_compute.median_ms * 1e-3) / 1e12;
  std::printf("{\"calibration\":\"tf32_cublas_tensorop\",\"median_ms\":%.6f,"
              "\"p10_ms\":%.6f,\"p90_ms\":%.6f,\"flops\":%.0f,"
              "\"sustained_tflops\":%.6f,\"fma_flops\":2}\n",
              tf32_compute.median_ms, tf32_compute.p10_ms,
              tf32_compute.p90_ms, flops, tf32_tflops);
  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(a)); CUDA_CHECK(cudaFree(b)); CUDA_CHECK(cudaFree(c));

  __half *ah, *bh, *ch;
  CUDA_CHECK(cudaMalloc(&ah, matrix_elems * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&bh, matrix_elems * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&ch, matrix_elems * sizeof(__half)));
  fill_half_kernel<<<std::min<size_t>((matrix_elems + 255) / 256, 65535), 256>>>(
      ah, matrix_elems, 0.015625f);
  fill_half_kernel<<<std::min<size_t>((matrix_elems + 255) / 256, 65535), 256>>>(
      bh, matrix_elems, -0.0078125f);
  CUBLAS_CHECK(cublasCreate(&handle));
  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));
  auto fp16_compute = lab::time_cuda([&] {
    CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim, &alpha, ah,
        CUDA_R_16F, dim, bh, CUDA_R_16F, dim, &beta, ch, CUDA_R_16F, dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }, 10, 30);
  const double fp16_tflops =
      flops / (fp16_compute.median_ms * 1e-3) / 1e12;
  std::printf("{\"calibration\":\"fp16_cublas_tensorop\",\"median_ms\":%.6f,"
              "\"p10_ms\":%.6f,\"p90_ms\":%.6f,\"flops\":%.0f,"
              "\"sustained_tflops\":%.6f,\"fma_flops\":2}\n",
              fp16_compute.median_ms, fp16_compute.p10_ms,
              fp16_compute.p90_ms, flops, fp16_tflops);
  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(ah));
  CUDA_CHECK(cudaFree(bh));
  CUDA_CHECK(cudaFree(ch));
}
