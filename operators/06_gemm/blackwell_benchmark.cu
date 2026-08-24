#include "bench.cuh"

// CUTLASS 4.1 predates CUDA's SM103 family spelling.  sm_103a is instruction-
// compatible with the SM100a collectives used below, but this compatibility
// alias must exist only during device compilation; defining it for the host pass
// would incorrectly enable device-only TMA intrinsics in host functions.
#if defined(__CUDA_ARCH_FEAT_SM103_ALL)
#define CUTLASS_ARCH_MMA_SM100A_ENABLED 1
#endif

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"

#include <vector>

namespace blackwell_gemm {
using namespace cute;
using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = cutlass::half_t;
using ElementD = cutlass::half_t;
using ElementAccumulator = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::ColumnMajor;
using ClusterShape = Shape<_2, _2, _1>;
using TileShape = Shape<_256, _128, _64>;
constexpr int AlignmentA = 8;
constexpr int AlignmentB = 8;
constexpr int AlignmentC = 8;
constexpr int AlignmentD = 8;

using CollectiveEpilogue =
    typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, TileShape,
        ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, float, ElementC, LayoutC, AlignmentC, ElementD,
        LayoutD, AlignmentD, cutlass::epilogue::TmaWarpSpecialized2Sm>::
        CollectiveOp;

using CollectiveMainloop =
    typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementA, LayoutA,
        AlignmentA, ElementB, LayoutB, AlignmentB, ElementAccumulator,
        TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;

using Kernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using ProblemShape = typename Kernel::ProblemShape;
using StrideA = typename Kernel::StrideA;
using StrideB = typename Kernel::StrideB;
using StrideC = typename Kernel::StrideC;
using StrideD = typename Kernel::StrideD;

__global__ void fill_half(ElementA* data, size_t n, float scale) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    data[i] = ElementA(static_cast<float>(static_cast<int>(i % 31) - 15) *
                       scale);
  }
}

bool validate(const ElementA* a, const ElementB* b, const ElementD* d, int m,
              int n, int k) {
  std::vector<ElementA> ha(static_cast<size_t>(m) * k);
  std::vector<ElementB> hb(static_cast<size_t>(k) * n);
  std::vector<ElementD> hd(static_cast<size_t>(m) * n);
  CUDA_CHECK(cudaMemcpy(ha.data(), a, ha.size() * sizeof(ElementA),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hb.data(), b, hb.size() * sizeof(ElementB),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hd.data(), d, hd.size() * sizeof(ElementD),
                        cudaMemcpyDeviceToHost));
  for (int col = 0; col < std::min(n, 8); ++col) {
    for (int row = 0; row < std::min(m, 8); ++row) {
      double ref = 0.0;
      for (int q = 0; q < k; ++q) {
        ref += static_cast<float>(ha[static_cast<size_t>(row) * k + q]) *
               static_cast<float>(hb[static_cast<size_t>(col) * k + q]);
      }
      const float got = static_cast<float>(hd[static_cast<size_t>(col) * m + row]);
      if (std::abs(got - ref) > 2e-2f + 2e-2f * std::abs(ref)) return false;
    }
  }
  return true;
}
}  // namespace blackwell_gemm

int main(int argc, char** argv) {
#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  std::fprintf(stderr,
               "This target must be compiled for an architecture-accelerated "
               "SM100 family target such as sm_103a.\n");
  return 2;
#else
  using namespace blackwell_gemm;
  lab::print_device();
  const int m = lab::positional_int(argc, argv, 1, 4096);
  const int n = lab::positional_int(argc, argv, 2, m);
  const int k = lab::positional_int(argc, argv, 3, m);
  if ((m % 256) || (n % 128) || (k % 64)) {
    std::fprintf(stderr, "M,N,K must be multiples of 256,128,64.\n");
    return 2;
  }

  ElementA* a = nullptr;
  ElementB* b = nullptr;
  ElementC* c = nullptr;
  ElementD* d = nullptr;
  CUDA_CHECK(cudaMalloc(&a, static_cast<size_t>(m) * k * sizeof(ElementA)));
  CUDA_CHECK(cudaMalloc(&b, static_cast<size_t>(k) * n * sizeof(ElementB)));
  CUDA_CHECK(cudaMalloc(&c, static_cast<size_t>(m) * n * sizeof(ElementC)));
  CUDA_CHECK(cudaMalloc(&d, static_cast<size_t>(m) * n * sizeof(ElementD)));
  fill_half<<<std::min<size_t>((static_cast<size_t>(m) * k + 255) / 256, 65535),
              256>>>(a, static_cast<size_t>(m) * k, 0.015625f);
  fill_half<<<std::min<size_t>((static_cast<size_t>(k) * n + 255) / 256, 65535),
              256>>>(b, static_cast<size_t>(k) * n, -0.0078125f);
  CUDA_CHECK(cudaMemset(c, 0, static_cast<size_t>(m) * n * sizeof(ElementC)));

  ProblemShape shape{m, n, k, 1};
  const auto stride_a = cutlass::make_cute_packed_stride(
      StrideA{}, cute::make_shape(m, k, 1));
  const auto stride_b = cutlass::make_cute_packed_stride(
      StrideB{}, cute::make_shape(n, k, 1));
  const auto stride_c = cutlass::make_cute_packed_stride(
      StrideC{}, cute::make_shape(m, n, 1));
  const auto stride_d = cutlass::make_cute_packed_stride(
      StrideD{}, cute::make_shape(m, n, 1));
  cutlass::KernelHardwareInfo hw{};
  hw.device_id = 0;
  hw.sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      shape,
      {a, stride_a, b, stride_b},
      {{}, c, stride_c, d, stride_d},
      hw};
  arguments.epilogue.thread.alpha = 1.0f;
  arguments.epilogue.thread.beta = 0.0f;

  Gemm gemm;
  const size_t workspace_bytes = Gemm::get_workspace_size(arguments);
  void* workspace = nullptr;
  if (workspace_bytes) CUDA_CHECK(cudaMalloc(&workspace, workspace_bytes));
  if (gemm.can_implement(arguments) != cutlass::Status::kSuccess ||
      gemm.initialize(arguments, workspace) != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "CUTLASS SM100 kernel cannot implement this shape.\n");
    return 3;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto launch = [&] {
    if (gemm.run() != cutlass::Status::kSuccess) {
      std::fprintf(stderr, "CUTLASS launch failed.\n");
    }
  };
  launch();
  CUDA_CHECK(cudaDeviceSynchronize());
  const bool ok = validate(a, b, d, m, n, k);
  const auto timing = lab::time_cuda(launch, 10, 50);
  const double flops = 2.0 * m * n * k;
  const double bytes =
      (static_cast<double>(m) * k + static_cast<double>(k) * n +
       static_cast<double>(m) * n) *
      sizeof(ElementA);
  lab::print_result("gemm", "20_cutlass_sm100_tma_umma_2sm", timing, flops,
                    bytes, ok,
                    "kernel_only_hot_fp16_sm103a_tma_umma_tmem");
  if (workspace) CUDA_CHECK(cudaFree(workspace));
  CUDA_CHECK(cudaFree(a));
  CUDA_CHECK(cudaFree(b));
  CUDA_CHECK(cudaFree(c));
  CUDA_CHECK(cudaFree(d));
  return ok ? 0 : 1;
#endif
}
