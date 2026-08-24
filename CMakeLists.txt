cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 103 CACHE STRING "CUDA architectures")
endif()
project(cuda_kernel_lab LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
add_library(lab_options INTERFACE)
target_include_directories(lab_options INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/common)
target_compile_options(lab_options INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-lineinfo;-Xptxas=-v>)

function(add_lab name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE lab_options)
endfunction()

add_lab(vector_add_bench operators/01_vector_add/benchmark.cu)
add_lab(reduce_sum_bench operators/02_reduce_sum/benchmark.cu)
add_lab(transpose_bench operators/03_transpose/benchmark.cu)
add_lab(softmax_bench operators/04_softmax/benchmark.cu)
add_lab(layernorm_bench operators/05_layernorm/benchmark.cu)
add_lab(gemm_bench operators/06_gemm/benchmark.cu)

# Optional but enabled on the B300 teaching host: a genuine Blackwell SM100a
# CUTLASS stage using TMA, UMMA/TMEM, warp specialization and a persistent tile
# scheduler.  The dependency stays external so the tutorial does not vendor a
# large third-party library.
find_path(CUTLASS_INCLUDE_DIR cutlass/cutlass.h
  HINTS
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass/include
    /opt/pytorch/pytorch/third_party/cutlass/include
    /usr/local/lib/python3.12/dist-packages/nvidia/mathdx/external/cutlass/include)
if(CUTLASS_INCLUDE_DIR)
  get_filename_component(CUTLASS_ROOT_DIR ${CUTLASS_INCLUDE_DIR} DIRECTORY)
  add_executable(gemm_blackwell_bench operators/06_gemm/blackwell_benchmark.cu)
  target_link_libraries(gemm_blackwell_bench PRIVATE lab_options)
  target_include_directories(gemm_blackwell_bench PRIVATE
    ${CUTLASS_INCLUDE_DIR}
    ${CUTLASS_ROOT_DIR}/tools/util/include)
  set_target_properties(gemm_blackwell_bench PROPERTIES CUDA_ARCHITECTURES OFF)
  target_compile_options(gemm_blackwell_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_103a;--use_fast_math;--expt-relaxed-constexpr;-lineinfo;-Xptxas=-v>)
else()
  message(STATUS "CUTLASS not found: gemm_blackwell_bench capability-gated")
endif()
add_lab(topk_bench operators/07_topk/benchmark.cu)
add_lab(prefix_sum_bench operators/08_prefix_sum/benchmark.cu)
add_lab(prefix_sum_device_bench operators/08_prefix_sum/device_scan_benchmark.cu)
add_lab(scan_applications_bench operators/08_prefix_sum/scan_applications_benchmark.cu)
add_lab(rmsnorm_bench operators/09_rmsnorm/benchmark.cu)
add_lab(rope_bench operators/10_rope/benchmark.cu)
add_lab(quantization_bench operators/11_quantization/benchmark.cu)
add_lab(quant_dp4a_bench operators/11_quantization/dp4a_benchmark.cu)
add_lab(quant_fp8_kv_bench operators/11_quantization/fp8_kv_benchmark.cu)
add_lab(calibrate_roofs tools/calibrate_roofs.cu)
target_link_libraries(calibrate_roofs PRIVATE CUDA::cublas)
