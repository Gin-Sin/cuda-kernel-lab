window.KERNEL_LAB_EXTENDED = {
  "source": "results/b300_extended.json",
  "record_count": 50,
  "all_valid": true,
  "records": [
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.154128,
      "p10_ms": 0.153021,
      "p90_ms": 0.155398,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 133120,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 0.864,
      "valid": true,
      "shape": {
        "rows": 32,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.020464,
      "p10_ms": 0.019613,
      "p90_ms": 0.021315,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 133120,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 6.505,
      "valid": true,
      "shape": {
        "rows": 32,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.020896,
      "p10_ms": 0.019648,
      "p90_ms": 0.021408,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 133120,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 6.371,
      "valid": true,
      "shape": {
        "rows": 32,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.15584,
      "p10_ms": 0.155005,
      "p90_ms": 0.156768,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 532480,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 3.417,
      "valid": true,
      "shape": {
        "rows": 128,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.021184,
      "p10_ms": 0.020221,
      "p90_ms": 0.021728,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 532480,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 25.136,
      "valid": true,
      "shape": {
        "rows": 128,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.021184,
      "p10_ms": 0.019968,
      "p90_ms": 0.021667,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 532480,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 25.136,
      "valid": true,
      "shape": {
        "rows": 128,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.180944,
      "p10_ms": 0.18,
      "p90_ms": 0.181571,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 2129920,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 11.771,
      "valid": true,
      "shape": {
        "rows": 512,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.02128,
      "p10_ms": 0.020477,
      "p90_ms": 0.022246,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 2129920,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 100.09,
      "valid": true,
      "shape": {
        "rows": 512,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.020992,
      "p10_ms": 0.020573,
      "p90_ms": 0.021984,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 2129920,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 101.463,
      "valid": true,
      "shape": {
        "rows": 512,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.180656,
      "p10_ms": 0.179642,
      "p90_ms": 0.181507,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 8519680,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 47.16,
      "valid": true,
      "shape": {
        "rows": 2048,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.023296,
      "p10_ms": 0.022464,
      "p90_ms": 0.023715,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 8519680,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 365.714,
      "valid": true,
      "shape": {
        "rows": 2048,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.024928,
      "p10_ms": 0.023418,
      "p90_ms": 0.026246,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 8519680,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 341.772,
      "valid": true,
      "shape": {
        "rows": 2048,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.181056,
      "p10_ms": 0.180256,
      "p90_ms": 0.181795,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 34078720,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 188.222,
      "valid": true,
      "shape": {
        "rows": 8192,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.049488,
      "p10_ms": 0.048957,
      "p90_ms": 0.050374,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 34078720,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 688.626,
      "valid": true,
      "shape": {
        "rows": 8192,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.049792,
      "p10_ms": 0.048893,
      "p90_ms": 0.050371,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 34078720,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 684.422,
      "valid": true,
      "shape": {
        "rows": 8192,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.181552,
      "p10_ms": 0.180992,
      "p90_ms": 0.182307,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 68157440,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 375.416,
      "valid": true,
      "shape": {
        "rows": 16384,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.089024,
      "p10_ms": 0.088122,
      "p90_ms": 0.09024,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 68157440,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 765.607,
      "valid": true,
      "shape": {
        "rows": 16384,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.088912,
      "p10_ms": 0.088122,
      "p90_ms": 0.089984,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 68157440,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 766.572,
      "valid": true,
      "shape": {
        "rows": 16384,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.1976,
      "p10_ms": 0.196413,
      "p90_ms": 0.19872,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 102236160,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 517.389,
      "valid": true,
      "shape": {
        "rows": 24576,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.161488,
      "p10_ms": 0.160182,
      "p90_ms": 0.162403,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 102236160,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 633.088,
      "valid": true,
      "shape": {
        "rows": 24576,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.161312,
      "p10_ms": 0.160192,
      "p90_ms": 0.162659,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 102236160,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 633.779,
      "valid": true,
      "shape": {
        "rows": 24576,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "00_serial_insertion",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.197888,
      "p10_ms": 0.196541,
      "p90_ms": 0.198592,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 136314880,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 688.849,
      "valid": true,
      "shape": {
        "rows": 32768,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "10_warp_kway_merge",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.199536,
      "p10_ms": 0.198685,
      "p90_ms": 0.200643,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 136314880,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 683.159,
      "valid": true,
      "shape": {
        "rows": 32768,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "topk",
      "stage": "11_shape_dispatch",
      "boundary": "kernel_only_hot_rowsx1024_k8",
      "median_ms": 0.197968,
      "p10_ms": 0.196477,
      "p90_ms": 0.19856,
      "iterations": 100,
      "useful_flops": 0,
      "ideal_bytes": 136314880,
      "ideal_ai": 0.0,
      "useful_tflops": 0.0,
      "ideal_payload_gbps": 688.57,
      "valid": true,
      "shape": {
        "rows": 32768,
        "cols": 1024,
        "k": 8
      }
    },
    {
      "op": "softmax",
      "stage": "01_block_shared",
      "boundary": "kernel_only_hot",
      "median_ms": 0.028416,
      "p10_ms": 0.027581,
      "p90_ms": 0.028774,
      "iterations": 100,
      "useful_flops": 41943040,
      "ideal_bytes": 67108864,
      "ideal_ai": 0.625,
      "useful_tflops": 1.47603602,
      "ideal_payload_gbps": 2361.658,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "softmax",
      "stage": "03_register_cache",
      "boundary": "kernel_only_hot",
      "median_ms": 0.028512,
      "p10_ms": 0.027872,
      "p90_ms": 0.02919,
      "iterations": 100,
      "useful_flops": 41943040,
      "ideal_bytes": 67108864,
      "ideal_ai": 0.625,
      "useful_tflops": 1.47106626,
      "ideal_payload_gbps": 2353.706,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "softmax",
      "stage": "04_online_pair_reduce",
      "boundary": "kernel_only_hot",
      "median_ms": 0.02848,
      "p10_ms": 0.027987,
      "p90_ms": 0.029251,
      "iterations": 100,
      "useful_flops": 41943040,
      "ideal_bytes": 67108864,
      "ideal_ai": 0.625,
      "useful_tflops": 1.47271906,
      "ideal_payload_gbps": 2356.35,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "softmax",
      "stage": "11_cluster_wide_row",
      "boundary": "kernel_only_hot",
      "median_ms": 0.050176,
      "p10_ms": 0.049661,
      "p90_ms": 0.051235,
      "iterations": 100,
      "useful_flops": 41943040,
      "ideal_bytes": 67108864,
      "ideal_ai": 0.625,
      "useful_tflops": 0.835918395,
      "ideal_payload_gbps": 1337.469,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "layernorm",
      "stage": "01_block_sumsq",
      "boundary": "kernel_only_hot",
      "median_ms": 0.02304,
      "p10_ms": 0.022528,
      "p90_ms": 0.023939,
      "iterations": 100,
      "useful_flops": 67108864,
      "ideal_bytes": 67174400,
      "ideal_ai": 0.99902439,
      "useful_tflops": 2.912711067,
      "ideal_payload_gbps": 2915.556,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "layernorm",
      "stage": "02_welford",
      "boundary": "kernel_only_hot",
      "median_ms": 0.02376,
      "p10_ms": 0.023162,
      "p90_ms": 0.024576,
      "iterations": 100,
      "useful_flops": 67108864,
      "ideal_bytes": 67174400,
      "ideal_ai": 0.99902439,
      "useful_tflops": 2.824447109,
      "ideal_payload_gbps": 2827.205,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "layernorm",
      "stage": "03_float4_shuffle",
      "boundary": "kernel_only_hot",
      "median_ms": 0.015568,
      "p10_ms": 0.014688,
      "p90_ms": 0.016451,
      "iterations": 100,
      "useful_flops": 67108864,
      "ideal_bytes": 67174400,
      "ideal_ai": 0.99902439,
      "useful_tflops": 4.31069263,
      "ideal_payload_gbps": 4314.902,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "layernorm",
      "stage": "11_cluster_wide_row",
      "boundary": "kernel_only_hot",
      "median_ms": 0.058576,
      "p10_ms": 0.057725,
      "p90_ms": 0.059331,
      "iterations": 100,
      "useful_flops": 67108864,
      "ideal_bytes": 67174400,
      "ideal_ai": 0.99902439,
      "useful_tflops": 1.145671694,
      "ideal_payload_gbps": 1146.791,
      "valid": true,
      "shape": {
        "rows": 1024,
        "cols": 8192
      }
    },
    {
      "op": "gemm",
      "stage": "03_float4_load",
      "boundary": "kernel_only_hot",
      "median_ms": 0.097328,
      "p10_ms": 0.096893,
      "p90_ms": 0.098304,
      "iterations": 50,
      "useful_flops": 2147483648,
      "ideal_bytes": 12582912,
      "ideal_ai": 170.666666667,
      "useful_tflops": 22.06439638,
      "ideal_payload_gbps": 129.284,
      "valid": true,
      "shape": {
        "m": 1024,
        "n": 1024,
        "k": 1024
      }
    },
    {
      "op": "gemm",
      "stage": "10_persistent_cta",
      "boundary": "kernel_only_hot",
      "median_ms": 0.099312,
      "p10_ms": 0.098493,
      "p90_ms": 0.100291,
      "iterations": 50,
      "useful_flops": 2147483648,
      "ideal_bytes": 12582912,
      "ideal_ai": 170.666666667,
      "useful_tflops": 21.623606901,
      "ideal_payload_gbps": 126.701,
      "valid": true,
      "shape": {
        "m": 1024,
        "n": 1024,
        "k": 1024
      }
    },
    {
      "op": "gemm",
      "stage": "11_wmma_tf32_tensor_core",
      "boundary": "kernel_only_hot_tf32_input_fp32_accumulate",
      "median_ms": 0.101568,
      "p10_ms": 0.100566,
      "p90_ms": 0.104742,
      "iterations": 50,
      "useful_flops": 2147483648,
      "ideal_bytes": 12582912,
      "ideal_ai": 170.666666667,
      "useful_tflops": 21.143309695,
      "ideal_payload_gbps": 123.887,
      "valid": true,
      "shape": {
        "m": 1024,
        "n": 1024,
        "k": 1024
      }
    },
    {
      "op": "gemm",
      "stage": "12_wmma_shared_reuse",
      "boundary": "kernel_only_hot_tf32_input_fp32_accumulate",
      "median_ms": 0.09128,
      "p10_ms": 0.090461,
      "p90_ms": 0.092102,
      "iterations": 50,
      "useful_flops": 2147483648,
      "ideal_bytes": 12582912,
      "ideal_ai": 170.666666667,
      "useful_tflops": 23.526332137,
      "ideal_payload_gbps": 137.85,
      "valid": true,
      "shape": {
        "m": 1024,
        "n": 1024,
        "k": 1024
      }
    },
    {
      "op": "gemm",
      "stage": "20_cutlass_sm100_tma_umma_2sm",
      "boundary": "kernel_only_hot_fp16_sm103a_tma_umma_tmem",
      "median_ms": 0.015328,
      "p10_ms": 0.014336,
      "p90_ms": 0.015856,
      "iterations": 50,
      "useful_flops": 2147483648,
      "ideal_bytes": 6291456,
      "ideal_ai": 341.333333333,
      "useful_tflops": 140.102009787,
      "ideal_payload_gbps": 410.455,
      "valid": true,
      "shape": {
        "m": 1024,
        "n": 1024,
        "k": 1024
      }
    },
    {
      "op": "gemm",
      "stage": "03_float4_load",
      "boundary": "kernel_only_hot",
      "median_ms": 0.592288,
      "p10_ms": 0.591702,
      "p90_ms": 0.593693,
      "iterations": 50,
      "useful_flops": 17179869184,
      "ideal_bytes": 50331648,
      "ideal_ai": 341.333333333,
      "useful_tflops": 29.005937454,
      "ideal_payload_gbps": 84.978,
      "valid": true,
      "shape": {
        "m": 2048,
        "n": 2048,
        "k": 2048
      }
    },
    {
      "op": "gemm",
      "stage": "10_persistent_cta",
      "boundary": "kernel_only_hot",
      "median_ms": 0.741408,
      "p10_ms": 0.740829,
      "p90_ms": 0.742659,
      "iterations": 50,
      "useful_flops": 17179869184,
      "ideal_bytes": 50331648,
      "ideal_ai": 341.333333333,
      "useful_tflops": 23.171950404,
      "ideal_payload_gbps": 67.887,
      "valid": true,
      "shape": {
        "m": 2048,
        "n": 2048,
        "k": 2048
      }
    },
    {
      "op": "gemm",
      "stage": "11_wmma_tf32_tensor_core",
      "boundary": "kernel_only_hot_tf32_input_fp32_accumulate",
      "median_ms": 0.811184,
      "p10_ms": 0.786749,
      "p90_ms": 0.813328,
      "iterations": 50,
      "useful_flops": 17179869184,
      "ideal_bytes": 50331648,
      "ideal_ai": 341.333333333,
      "useful_tflops": 21.178756959,
      "ideal_payload_gbps": 62.047,
      "valid": true,
      "shape": {
        "m": 2048,
        "n": 2048,
        "k": 2048
      }
    },
    {
      "op": "gemm",
      "stage": "12_wmma_shared_reuse",
      "boundary": "kernel_only_hot_tf32_input_fp32_accumulate",
      "median_ms": 0.578144,
      "p10_ms": 0.577312,
      "p90_ms": 0.578925,
      "iterations": 50,
      "useful_flops": 17179869184,
      "ideal_bytes": 50331648,
      "ideal_ai": 341.333333333,
      "useful_tflops": 29.715553169,
      "ideal_payload_gbps": 87.057,
      "valid": true,
      "shape": {
        "m": 2048,
        "n": 2048,
        "k": 2048
      }
    },
    {
      "op": "gemm",
      "stage": "20_cutlass_sm100_tma_umma_2sm",
      "boundary": "kernel_only_hot_fp16_sm103a_tma_umma_tmem",
      "median_ms": 0.02248,
      "p10_ms": 0.021142,
      "p90_ms": 0.023248,
      "iterations": 50,
      "useful_flops": 17179869184,
      "ideal_bytes": 25165824,
      "ideal_ai": 682.666666667,
      "useful_tflops": 764.229062671,
      "ideal_payload_gbps": 1119.476,
      "valid": true,
      "shape": {
        "m": 2048,
        "n": 2048,
        "k": 2048
      }
    },
    {
      "op": "gemm",
      "stage": "03_float4_load",
      "boundary": "kernel_only_hot",
      "median_ms": 4.607728,
      "p10_ms": 4.601382,
      "p90_ms": 4.612672,
      "iterations": 50,
      "useful_flops": 137438953472,
      "ideal_bytes": 201326592,
      "ideal_ai": 682.666666667,
      "useful_tflops": 29.827922425,
      "ideal_payload_gbps": 43.693,
      "valid": true,
      "shape": {
        "m": 4096,
        "n": 4096,
        "k": 4096
      }
    },
    {
      "op": "gemm",
      "stage": "10_persistent_cta",
      "boundary": "kernel_only_hot",
      "median_ms": 5.481184,
      "p10_ms": 5.453462,
      "p90_ms": 5.499562,
      "iterations": 50,
      "useful_flops": 137438953472,
      "ideal_bytes": 201326592,
      "ideal_ai": 682.666666667,
      "useful_tflops": 25.074683376,
      "ideal_payload_gbps": 36.73,
      "valid": true,
      "shape": {
        "m": 4096,
        "n": 4096,
        "k": 4096
      }
    },
    {
      "op": "gemm",
      "stage": "11_wmma_tf32_tensor_core",
      "boundary": "kernel_only_hot_tf32_input_fp32_accumulate",
      "median_ms": 5.81456,
      "p10_ms": 5.80896,
      "p90_ms": 5.818915,
      "iterations": 50,
      "useful_flops": 137438953472,
      "ideal_bytes": 201326592,
      "ideal_ai": 682.666666667,
      "useful_tflops": 23.63703444,
      "ideal_payload_gbps": 34.625,
      "valid": true,
      "shape": {
        "m": 4096,
        "n": 4096,
        "k": 4096
      }
    },
    {
      "op": "gemm",
      "stage": "12_wmma_shared_reuse",
      "boundary": "kernel_only_hot_tf32_input_fp32_accumulate",
      "median_ms": 5.370832,
      "p10_ms": 5.364877,
      "p90_ms": 5.377581,
      "iterations": 50,
      "useful_flops": 137438953472,
      "ideal_bytes": 201326592,
      "ideal_ai": 682.666666667,
      "useful_tflops": 25.589880345,
      "ideal_payload_gbps": 37.485,
      "valid": true,
      "shape": {
        "m": 4096,
        "n": 4096,
        "k": 4096
      }
    },
    {
      "op": "gemm",
      "stage": "20_cutlass_sm100_tma_umma_2sm",
      "boundary": "kernel_only_hot_fp16_sm103a_tma_umma_tmem",
      "median_ms": 0.09016,
      "p10_ms": 0.089693,
      "p90_ms": 0.090794,
      "iterations": 50,
      "useful_flops": 137438953472,
      "ideal_bytes": 100663296,
      "ideal_ai": 1365.333333333,
      "useful_tflops": 1524.389439241,
      "ideal_payload_gbps": 1116.496,
      "valid": true,
      "shape": {
        "m": 4096,
        "n": 4096,
        "k": 4096
      }
    },
    {
      "op": "prefix_sum_device",
      "stage": "20_device_serial",
      "boundary": "kernel_only_hot_devicewide_inclusive",
      "median_ms": 760.168488,
      "p10_ms": 760.088556,
      "p90_ms": 760.391058,
      "iterations": 10,
      "useful_flops": 16777215,
      "ideal_bytes": 134217728,
      "ideal_ai": 0.124999993,
      "useful_tflops": 2.207e-05,
      "ideal_payload_gbps": 0.177,
      "valid": true,
      "shape": {
        "elements": 16777216
      }
    },
    {
      "op": "prefix_sum_device",
      "stage": "21_cub_device_scan",
      "boundary": "kernel_only_hot_devicewide_inclusive",
      "median_ms": 0.046624,
      "p10_ms": 0.044256,
      "p90_ms": 0.049395,
      "iterations": 100,
      "useful_flops": 16777215,
      "ideal_bytes": 134217728,
      "ideal_ai": 0.124999993,
      "useful_tflops": 0.359840739,
      "ideal_payload_gbps": 2878.726,
      "valid": true,
      "shape": {
        "elements": 16777216
      }
    },
    {
      "op": "prefix_sum_device",
      "stage": "22_decoupled_lookback",
      "boundary": "state_reset_plus_kernel_hot_devicewide_inclusive",
      "median_ms": 0.486912,
      "p10_ms": 0.482141,
      "p90_ms": 0.494374,
      "iterations": 100,
      "useful_flops": 16777215,
      "ideal_bytes": 134479876,
      "ideal_ai": 0.124756324,
      "useful_tflops": 0.03445636,
      "ideal_payload_gbps": 276.189,
      "valid": true,
      "shape": {
        "elements": 16777216
      }
    }
  ]
};
