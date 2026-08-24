# Measurement artifacts

- `b300.json`: unprofiled CUDA-event distributions and derived useful rates.
- `b300_extended.json`: shape sweeps plus Blackwell GEMM and device-wide Prefix boundaries.
- `b300_calibration.jsonl`: independent HBM copy plus FP32, TF32 TensorOp and FP16 TensorOp cuBLAS calibration.
- `ncu_summary.json`: selected throughput and mechanism counters from warmed target launches.
- `raw/`: local `.ncu-rep` reports; ignored because they are large and tool-version specific.

The main aggregate contains 69 correctness-checked points across 11 course operators and their Scan/quantization sub-boundaries; the extended aggregate contains 50/50 valid shape/cross-boundary measurements. There are 73 unique executable CUDA stages/variants after counting Blackwell GEMM and the three device-scan stages once. Scan applications, RoPE, INT8/DP4A/FP8 quantization, Transpose padding/XOR/cp.async, Reduce DSMEM cluster, fused RMSNorm, and Blackwell TMA/UMMA/TMEM reports have exact paths and metric names in `ncu_summary.json`.

The profiler used `--cache-control none`, so these are steady-state/warm-cache observations. NCU duration is deliberately not substituted for the unprofiled median.
