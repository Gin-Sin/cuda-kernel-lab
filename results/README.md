# Measurement artifacts

- `b300.json`: unprofiled CUDA-event distributions and derived useful rates.
- `b300_calibration.jsonl`: independent HBM copy and FP32 cuBLAS calibration.
- `ncu_summary.json`: selected throughput and mechanism counters from warmed target launches.
- `raw/`: local `.ncu-rep` reports; ignored because they are large and tool-version specific.

The profiler used `--cache-control none`, so these are steady-state/warm-cache observations. NCU duration is deliberately not substituted for the unprofiled median.

