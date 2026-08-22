from __future__ import annotations

import json
import statistics
from typing import Callable

import torch


def bench(op: str, stage: str, fn: Callable[[], torch.Tensor], useful_flops: int, ideal_bytes: int,
          warmup: int = 20, iterations: int = 100) -> str:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    samples.sort()
    median = statistics.median(samples)
    seconds = median * 1e-3
    record = {
        "op": op, "stage": stage, "boundary": "kernel_only_hot",
        "median_ms": median, "p10_ms": samples[int(0.1 * (iterations - 1))],
        "p90_ms": samples[int(0.9 * (iterations - 1))], "iterations": iterations,
        "useful_flops": useful_flops, "ideal_bytes": ideal_bytes,
        "ideal_ai": useful_flops / ideal_bytes,
        "useful_tflops": useful_flops / seconds / 1e12,
        "ideal_payload_gbps": ideal_bytes / seconds / 1e9,
    }
    return json.dumps(record)

