#!/usr/bin/env python3
"""Turn measured JSON + calibration JSONL into file:// friendly site data."""

from __future__ import annotations

import argparse
import json
import pathlib


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results", type=pathlib.Path)
    p.add_argument("calibration", type=pathlib.Path)
    p.add_argument("--output", type=pathlib.Path, default=pathlib.Path("docs/data/results.js"))
    args = p.parse_args()
    cal = [json.loads(line) for line in args.calibration.read_text().splitlines() if line.startswith("{")]
    hbm = next(x for x in cal if x["calibration"] == "hbm_copy")
    compute = next(x for x in cal if x["calibration"] == "fp32_cublas_pedantic")
    tf32 = next((x for x in cal if x["calibration"] == "tf32_cublas_tensorop"), None)
    fp16 = next((x for x in cal if x["calibration"] == "fp16_cublas_tensorop"), None)
    payload = {
        "calibration": {
            "gpu": "NVIDIA B300 SXM6 AC",
            "cuda": "13.0.88",
            "architecture": "sm_103",
            "hbm_gbps": hbm["sustained_gbps"],
            "hbm_median_ms": hbm["median_ms"],
            "hbm_working_set_bytes": hbm["working_set_bytes"],
            "compute_tflops": compute["sustained_tflops"],
            "compute_mode": "cuBLAS SGEMM CUBLAS_PEDANTIC_MATH, FP32",
            "tf32_compute_tflops": tf32["sustained_tflops"] if tf32 else None,
            "fp16_compute_tflops": fp16["sustained_tflops"] if fp16 else None,
            "ridge_flop_per_byte": compute["sustained_tflops"] * 1000 / hbm["sustained_gbps"],
        },
        "records": json.loads(args.results.read_text()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("window.KERNEL_LAB_DATA = " + json.dumps(payload, ensure_ascii=False, indent=2) + ";\n")


if __name__ == "__main__":
    main()
