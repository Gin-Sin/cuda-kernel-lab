#!/usr/bin/env python3
"""Add calibrated Roofline ceilings and headroom to benchmark records."""

from __future__ import annotations

import argparse
import json
import math
import pathlib


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input", type=pathlib.Path)
    p.add_argument("--hbm-gbps", type=float, required=True, help="independently calibrated sustained HBM GB/s")
    p.add_argument("--compute-tflops", type=float, required=True, help="matching independently calibrated compute TFLOP/s")
    p.add_argument("--tf32-compute-tflops", type=float)
    p.add_argument("--fp16-compute-tflops", type=float)
    p.add_argument("--output", type=pathlib.Path, default=pathlib.Path("docs/data/roofline.json"))
    p.add_argument("--memory-latency-ns", type=float, default=500.0)
    args = p.parse_args()

    records = json.loads(args.input.read_text())
    ridge = args.compute_tflops * 1000.0 / args.hbm_gbps
    inflight_mb = args.memory_latency_ns * 1e-9 * args.hbm_gbps * 1e9 / 1e6
    for r in records:
        ai = r["ideal_ai"]
        if ai <= 0:
            r["roof_tflops"] = None
            r["roofline_efficiency"] = None
            r["max_roofline_speedup"] = None
            r["nominal_regime"] = "byte-only"
            r["byte_roof_efficiency"] = r["ideal_payload_gbps"] / args.hbm_gbps
            continue
        boundary = r.get("boundary", "")
        if "fp16" in boundary and args.fp16_compute_tflops:
            compute_roof = args.fp16_compute_tflops
            r["compute_roof_mode"] = "fp16_tensorop"
        elif "tf32" in boundary and args.tf32_compute_tflops:
            compute_roof = args.tf32_compute_tflops
            r["compute_roof_mode"] = "tf32_tensorop"
        else:
            compute_roof = args.compute_tflops
            r["compute_roof_mode"] = "fp32_pedantic"
        record_ridge = compute_roof * 1000.0 / args.hbm_gbps
        roof = min(compute_roof, ai * args.hbm_gbps / 1000.0)
        measured = r["useful_tflops"]
        r["roof_tflops"] = roof
        r["roofline_efficiency"] = measured / roof if roof else math.nan
        r["max_roofline_speedup"] = roof / measured if measured else math.inf
        r["nominal_regime"] = "memory" if ai < record_ridge else "compute"
    payload = {
        "calibration": {
            "hbm_gbps": args.hbm_gbps,
            "compute_tflops": args.compute_tflops,
            "tf32_compute_tflops": args.tf32_compute_tflops,
            "fp16_compute_tflops": args.fp16_compute_tflops,
            "ridge_flop_per_byte": ridge,
            "assumed_memory_latency_ns_for_littles_law": args.memory_latency_ns,
            "required_inflight_mb": inflight_mb,
            "note": "Roofs must come from independent saturated benchmarks; ideal-byte points are not NCU traffic measurements.",
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
