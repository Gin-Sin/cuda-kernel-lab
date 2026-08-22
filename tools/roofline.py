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
        roof = min(args.compute_tflops, ai * args.hbm_gbps / 1000.0)
        measured = r["useful_tflops"]
        r["roof_tflops"] = roof
        r["roofline_efficiency"] = measured / roof if roof else math.nan
        r["max_roofline_speedup"] = roof / measured if measured else math.inf
        r["nominal_regime"] = "memory" if ai < ridge else "compute"
    payload = {
        "calibration": {
            "hbm_gbps": args.hbm_gbps,
            "compute_tflops": args.compute_tflops,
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
