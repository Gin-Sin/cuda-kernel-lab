#!/usr/bin/env python3
"""Run all CUDA stage benchmarks and aggregate their JSON Lines output."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys


BINARIES = [
    "vector_add_bench",
    "reduce_sum_bench",
    "transpose_bench",
    "softmax_bench",
    "layernorm_bench",
    "gemm_bench",
    "topk_bench",
    "prefix_sum_bench",
    "scan_applications_bench",
    "rmsnorm_bench",
    "rope_bench",
    "quantization_bench",
    "quant_dp4a_bench",
    "quant_fp8_kv_bench",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=pathlib.Path, default=pathlib.Path("build"))
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("results/results.json"))
    parser.add_argument("--only", choices=BINARIES)
    args = parser.parse_args()

    records: list[dict] = []
    names = [args.only] if args.only else BINARIES
    for name in names:
        binary = args.build_dir / name
        if not binary.exists():
            print(f"missing benchmark: {binary}", file=sys.stderr)
            return 2
        proc = subprocess.run([str(binary)], text=True, capture_output=True)
        sys.stderr.write(proc.stderr)
        if proc.returncode:
            sys.stderr.write(proc.stdout)
            return proc.returncode
        for line in proc.stdout.splitlines():
            if line.startswith("{"):
                records.append(json.loads(line))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print(f"wrote {len(records)} measurements to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
