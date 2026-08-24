#!/usr/bin/env python3
"""Record shape-sensitive and contract-changing experiments separately."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys


def run(binary: pathlib.Path, args: list[str], stage: str | None,
        shape: dict[str, int]) -> list[dict]:
    env = os.environ.copy()
    if stage:
        env["LAB_STAGE"] = stage
    proc = subprocess.run([str(binary), *args], env=env, text=True,
                          capture_output=True)
    sys.stderr.write(proc.stderr)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, proc.args,
                                            proc.stdout, proc.stderr)
    records = []
    for line in proc.stdout.splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            record["shape"] = shape
            records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=pathlib.Path,
                        default=pathlib.Path("build"))
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path("results/b300_extended.json"))
    args = parser.parse_args()
    out: list[dict] = []

    topk = args.build_dir / "topk_bench"
    for rows in (32, 128, 512, 2048, 8192, 16384, 24576, 32768):
        for stage in ("00_serial_insertion", "10_warp_kway_merge",
                      "11_shape_dispatch"):
            out += run(topk, [str(rows), "1024"], stage,
                       {"rows": rows, "cols": 1024, "k": 8})

    softmax = args.build_dir / "softmax_bench"
    for stage in ("01_block_shared", "03_register_cache",
                  "04_online_pair_reduce", "11_cluster_wide_row"):
        out += run(softmax, ["1024", "8192"], stage,
                   {"rows": 1024, "cols": 8192})

    layernorm = args.build_dir / "layernorm_bench"
    for stage in ("01_block_sumsq", "02_welford", "03_float4_shuffle",
                  "11_cluster_wide_row"):
        out += run(layernorm, ["1024", "8192"], stage,
                   {"rows": 1024, "cols": 8192})

    gemm = args.build_dir / "gemm_bench"
    blackwell = args.build_dir / "gemm_blackwell_bench"
    for size in (1024, 2048, 4096):
        shape = {"m": size, "n": size, "k": size}
        for stage in ("03_float4_load", "10_persistent_cta",
                      "11_wmma_tf32_tensor_core", "12_wmma_shared_reuse"):
            out += run(gemm, [str(size)] * 3, stage, shape)
        if blackwell.exists():
            out += run(blackwell, [str(size)] * 3, None, shape)

    device_scan = args.build_dir / "prefix_sum_device_bench"
    for stage in ("20_device_serial", "21_cub_device_scan",
                  "22_decoupled_lookback"):
        out += run(device_scan, [str(1 << 24)], stage,
                   {"elements": 1 << 24})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    invalid = [record for record in out if not record.get("valid", False)]
    print(f"wrote {len(out)} extended measurements to {args.output}")
    if invalid:
        for record in invalid:
            print(f"INVALID: {record.get('op')} / {record.get('stage')} / {record.get('shape')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
