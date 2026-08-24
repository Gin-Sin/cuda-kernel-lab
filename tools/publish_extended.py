#!/usr/bin/env python3
"""Publish shape sweeps and cross-boundary experiments for the static site."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default="results/b300_extended.json")
    parser.add_argument("--output", default="docs/data/extended.js")
    args = parser.parse_args()

    source = Path(args.input)
    output = Path(args.output)
    records = json.loads(source.read_text())
    if not isinstance(records, list):
        raise SystemExit(f"{source} must contain a JSON array")

    invalid = [record for record in records if not record.get("valid", False)]
    payload = {
        "source": str(source),
        "record_count": len(records),
        "all_valid": not invalid,
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "window.KERNEL_LAB_EXTENDED = "
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + ";\n"
    )
    print(f"wrote {output}: {len(records)} records, {len(invalid)} invalid")


if __name__ == "__main__":
    main()
