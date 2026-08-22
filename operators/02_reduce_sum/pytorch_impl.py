from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


if __name__ == "__main__":
    n = 1 << 22
    x = torch.ones(n, device="cuda")
    print(bench("reduce_sum", "pytorch", lambda: x.sum(), useful_flops=n - 1, ideal_bytes=4 * n + 4))
