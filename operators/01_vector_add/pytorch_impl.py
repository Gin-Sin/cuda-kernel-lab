from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.python_bench import bench


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b


if __name__ == "__main__":
    n = 1 << 26
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    print(bench("vector_add", "pytorch", lambda: vector_add(a, b), useful_flops=n, ideal_bytes=12 * n))
