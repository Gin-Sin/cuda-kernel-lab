from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


if __name__ == "__main__":
    m = n = k = 1024
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    print(bench("gemm", "pytorch_sgemm", lambda: a @ b, 2 * m * n * k, 4 * (m * k + k * n + m * n)))
