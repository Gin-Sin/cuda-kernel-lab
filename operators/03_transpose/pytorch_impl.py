from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


if __name__ == "__main__":
    rows = cols = 8192
    x = torch.randn(rows, cols, device="cuda")
    print(bench("transpose", "pytorch_contiguous", lambda: x.T.contiguous(), 0, 8 * rows * cols))
