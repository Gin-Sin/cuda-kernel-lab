from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


if __name__ == "__main__":
    rows, cols = 32768, 1024
    x = torch.randn(rows, cols, device="cuda")
    print(bench("softmax", "pytorch", lambda: torch.softmax(x, dim=-1), 5 * rows * cols, 8 * rows * cols))
