from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


if __name__ == "__main__":
    rows, cols, k = 32768, 1024, 8
    x = torch.rand(rows, cols, device="cuda", dtype=torch.float32)
    values, indices = torch.topk(x, k, dim=-1)
    assert values.shape == indices.shape == (rows, k)
    ideal_bytes = 4 * rows * cols + 8 * rows * k
    print(bench("topk", "pytorch_k8", lambda: torch.topk(x, k, dim=-1), 0, ideal_bytes))
