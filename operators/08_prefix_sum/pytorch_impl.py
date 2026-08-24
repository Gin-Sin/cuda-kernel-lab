from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


def inclusive_scan(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x, dim=-1, dtype=torch.int32)


def exclusive_scan(x: torch.Tensor) -> torch.Tensor:
    inclusive = inclusive_scan(x)
    return torch.cat((torch.zeros_like(inclusive[..., :1]), inclusive[..., :-1]), dim=-1)


if __name__ == "__main__":
    rows, cols = 32768, 1024
    x = torch.randint(-3, 4, (rows, cols), device="cuda", dtype=torch.int32)
    ref = inclusive_scan(x)
    exclusive = exclusive_scan(x)
    assert ref.shape == x.shape
    torch.testing.assert_close(exclusive[..., 1:], ref[..., :-1])
    useful_adds = rows * (cols - 1)
    ideal_bytes = 8 * rows * cols
    print(bench("prefix_sum", "pytorch_rowwise_int32", lambda: torch.cumsum(x, dim=-1, dtype=torch.int32), useful_adds, ideal_bytes))
