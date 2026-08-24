from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


def fused_residual_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    z = x.float() + residual.float()
    inv_rms = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)
    y = (z * inv_rms * gamma.float()).to(x.dtype)
    return z.to(x.dtype), y


if __name__ == "__main__":
    rows, cols = 32768, 1024
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float16)
    residual = torch.randn_like(x)
    gamma = torch.randn(cols, device="cuda", dtype=torch.float16)
    fn = lambda: fused_residual_rmsnorm(x, residual, gamma)
    print(bench("rmsnorm", "pytorch_fused", fn, 5 * rows * cols,
                8 * rows * cols + 2 * cols))
