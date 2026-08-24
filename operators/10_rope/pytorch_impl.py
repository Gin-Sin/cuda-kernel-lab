from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


def rope_split(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               positions: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    c = cos[positions].unsqueeze(1).float()
    s = sin[positions].unsqueeze(1).float()
    a, b = x[..., :half].float(), x[..., half:].float()
    return torch.cat((a * c - b * s, a * s + b * c), dim=-1).to(x.dtype)


def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     positions: torch.Tensor) -> torch.Tensor:
    pair = x.float().reshape(*x.shape[:-1], -1, 2)
    c = cos[positions].unsqueeze(1).float()
    s = sin[positions].unsqueeze(1).float()
    a, b = pair[..., 0], pair[..., 1]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2).to(x.dtype)


if __name__ == "__main__":
    tokens, hq, hkv, dim, offset = 16384, 32, 8, 128, 128
    q = torch.randn(tokens, hq, dim, device="cuda", dtype=torch.float16)
    k = torch.randn(tokens, hkv, dim, device="cuda", dtype=torch.float16)
    positions = torch.arange(tokens, device="cuda", dtype=torch.long) + offset
    freq = torch.arange(dim // 2, device="cuda", dtype=torch.float32)
    inv = 10000.0 ** (-2.0 * freq / dim)
    angle = torch.arange(tokens + offset, device="cuda")[:, None] * inv[None, :]
    cos, sin = angle.cos().half(), angle.sin().half()
    fn = lambda: (rope_split(q, cos, sin, positions), rope_split(k, cos, sin, positions))
    pairs = tokens * (hq + hkv) * (dim // 2)
    ideal_bytes = 4 * tokens * (hq + hkv) * dim + 4 * tokens * (dim // 2) + 4 * tokens
    print(bench("rope", "pytorch_split_cached", fn, 6 * pairs, ideal_bytes))
