from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench
from pytorch_impl import rope_split as torch_rope_split


@tilelang.jit
def rope_split(X, Cos, Sin, Positions, rotary_dim=128):
    Tokens, Heads, Dim, MaxPos = T.const("Tokens, Heads, Dim, MaxPos")
    X: T.Tensor([Tokens, Heads, Dim], T.float16)
    Cos: T.Tensor([MaxPos, rotary_dim // 2], T.float16)
    Sin: T.Tensor([MaxPos, rotary_dim // 2], T.float16)
    Positions: T.Tensor([Tokens], T.int32)
    Y = T.empty([Tokens, Heads, Dim], T.float16)
    with T.Kernel(Tokens, Heads, threads=64) as (token, head):
        for i in T.Parallel(rotary_dim // 2):
            a = T.cast(X[token, head, i], T.float32)
            b = T.cast(X[token, head, i + rotary_dim // 2], T.float32)
            c = T.cast(Cos[Positions[token], i], T.float32)
            s = T.cast(Sin[Positions[token], i], T.float32)
            Y[token, head, i] = a * c - b * s
            Y[token, head, i + rotary_dim // 2] = a * s + b * c
    return Y


if __name__ == "__main__":
    tokens, hq, hkv, dim, offset = 16384, 32, 8, 128, 128
    q = torch.randn(tokens, hq, dim, device="cuda", dtype=torch.float16)
    k = torch.randn(tokens, hkv, dim, device="cuda", dtype=torch.float16)
    positions = torch.arange(tokens, device="cuda", dtype=torch.int32) + offset
    freq = torch.arange(dim // 2, device="cuda", dtype=torch.float32)
    inv = 10000.0 ** (-2.0 * freq / dim)
    angle = torch.arange(tokens + offset, device="cuda")[:, None] * inv[None, :]
    cos, sin = angle.cos().half(), angle.sin().half()
    torch.testing.assert_close(rope_split(q, cos, sin, positions),
                               torch_rope_split(q, cos, sin, positions.long()),
                               rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(rope_split(k, cos, sin, positions),
                               torch_rope_split(k, cos, sin, positions.long()),
                               rtol=3e-3, atol=3e-3)
    pairs = tokens * (hq + hkv) * (dim // 2)
    ideal_bytes = 4 * tokens * (hq + hkv) * dim + 4 * tokens * (dim // 2) + 4 * tokens
    print(bench("rope", "tilelang_split_cached",
                lambda: (rope_split(q, cos, sin, positions),
                         rope_split(k, cos, sin, positions)),
                6 * pairs, ideal_bytes))
