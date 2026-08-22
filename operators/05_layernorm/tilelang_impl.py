from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def layernorm(X, Gamma, Beta, block_n=1024, eps=1e-5):
    M, N = T.const("M, N")
    X: T.Tensor([M, N], T.float32)
    Gamma: T.Tensor([N], T.float32)
    Beta: T.Tensor([N], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(M, threads=256) as row:
        x = T.alloc_fragment([1, block_n], T.float32)
        x2 = T.alloc_fragment([1, block_n], T.float32)
        sm = T.alloc_fragment([1], T.float32)
        ss = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0], x)
        for i, j in T.Parallel(1, block_n):
            x2[i, j] = x[i, j] * x[i, j]
        T.reduce_sum(x, sm, dim=1, clear=True)
        T.reduce_sum(x2, ss, dim=1, clear=True)
        for i, j in T.Parallel(1, block_n):
            mean = sm[i] / N
            inv = T.rsqrt(ss[i] / N - mean * mean + eps)
            x2[i, j] = (x[i, j] - mean) * inv * Gamma[j] + Beta[j]
        T.copy(x2, Y[row, 0])
    return Y


if __name__ == "__main__":
    m, n = 32768, 1024
    x = torch.randn(m, n, device="cuda")
    g = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    ref = torch.nn.functional.layer_norm(x, (n,), g, b)
    torch.testing.assert_close(layernorm(x, g, b), ref, rtol=1e-4, atol=1e-4)
    print(bench("layernorm", "tilelang", lambda: layernorm(x, g, b), 8 * m * n, 8 * m * n + 8 * n))
