from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def reduce_sum(X, block_n=1024):
    N = T.const("N")
    X: T.Tensor([N], T.float32)
    Y = T.empty([T.ceildiv(N, block_n)], T.float32)
    with T.Kernel(T.ceildiv(N, block_n), threads=256) as bx:
        x = T.alloc_fragment([block_n], T.float32)
        out = T.alloc_fragment([1], T.float32)
        T.copy(X[bx * block_n], x)
        T.reduce_sum(x, out, dim=0, clear=True)
        Y[bx] = out[0]
    return Y


if __name__ == "__main__":
    n = 1 << 22
    x = torch.ones(n, device="cuda")
    y = reduce_sum(x).sum()  # second reduction is explicit in the declared Python boundary
    torch.testing.assert_close(y, x.sum())
    print(bench("reduce_sum", "tilelang_two_stage", lambda: reduce_sum(x).sum(), useful_flops=n - 1, ideal_bytes=4 * n + 4))
