from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def softmax(X, block_n=1024):
    M, N = T.const("M, N")
    X: T.Tensor([M, N], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(M, threads=256) as row:
        x = T.alloc_fragment([1, block_n], T.float32)
        ex = T.alloc_fragment([1, block_n], T.float32)
        m = T.alloc_fragment([1], T.float32)
        s = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0], x)
        T.reduce_max(x, m, dim=1, clear=True)
        for i, j in T.Parallel(1, block_n):
            ex[i, j] = T.exp(x[i, j] - m[i])
        T.reduce_sum(ex, s, dim=1, clear=True)
        for i, j in T.Parallel(1, block_n):
            ex[i, j] /= s[i]
        T.copy(ex, Y[row, 0])
    return Y


if __name__ == "__main__":
    rows, cols = 32768, 1024
    x = torch.randn(rows, cols, device="cuda")
    torch.testing.assert_close(softmax(x), torch.softmax(x, -1), rtol=1e-5, atol=1e-6)
    print(bench("softmax", "tilelang", lambda: softmax(x), 5 * rows * cols, 8 * rows * cols))
