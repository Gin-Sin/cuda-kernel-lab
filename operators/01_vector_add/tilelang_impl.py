from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.python_bench import bench


@tilelang.jit
def vector_add(A, B, block=256):
    N = T.const("N")
    A: T.Tensor([N], T.float32)
    B: T.Tensor([N], T.float32)
    C = T.empty([N], T.float32)
    with T.Kernel(T.ceildiv(N, block), threads=block) as bx:
        for i in T.Parallel(block):
            idx = bx * block + i
            if idx < N:
                C[idx] = A[idx] + B[idx]
    return C


if __name__ == "__main__":
    n = 1 << 26
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    torch.testing.assert_close(vector_add(a, b), a + b)
    print(bench("vector_add", "tilelang", lambda: vector_add(a, b), useful_flops=n, ideal_bytes=12 * n))
