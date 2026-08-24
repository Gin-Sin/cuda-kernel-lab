from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def transpose_padded(A, block=32):
    M, N = T.const("M, N")
    A: T.Tensor([M, N], T.float32)
    B = T.empty([N, M], T.float32)
    with T.Kernel(T.ceildiv(N, block), T.ceildiv(M, block), threads=256) as (bx, by):
        tile = T.alloc_shared([block, block + 1], T.float32)
        for i, j in T.Parallel(block, block):
            if by * block + i < M and bx * block + j < N:
                tile[i, j] = A[by * block + i, bx * block + j]
        T.sync_threads()
        for i, j in T.Parallel(block, block):
            if by * block + i < M and bx * block + j < N:
                B[bx * block + j, by * block + i] = tile[i, j]
    return B


@tilelang.jit
def transpose_swizzle(A, block=32):
    # TileLang 0.1.13 conservatively warns about the symbolic XOR index.
    # Keep the checker enabled and validate the generated result below.
    M, N = T.const("M, N")
    A: T.Tensor([M, N], T.float32)
    B = T.empty([N, M], T.float32)
    with T.Kernel(T.ceildiv(N, block), T.ceildiv(M, block), threads=256) as (bx, by):
        tile = T.alloc_shared([block, block], T.float32)
        for i, j in T.Parallel(block, block):
            if by * block + i < M and bx * block + j < N:
                tile[i, j ^ i] = A[by * block + i, bx * block + j]
        T.sync_threads()
        for i, j in T.Parallel(block, block):
            if by * block + i < M and bx * block + j < N:
                B[bx * block + j, by * block + i] = tile[i, j ^ i]
    return B


transpose = transpose_padded


if __name__ == "__main__":
    m = n = 8192
    x = torch.randn(m, n, device="cuda")
    torch.testing.assert_close(transpose_padded(x), x.T)
    torch.testing.assert_close(transpose_swizzle(x), x.T)
    print(bench("transpose", "tilelang_padded", lambda: transpose_padded(x), 0, 8 * m * n))
    print(bench("transpose", "tilelang_xor_swizzle", lambda: transpose_swizzle(x), 0, 8 * m * n))
