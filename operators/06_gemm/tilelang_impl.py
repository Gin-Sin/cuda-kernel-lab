from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def gemm(A, B, block_m=128, block_n=128, block_k=32):
    M, N, K = T.const("M, N, K")
    A: T.Tensor([M, K], T.float16)
    B: T.Tensor([K, N], T.float16)
    C = T.empty([M, N], T.float16)
    with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(M, block_m), threads=128) as (bx, by):
        a_s = T.alloc_shared([block_m, block_k], T.float16)
        b_s = T.alloc_shared([block_k, block_n], T.float16)
        acc = T.alloc_fragment([block_m, block_n], T.float32)
        T.clear(acc)
        for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=3):
            T.copy(A[by * block_m, ko * block_k], a_s)
            T.copy(B[ko * block_k, bx * block_n], b_s)
            T.gemm(a_s, b_s, acc)
        T.copy(acc, C[by * block_m, bx * block_n])
    return C


if __name__ == "__main__":
    m = n = k = 4096
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(gemm(a, b), a @ b, rtol=1e-2, atol=1e-2)
    print(bench("gemm", "tilelang_fp16_tc", lambda: gemm(a, b), 2 * m * n * k, 2 * (m * k + k * n + m * n)))
