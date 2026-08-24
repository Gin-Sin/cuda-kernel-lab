from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def fused_residual_rmsnorm(X, Residual, Gamma, block_n=1024, eps=1e-5):
    M, N = T.const("M, N")
    X: T.Tensor([M, N], T.float16)
    Residual: T.Tensor([M, N], T.float16)
    Gamma: T.Tensor([N], T.float16)
    ResidualOut = T.empty([M, N], T.float16)
    Y = T.empty([M, N], T.float16)
    with T.Kernel(M, threads=256) as row:
        z = T.alloc_fragment([1, block_n], T.float32)
        z2 = T.alloc_fragment([1, block_n], T.float32)
        ss = T.alloc_fragment([1], T.float32)
        for i, j in T.Parallel(1, block_n):
            z[i, j] = X[row, j] + Residual[row, j]
            z2[i, j] = z[i, j] * z[i, j]
            ResidualOut[row, j] = z[i, j]
        T.reduce_sum(z2, ss, dim=1, clear=True)
        for i, j in T.Parallel(1, block_n):
            z2[i, j] = z[i, j] * T.rsqrt(ss[i] / N + eps) * Gamma[j]
        T.copy(z2, Y[row, 0])
    return ResidualOut, Y


if __name__ == "__main__":
    m, n = 32768, 1024
    x = torch.randn(m, n, device="cuda", dtype=torch.float16)
    residual = torch.randn_like(x)
    gamma = torch.randn(n, device="cuda", dtype=torch.float16)
    z_float = x.float() + residual.float()
    z_ref = z_float.half()
    y_ref = (z_float * torch.rsqrt(z_float.square().mean(-1, keepdim=True) + 1e-5)
             * gamma.float()).half()
    z, y = fused_residual_rmsnorm(x, residual, gamma)
    torch.testing.assert_close(z, z_ref)
    torch.testing.assert_close(y, y_ref, rtol=3e-3, atol=3e-3)
    print(bench("rmsnorm", "tilelang_fused",
                lambda: fused_residual_rmsnorm(x, residual, gamma),
                5 * m * n, 8 * m * n + 2 * n))
