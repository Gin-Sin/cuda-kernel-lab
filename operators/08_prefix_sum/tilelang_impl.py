from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def prefix_sum(X, block_n=1024):
    M, N = T.const("M, N")
    X: T.Tensor([M, N], T.int32)
    Y = T.empty([M, N], T.int32)
    with T.Kernel(M, threads=256) as row:
        tile = T.alloc_shared([block_n], T.int32)
        T.copy(X[row, 0], tile)
        T.cumsum(tile, dim=0)
        T.copy(tile, Y[row, 0])
    return Y


if __name__ == "__main__":
    rows, cols = 32768, 1024
    x = torch.randint(-3, 4, (rows, cols), device="cuda", dtype=torch.int32)
    torch.testing.assert_close(prefix_sum(x), torch.cumsum(x, dim=-1, dtype=torch.int32))
    useful_adds = rows * (cols - 1)
    ideal_bytes = 8 * rows * cols
    print(bench("prefix_sum", "tilelang_scan_intrinsic", lambda: prefix_sum(x), useful_adds, ideal_bytes))
