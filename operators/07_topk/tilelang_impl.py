from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def topk(X, k=8, block_m=8, threads=256):
    M, N = T.const("M, N")
    X: T.Tensor([M, N], T.float32)
    Values = T.empty([M, k], T.float32)
    Indices = T.empty([M, k], T.int32)
    with T.Kernel(T.ceildiv(M, block_m), threads=threads) as bx:
        tile = T.alloc_fragment([block_m, N], T.float32)
        row_max = T.alloc_fragment([block_m], T.float32)
        candidate = T.alloc_fragment([block_m, N], T.int32)
        row_index = T.alloc_fragment([block_m], T.int32)
        T.copy(X[bx * block_m, 0], tile)
        for rank in T.serial(k):
            T.reduce_max(tile, row_max, dim=1, clear=True)
            T.fill(candidate, -1)
            for i, j in T.Parallel(block_m, N):
                candidate[i, j] = T.if_then_else(tile[i, j] == row_max[i], j, -1)
            T.reduce_max(candidate, row_index, dim=1, clear=True)
            for i, j in T.Parallel(block_m, N):
                tile[i, j] = T.if_then_else(j == row_index[i], -T.infinity(T.float32), tile[i, j])
            for i in T.Parallel(block_m):
                if bx * block_m + i < M:
                    Values[bx * block_m + i, rank] = row_max[i]
                    Indices[bx * block_m + i, rank] = row_index[i]
    return Values, Indices


if __name__ == "__main__":
    rows, cols, k = 4096, 1024, 8
    x = torch.rand(rows, cols, device="cuda", dtype=torch.float32)
    values, indices = topk(x)
    ref_values, _ = torch.topk(x, k, dim=-1)
    torch.testing.assert_close(values, ref_values)
    gathered = torch.gather(x, 1, indices.to(torch.int64))
    torch.testing.assert_close(gathered, values)
    ideal_bytes = 4 * rows * cols + 8 * rows * k
    print(bench("topk", "tilelang_repeated_select_k8", lambda: topk(x), 0, ideal_bytes))
