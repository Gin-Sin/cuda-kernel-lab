from __future__ import annotations

import sys
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


@tilelang.jit
def quantize_per_row_int8(X, block_n=1024):
    M, N = T.const("M, N")
    X: T.Tensor([M, N], T.float16)
    Q = T.empty([M, N], T.int8)
    Scales = T.empty([M], T.float32)
    with T.Kernel(M, threads=256) as row:
        values = T.alloc_fragment([1, block_n], T.float32)
        magnitudes = T.alloc_fragment([1, block_n], T.float32)
        row_max = T.alloc_fragment([1], T.float32)
        quantized = T.alloc_fragment([1, block_n], T.int8)
        T.copy(X[row, 0], values)
        for i, j in T.Parallel(1, block_n):
            magnitudes[i, j] = T.abs(values[i, j])
        T.reduce_max(magnitudes, row_max, dim=1, clear=True)
        row_max[0] = T.max(row_max[0] / 127.0, 1.0e-8)
        for i, j in T.Parallel(1, block_n):
            quantized[i, j] = T.cast(
                T.max(-127, T.min(127, T.round(values[i, j] / row_max[0]))),
                T.int8,
            )
        T.copy(quantized, Q[row, 0])
        Scales[row] = row_max[0]
    return Q, Scales


if __name__ == "__main__":
    rows, cols = 32768, 1024
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float16)
    from pytorch_impl import quantize_per_row_int8 as reference

    actual_q, actual_scale = quantize_per_row_int8(x)
    expected_q, expected_scale = reference(x)
    torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=1)
    torch.testing.assert_close(actual_scale, expected_scale, rtol=2e-3, atol=1e-5)
    print(
        bench(
            "quantization",
            "tilelang_per_row_int8",
            lambda: quantize_per_row_int8(x),
            3 * rows * cols,
            3 * rows * cols + 4 * rows,
        )
    )
