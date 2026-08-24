from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.python_bench import bench


def quantize_per_row_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric dynamic INT8; one FP32 scale per final-dimension row."""
    amax = x.float().abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp_min(1.0e-8)
    q = torch.round(x.float() / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(-1)


def quantize_per_output_channel_int8(
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel weight quantization for row-major [out, in] weights."""
    if weights.ndim != 2:
        raise ValueError("weights must have shape [out_channels, in_features]")
    return quantize_per_row_int8(weights)


def w8a8_gemv_reference(
    weights: torch.Tensor,
    x: torch.Tensor,
    weight_scales: torch.Tensor,
    x_scale: torch.Tensor,
) -> torch.Tensor:
    """DP4A stage semantics, expressed as an INT32 PyTorch reference."""
    accum = weights.int() @ x.int()
    return accum.float() * weight_scales * x_scale


def quantize_kv_e4m3(
    kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-[token,K/V,head] E4M3 cache quantization with explicit metadata."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("this PyTorch build does not expose float8_e4m3fn")
    amax = kv.float().abs().amax(dim=-1, keepdim=True)
    scale = (amax / 448.0).clamp_min(1.0e-8)
    q = (kv.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale.squeeze(-1)


if __name__ == "__main__":
    rows, cols = 32768, 1024
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float16)
    q, scale = quantize_per_row_int8(x)
    restored = q.float() * scale[:, None]
    max_error = (restored - x.float()).abs().amax(dim=-1)
    assert torch.all(max_error <= scale * 0.51 + 1.0e-6)
    print(
        bench(
            "quantization",
            "pytorch_per_row_int8",
            lambda: quantize_per_row_int8(x),
            3 * rows * cols,
            3 * rows * cols + 4 * rows,
        )
    )
