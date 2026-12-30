"""Small CUDA backend probe for the non-Triton RelayVSR port.

This does not install packages, import Triton, or load model checkpoints.
Run inside the existing comfyui environment:
    python backend_probe.py
"""
from __future__ import annotations

import sys
import traceback

import torch
import torch.nn.functional as F


def run(name, fn):
    try:
        result = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"PASS  {name}")
        return True
    except Exception as exc:
        print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    print("=" * 58)
    print("RelayVSR — non-Triton CUDA backend probe")
    print("=" * 58)
    print(f"Python:  {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA:    {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("FAIL  CUDA is unavailable")
        return 1

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"GPU:     {props.name} ({props.major}.{props.minor})")
    print("Backend: PyTorch FP16 + SDPA; Triton is not imported")
    passed = []

    def fp16_matmul():
        a = torch.randn((128, 128), device=device, dtype=torch.float16)
        b = torch.randn((128, 128), device=device, dtype=torch.float16)
        out = a @ b
        assert out.shape == (128, 128) and torch.isfinite(out).all().item()

    def fp16_conv2d():
        x = torch.randn((1, 3, 64, 64), device=device, dtype=torch.float16)
        layer = torch.nn.Conv2d(3, 16, 3, padding=1).to(device=device, dtype=torch.float16)
        out = layer(x)
        assert out.shape == (1, 16, 64, 64) and torch.isfinite(out).all().item()

    def fp16_conv3d():
        x = torch.randn((1, 4, 8, 16, 16), device=device, dtype=torch.float16)
        layer = torch.nn.Conv3d(4, 8, 3, padding=1).to(device=device, dtype=torch.float16)
        out = layer(x)
        assert out.shape == (1, 8, 8, 16, 16) and torch.isfinite(out).all().item()

    def fp16_sdpa():
        q = torch.randn((1, 4, 64, 64), device=device, dtype=torch.float16)
        k = torch.randn((1, 4, 64, 64), device=device, dtype=torch.float16)
        v = torch.randn((1, 4, 64, 64), device=device, dtype=torch.float16)
        out = F.scaled_dot_product_attention(q, k, v)
        assert out.shape == q.shape and torch.isfinite(out).all().item()

    def rms_norm():
        layer = torch.nn.RMSNorm(64).to(device=device, dtype=torch.float16)
        x = torch.randn((1, 32, 64), device=device, dtype=torch.float16)
        out = layer(x)
        assert out.shape == x.shape and torch.isfinite(out).all().item()

    for name, fn in (
        ("FP16 matrix multiplication", fp16_matmul),
        ("FP16 Conv2d", fp16_conv2d),
        ("FP16 Conv3d", fp16_conv3d),
        ("FP16 scaled-dot-product attention", fp16_sdpa),
        ("FP16 RMSNorm", rms_norm),
    ):
        passed.append(run(name, fn))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        print(f"VRAM after probe: {free_bytes / 1024**2:.0f} MB free / {total_bytes / 1024**2:.0f} MB")
    except Exception:
        pass

    count = sum(passed)
    print(f"\nResult: {count}/{len(passed)} backend tests passed")
    return 0 if count == len(passed) else 2


if __name__ == "__main__":
    raise SystemExit(main())
