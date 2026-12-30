from __future__ import annotations

import importlib.util
import os
import platform
import sys


def mb(value: int | float) -> str:
    return f"{value / (1024 ** 2):,.0f} MB"


def main() -> int:
    print("=" * 54)
    print("RelayVSR Demo — Windows / GPU preflight")
    print("=" * 54)
    print(f"OS:       {platform.platform()}")
    print(f"Python:   {sys.version.split()[0]}")
    print(f"Machine:  {platform.machine()}")

    try:
        import torch
    except Exception as exc:
        print(f"\n[FAIL] PyTorch import: {type(exc).__name__}: {exc}")
        return 1

    print(f"PyTorch:  {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available: {cuda_ok}")

    if cuda_ok:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            print(f"\nGPU {index}: {props.name}")
            print(f"  Compute capability: {props.major}.{props.minor}")
            print(f"  VRAM: {mb(props.total_memory)}")
            try:
                free, total = torch.cuda.mem_get_info(index)
                print(f"  VRAM free: {mb(free)} / {mb(total)}")
            except Exception:
                pass
    else:
        print("\n[WARN] CUDA GPU unavailable; GPU inference cannot be tested yet.")

    try:
        import psutil
        mem = psutil.virtual_memory()
        print(f"\nSystem RAM: {mem.total / (1024 ** 3):.1f} GB")
        print(f"Available RAM: {mem.available / (1024 ** 3):.1f} GB")
    except Exception:
        print("\nSystem RAM: psutil not installed (optional for this check)")

    packages = (
        "diffusers",
        "accelerate",
        "safetensors",
        "einops",
        "av",
        "PIL",
        "numpy",
        "triton",
    )
    print("\nPackage availability:")
    for package in packages:
        found = importlib.util.find_spec(package) is not None
        print(f"  {'OK' if found else 'MISSING':7} {package}")

    print("\nPreflight completed. This checks the environment only; it does not load models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
