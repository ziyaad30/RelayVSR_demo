from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import sys
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import the patched RelayVSR Wan transformer without loading model weights."
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Path to the RelayVSR checkout containing refvsr_inference/",
    )
    args = parser.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    package_dir = repo / "refvsr_inference"
    if not package_dir.is_dir():
        print(f"FAIL: not a RelayVSR checkout: {repo}")
        return 2

    sys.path.insert(0, str(repo))
    try:
        diffusers_version = importlib.metadata.version("diffusers")
    except importlib.metadata.PackageNotFoundError:
        print("FAIL: diffusers is not installed. Install diffusers==0.37.1 first.")
        return 2

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Diffusers: {diffusers_version}")
    print(f"RelayVSR: {repo}")

    try:
        module = importlib.import_module("refvsr_inference.models.wan.transformer")
    except Exception as exc:
        import traceback

        print(f"FAIL: Wan transformer import: {type(exc).__name__}: {exc}")
        lines = traceback.format_exc().strip().splitlines()
        print("\n".join(lines[-8:]))
        return 1

    required = ("WanTransformer3DModel", "WanAttnProcessor", "SpatialAttentionSpec")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        print(f"FAIL: expected symbols missing: {', '.join(missing)}")
        return 1

    print("PASS: patched Wan transformer imports successfully")
    print("PASS: WanTransformer3DModel, WanAttnProcessor and SpatialAttentionSpec found")
    print("No model weights were loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
