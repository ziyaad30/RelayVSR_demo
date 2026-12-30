"""Verify an applied RelayVSR Wan SDPA patch without loading model weights.

Run from this repository:
    python verify_wan_sdpa_patch.py
or:
    python verify_wan_sdpa_patch.py --repo C:\\path\\to\\RelayVSR
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import sys
from pathlib import Path

import torch


def load_module(path: Path):
    name = "relayvsr_sdpa_verify"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load SDPA module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "RelayVSR",
        help="Upstream RelayVSR checkout (default: sibling folder named RelayVSR)",
    )
    args = parser.parse_args()

    wan_dir = args.repo / "refvsr_inference" / "models" / "wan"
    transformer_path = wan_dir / "transformer.py"
    spatial_path = wan_dir / "spatial_attention.py"

    for path in (transformer_path, spatial_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing patched upstream file: {path}")

    transformer_source = transformer_path.read_text(encoding="utf-8")
    spatial_source = spatial_path.read_text(encoding="utf-8")

    ast.parse(transformer_source, filename=str(transformer_path))
    ast.parse(spatial_source, filename=str(spatial_path))
    print("PASS: both patched Python files parse")

    if "torch.nn.attention.flex_attention" in transformer_source:
        raise AssertionError("FlexAttention import remains in transformer.py")
    # Upstream call sites retain this compatibility wrapper name.
    # Verify its implementation dispatches to SDPA, not FlexAttention.
    tree = ast.parse(transformer_source, filename=str(transformer_path))
    wrapper = next(
        (
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "_run_flex_attention"
        ),
        None,
    )
    if wrapper is None:
        raise AssertionError("SDPA compatibility wrapper is missing")
    wrapper_source = ast.get_source_segment(transformer_source, wrapper) or ""
    wrapper_calls = {
        node.func.id
        for node in ast.walk(wrapper)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    if "_flex_attention" in wrapper_calls or "create_block_mask" in wrapper_calls:
        raise AssertionError("FlexAttention implementation remains inside compatibility wrapper")
    if "spatial_attention" not in wrapper_calls:
        raise AssertionError("Compatibility wrapper does not call the SDPA implementation")
    print("PASS: no FlexAttention import; compatibility wrapper dispatches to SDPA")

    if "import triton" in spatial_source or "from triton" in spatial_source:
        raise AssertionError("Triton import remains in spatial_attention.py")
    print("PASS: spatial attention has no Triton import")

    if '("flex", "triton", "sdpa")' not in transformer_source:
        raise AssertionError('Transformer backend validation does not include "sdpa"')
    if 'self.config.spatial_attention_backend in ("triton", "sdpa")' not in transformer_source:
        raise AssertionError("Full-sequence SDPA route was not found")
    if 'self.config.spatial_attention_backend == "sdpa"' not in transformer_source:
        raise AssertionError("SDPA fallthrough guard was not found")
    if 'if hidden_states.is_cuda and self.config.spatial_attention_backend in ("triton", "sdpa"):' not in transformer_source:
        raise AssertionError("Streaming SDPA route was not found")
    print('PASS: "sdpa" backend selector, full-sequence and streaming routes are present')

    module = load_module(spatial_path)
    if not callable(getattr(module, "spatial_attention", None)):
        raise AssertionError("spatial_attention() is missing")
    print("PASS: patched SDPA module imports")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    batch, frames, height, width, heads, head_dim = 1, 2, 3, 4, 2, 8
    tokens = frames * height * width
    q = torch.randn(batch, tokens, heads, head_dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    attention_spec = module.SpatialAttentionSpec(
        frames=frames,
        height=height,
        width=width,
        window_height=2,
        window_width=2,
        temporal_window=2,
    )

    with torch.inference_mode():
        output = module.spatial_attention(q, k, v, attention_spec)

    if output.shape != q.shape:
        raise AssertionError(f"Unexpected output shape: {tuple(output.shape)}")
    if not torch.isfinite(output).all().item():
        raise AssertionError("SDPA output contains NaN or Inf")

    print(f"PASS: SDPA forward ({device}, {dtype}), shape={tuple(output.shape)}")
    print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
    print("PASS: Wan SDPA patch verification complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
