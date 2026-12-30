"""Apply the tested non-Triton SDPA path to an upstream RelayVSR checkout.

Run from RelayVSR_demo:
    python apply_wan_sdpa_patch.py --repo C:\\path\\to\\RelayVSR

The script creates .pre_sdpa backups and refuses unknown source layouts.
"""
from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one {label} match; found {count}. No files changed.")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path, help="Root of the upstream RelayVSR checkout")
    parser.add_argument(
        "--sdpa-file",
        type=Path,
        default=Path(__file__).with_name("wan_sdpa.py"),
        help="Path to the tested wan_sdpa.py implementation",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    source = args.sdpa_file.resolve()
    transformer = repo / "refvsr_inference" / "models" / "wan" / "transformer.py"
    spatial = repo / "refvsr_inference" / "models" / "wan" / "spatial_attention.py"

    if not transformer.is_file() or not spatial.is_file() or not source.is_file():
        raise SystemExit("ERROR: expected upstream Wan files or wan_sdpa.py were not found.")
    if ".pre_sdpa" in transformer.name:
        raise SystemExit("ERROR: invalid transformer path.")

    t = transformer.read_text(encoding="utf-8")
    s = source.read_text(encoding="utf-8")

    if "SDPA_PATCH_APPLIED" in t:
        raise SystemExit("SDPA patch is already applied.")
    if "import triton" not in spatial.read_text(encoding="utf-8"):
        raise SystemExit("Upstream spatial_attention.py is not the expected Triton implementation.")

    # Remove the PyTorch FlexAttention imports. The SDPA inference path below
    # returns SpatialAttentionSpec before any Flex mask construction.
    # Postpone annotations because upstream evaluates BlockMask union annotations.
    if "from __future__ import annotations" not in t:
        t = t.replace("import math\\n", "from __future__ import annotations\\n\\nimport math\\n", 1)

    t = replace_once(
        t,
        "from torch.nn.attention.flex_attention import (\n    BlockMask,\n    create_block_mask,\n)\nfrom torch.nn.attention.flex_attention import (\n    flex_attention as _flex_attention,\n)\n",
        "# SDPA_PATCH_APPLIED: no FlexAttention/Triton import in the inference path.\n",
        "FlexAttention import block",
    )
    t = t.replace("BlockMask", "object")

    t = replace_once(
        t,
        'if spatial_attention_backend not in ("flex", "triton"):\n            raise ValueError("spatial_attention_backend must be flex or triton")',
        'if spatial_attention_backend not in ("flex", "triton", "sdpa"):\n'
        '            raise ValueError("spatial_attention_backend must be flex, triton or sdpa")',
        "backend validation",
    )
    t = replace_once(
        t,
        'and self.config.spatial_attention_backend == "triton"\n            and not self.training',
        'and self.config.spatial_attention_backend in ("triton", "sdpa")\n'
        '            and not self.training',
        "full-sequence SDPA routing",
    )
    t = replace_once(
        t,
        'if hidden_states.is_cuda and self.config.spatial_attention_backend == "triton":',
        'if hidden_states.is_cuda and self.config.spatial_attention_backend in ("triton", "sdpa"):',
        "streaming SDPA routing",
    )

    # The SDPA mode is intentionally inference-only and requires a local spatial
    # window; never silently fall back to FlexAttention if configuration is wrong.
    anchor = '        cache_key = self._block_causal_mask_cache_key(device, num_frames, frame_seqlen) + (\n'
    guard = (
        '        if self.config.spatial_attention_backend == "sdpa":\n'
        '            raise RuntimeError(\n'
        '                "SDPA backend requires local spatial attention in inference mode; "\n'
        '                "configure spatial_window_size and use torch.inference_mode()."\n'
        '            )\n\n'
    )
    t = replace_once(t, anchor, guard + anchor, "SDPA no-Flex fallback guard")

    # Replace the Flex dispatcher and its compiled-kernel helpers with SDPA only.
    function_start = t.index("def _run_flex_attention(")
    function_end = t.index("def _validate_attention_config(", function_start)
    sdpa_dispatch = """def _run_flex_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    block_mask: object | SpatialAttentionSpec | None,
) -> torch.Tensor:
    if attention_mask is not None:
        raise ValueError("SDPA spatial attention does not accept a separate attention_mask.")
    if not isinstance(block_mask, SpatialAttentionSpec):
        raise RuntimeError("SDPA-only RelayVSR patch received a Flex BlockMask.")
    return spatial_attention(query.to(value.dtype), key.to(value.dtype), value, block_mask)


"""
    t = t[:function_start] + sdpa_dispatch + t[function_end:]

    # Validate the complete transformed source before touching the checkout.
    ast.parse(t, filename=str(transformer))
    ast.parse(s, filename=str(source))
    if "from torch.nn.attention.flex_attention" in t or "import triton" in s:
        raise RuntimeError("Patch validation failed: a FlexAttention/Triton import remains.")
    if "SDPA_PATCH_APPLIED" not in t or '("flex", "triton", "sdpa")' not in t:
        raise RuntimeError("Patch validation failed: SDPA routing was not installed.")

    # Back up both files before writing anything.
    transformer_backup = transformer.with_suffix(transformer.suffix + ".pre_sdpa")
    spatial_backup = spatial.with_suffix(spatial.suffix + ".pre_sdpa")
    if transformer_backup.exists() or spatial_backup.exists():
        raise SystemExit("ERROR: backup already exists; refusing to overwrite prior backups.")

    shutil.copy2(transformer, transformer_backup)
    shutil.copy2(spatial, spatial_backup)
    transformer.write_text(t, encoding="utf-8", newline="\n")
    spatial.write_text(s, encoding="utf-8", newline="\n")

    print("PASS: SDPA patch applied.")
    print(f"Transformer: {transformer}")
    print(f"Spatial attention: {spatial}")
    print("Backups: *.pre_sdpa")
    print('Configure spatial_attention_backend="sdpa" and run inference under torch.inference_mode().')


if __name__ == "__main__":
    main()
