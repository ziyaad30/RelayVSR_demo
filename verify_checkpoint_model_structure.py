from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import diffusers
import accelerate
from accelerate import init_empty_weights
from safetensors import safe_open

RELAYVSR_ROOT = Path(r"C:\\Users\\User\\Desktop\\tests\\RelayVSR")
WAN_PATH = RELAYVSR_ROOT / "weights" / "wan.safetensors"
FLASH_PATH = RELAYVSR_ROOT / "weights" / "flash.safetensors"


def checkpoint_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()}


def compare_shapes(label: str, model: torch.nn.Module, expected: dict[str, tuple[int, ...]]) -> None:
    actual_state = model.state_dict()
    actual = {key: tuple(value.shape) for key, value in actual_state.items()}
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = [
        (key, expected[key], actual[key])
        for key in sorted(set(expected) & set(actual))
        if expected[key] != actual[key]
    ]

    if missing or unexpected or mismatched:
        print(f"FAIL: {label} checkpoint/model structure mismatch")
        if missing:
            print("Missing model keys:", ", ".join(missing[:12]))
        if unexpected:
            print("Unexpected model keys:", ", ".join(unexpected[:12]))
        if mismatched:
            print("Shape mismatches:")
            for key, wanted, found in mismatched[:12]:
                print(f"  {key}: checkpoint={wanted}, model={found}")
        raise RuntimeError(f"{label} structure validation failed.")

    parameter_count = sum(value.numel() for value in actual_state.values())
    print(
        f"PASS: {label}: {len(expected):,} tensor keys and all shapes match "
        f"({parameter_count:,} parameters)."
    )


def main() -> None:
    print("RelayVSR checkpoint/model structure validation")
    print(f"PyTorch: {torch.__version__}")
    print(f"Diffusers: {diffusers.__version__}")
    print(f"Accelerate: {accelerate.__version__}")

    for path in (WAN_PATH, FLASH_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

    if str(RELAYVSR_ROOT) not in sys.path:
        sys.path.insert(0, str(RELAYVSR_ROOT))

    from refvsr_inference.models.flash.model import FlashVSRConditionNet
    from refvsr_inference.models.wan.transformer import WanTransformer3DModel

    with safe_open(str(WAN_PATH), framework="pt", device="cpu") as handle:
        wan_metadata = handle.metadata() or {}
        if wan_metadata.get("format") != "refvsr-wan-v1":
            raise RuntimeError("Unexpected Wan checkpoint format.")
        wan_config = json.loads(wan_metadata["config"])
        prompt_shape = handle.get_slice("prompt_embeds").get_shape()
        wan_expected = {
            key: tuple(handle.get_slice(key).get_shape())
            for key in handle.keys()
        }

    with safe_open(str(FLASH_PATH), framework="pt", device="cpu") as handle:
        flash_metadata = handle.metadata() or {}
        if flash_metadata.get("format") != "refvsr-flash-v1":
            raise RuntimeError("Unexpected Flash checkpoint format.")
        flash_config = json.loads(flash_metadata["config"])
        flash_expected = {
            key: tuple(handle.get_slice(key).get_shape())
            for key in handle.keys()
        }

    # Check the patched non-Triton route, not the checkpoint's Triton default.
    wan_config["spatial_attention_backend"] = "sdpa"
    flash_config.setdefault("spatial_attention", {})["backend"] = "sdpa"
    variant = flash_config.pop("variant", "S")

    print("Constructing both models on the meta device; no checkpoint tensors are loaded.")
    with init_empty_weights():
        wan = WanTransformer3DModel.from_config(wan_config)
        wan.lq_proj = wan.build_lq_proj()
        wan.register_buffer("prompt_embeds", torch.empty(prompt_shape))
        flash = FlashVSRConditionNet.from_variant(variant, **flash_config)

    compare_shapes("Wan", wan, wan_expected)
    compare_shapes("Flash", flash, flash_expected)

    print("PASS: both checkpoint files exactly match their model definitions.")
    print("No model weights were loaded; host RAM and VRAM usage stayed minimal.")
    print("Next: implement and validate block-wise CPU/GPU weight streaming.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nFAIL: {type(exc).__name__}: {exc}")
        sys.exit(1)
