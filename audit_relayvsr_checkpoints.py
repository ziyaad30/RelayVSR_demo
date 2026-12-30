from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open

RELAYVSR_REPO = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
WAN_CHECKPOINT = RELAYVSR_REPO / "weights" / "wan.safetensors"
FLASH_CHECKPOINT = RELAYVSR_REPO / "weights" / "flash.safetensors"


def inspect_checkpoint(path: Path, expected_format: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    size_gib = path.stat().st_size / (1024 ** 3)
    print(f"\nFile: {path.name}")
    print(f"Size: {size_gib:.3f} GiB")

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        actual_format = metadata.get("format")
        if actual_format != expected_format:
            raise RuntimeError(
                f"{path.name}: expected metadata format {expected_format!r}, "
                f"got {actual_format!r}."
            )
        if "config" not in metadata:
            raise RuntimeError(f"{path.name}: missing architecture config metadata.")

        try:
            config = json.loads(metadata["config"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"{path.name}: invalid JSON config metadata.") from exc

        keys = list(handle.keys())
        if not keys:
            raise RuntimeError(f"{path.name}: checkpoint contains no tensors.")

        print(f"Format: {actual_format}")
        print(f"Tensor entries: {len(keys):,}")
        print(f"Config: {json.dumps(config, sort_keys=True)}")
        print("PASS: safetensors header and metadata read without loading tensor data.")
        return {"config": config, "keys": keys, "metadata": metadata}


def main() -> None:
    print("RelayVSR checkpoint compatibility audit")
    print("Header-only inspection: tensor payloads are NOT loaded into RAM or VRAM.")

    wan = inspect_checkpoint(WAN_CHECKPOINT, "refvsr-wan-v1")
    flash = inspect_checkpoint(FLASH_CHECKPOINT, "refvsr-flash-v1")

    wan_config = wan["config"]
    prompt_key = "prompt_embeds"
    if prompt_key not in wan["keys"]:
        raise RuntimeError("Wan checkpoint is missing prompt_embeds.")
    if "text_dim" not in wan_config:
        raise RuntimeError("Wan config is missing text_dim.")

    flash_config = flash["config"]
    if flash_config.get("condition_mode") != "endpoints":
        raise RuntimeError("Flash checkpoint must use condition_mode='endpoints'.")
    if flash_config.get("temporal_rope_policy") != "current_relative":
        raise RuntimeError("Flash checkpoint must use temporal_rope_policy='current_relative'.")
    if flash_config.get("upscale_factor", 4) != 4:
        raise RuntimeError("Flash checkpoint must use 4x upscaling.")

    print("\nPASS: Wan and Flash checkpoint metadata match the RelayVSR loader contract.")
    print("PASS: no checkpoint tensors were materialized; no model weights were loaded.")
    print("Next: architecture/state-dict compatibility and low-memory loading validation.")


if __name__ == "__main__":
    main()
