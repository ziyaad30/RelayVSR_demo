from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open

RELAYVSR_REPO = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
WAN_CHECKPOINT = RELAYVSR_REPO / "weights" / "wan.safetensors"
FLASH_CHECKPOINT = RELAYVSR_REPO / "weights" / "flash.safetensors"


def inspect_checkpoint(path: Path, expected_format: str) -> bool:
    if not path.is_file():
        print(f"NOT DOWNLOADED: {path.name}")
        print(f"Expected location: {path}")
        return False

    print(f"\nInspecting: {path.name}")
    print(f"Size: {path.stat().st_size / (1024 ** 3):.3f} GiB")

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        actual_format = metadata.get("format")
        if actual_format != expected_format:
            raise RuntimeError(
                f"{path.name}: expected format {expected_format!r}, got {actual_format!r}."
            )
        if "config" not in metadata:
            raise RuntimeError(f"{path.name}: missing config metadata.")

        config = json.loads(metadata["config"])
        keys = list(handle.keys())
        if not keys:
            raise RuntimeError(f"{path.name}: checkpoint contains no tensors.")

        print(f"Format: {actual_format}")
        print(f"Tensor entries: {len(keys):,}")
        print(f"Config: {json.dumps(config, sort_keys=True)}")
        print("PASS: checkpoint header and metadata are valid.")
        return True


def main() -> None:
    print("RelayVSR checkpoint compatibility audit")
    print("Header-only: no tensor payloads are loaded into RAM or VRAM.\n")

    wan_exists = WAN_CHECKPOINT.is_file()
    flash_exists = FLASH_CHECKPOINT.is_file()

    if not wan_exists and not flash_exists:
        print("SKIP: neither checkpoint has been downloaded.")
        print("No error. Download the checkpoints before running this audit.")
        return

    if not wan_exists:
        print(f"NOT DOWNLOADED: {WAN_CHECKPOINT.name} — {WAN_CHECKPOINT}")
    else:
        inspect_checkpoint(WAN_CHECKPOINT, "refvsr-wan-v1")

    if not flash_exists:
        print(f"NOT DOWNLOADED: {FLASH_CHECKPOINT.name} — {FLASH_CHECKPOINT}")
    else:
        inspect_checkpoint(FLASH_CHECKPOINT, "refvsr-flash-v1")

    if wan_exists and flash_exists:
        print("\nPASS: both checkpoint headers were inspected.")
    else:
        print("\nPARTIAL: inspected only the checkpoint(s) that exist.")
        print("This is an availability report, not a complete compatibility result.")


if __name__ == "__main__":
    main()
