from __future__ import annotations

import sys
from pathlib import Path

import torch

RELAYVSR_ROOT = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
WAN_PATH = RELAYVSR_ROOT / "weights" / "wan.safetensors"
FLASH_PATH = RELAYVSR_ROOT / "weights" / "flash.safetensors"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(RELAYVSR_ROOT) not in sys.path:
    sys.path.insert(0, str(RELAYVSR_ROOT))


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    for path in (WAN_PATH, FLASH_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    from streaming_checkpoints import load_streaming_checkpoints

    print("Constructing RelayVSR models and loading non-block weights...")
    wan, flash, wan_streamer, flash_streamer, stats = load_streaming_checkpoints(
        WAN_PATH, FLASH_PATH, device="cuda", dtype=torch.float16,
    )
    try:
        wan_block_devices = {parameter.device.type for block in wan.blocks for parameter in block.parameters()}
        flash_block_devices = {
            parameter.device.type
            for block in flash.backbone.blocks
            for parameter in block.parameters()
        }
        if wan_block_devices != {"meta"}:
            raise RuntimeError(f"Wan blocks should remain on meta, got {wan_block_devices}.")
        if flash_block_devices != {"meta"}:
            raise RuntimeError(f"Flash blocks should remain on meta, got {flash_block_devices}.")

        wan_non_block_devices = {
            parameter.device.type
            for name, parameter in wan.named_parameters()
            if not name.startswith("blocks.")
        }
        flash_non_block_devices = {
            parameter.device.type
            for name, parameter in flash.named_parameters()
            if not name.startswith("backbone.blocks.")
        }
        if wan_non_block_devices != {"cuda"}:
            raise RuntimeError(f"Wan non-block weights are not all on CUDA: {wan_non_block_devices}.")
        if flash_non_block_devices != {"cuda"}:
            raise RuntimeError(f"Flash non-block weights are not all on CUDA: {flash_non_block_devices}.")

        print(f"PASS: Wan non-block weights loaded ({stats['wan_non_block_bytes'] / 2**20:.1f} MiB).")
        print(f"PASS: Flash non-block weights loaded ({stats['flash_non_block_bytes'] / 2**20:.1f} MiB).")
        print("PASS: all Wan transformer blocks remain on meta.")
        print("PASS: all Flash transformer blocks remain on meta.")
        print("PASS: both checkpoint streamers are attached and ready.")
        print(f"CUDA allocated: {torch.cuda.memory_allocated() / 2**20:.1f} MiB.")
    finally:
        wan_streamer.close()
        flash_streamer.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nFAIL: {type(exc).__name__}: {exc}")
        sys.exit(1)
