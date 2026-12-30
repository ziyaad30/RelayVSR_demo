from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

RELAYVSR_ROOT = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
WAN_PATH = RELAYVSR_ROOT / "weights" / "wan.safetensors"
FLASH_PATH = RELAYVSR_ROOT / "weights" / "flash.safetensors"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEVICE = torch.device("cuda")
DTYPE = torch.float16


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this staging test.")
    for path in (WAN_PATH, FLASH_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    if str(RELAYVSR_ROOT) not in sys.path:
        sys.path.insert(0, str(RELAYVSR_ROOT))

    from refvsr_inference.models.flash.model import FlashVSRConditionNet
    from refvsr_inference.models.wan.transformer import WanTransformer3DModel
    from checkpoint_streaming import load_safetensors_module, unload_module_to_meta

    with safe_open(str(WAN_PATH), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        wan_config = json.loads(meta["config"])
        wan_config["spatial_attention_backend"] = "sdpa"
        prompt_shape = f.get_slice("prompt_embeds").get_shape()
    with safe_open(str(FLASH_PATH), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        flash_config = json.loads(meta["config"])
        flash_config.setdefault("spatial_attention", {})["backend"] = "sdpa"
    variant = flash_config.pop("variant", "S")

    print("Building model skeletons on meta device...")
    with torch.device("meta"):
        wan = WanTransformer3DModel.from_config(wan_config)
        wan.lq_proj = wan.build_lq_proj()
        wan.register_buffer("prompt_embeds", torch.empty(prompt_shape))
        flash = FlashVSRConditionNet.from_variant(variant, **flash_config)

    print("Staging Wan block 0 from safetensors...")
    torch.cuda.reset_peak_memory_stats()
    with safe_open(str(WAN_PATH), framework="pt", device="cpu") as f:
        wan_bytes = load_safetensors_module(
            f, wan.blocks[0], checkpoint_prefix="blocks.0",
            device=DEVICE, dtype=DTYPE,
        )
    wan_peak = torch.cuda.max_memory_allocated()
    if any(p.device.type != "cuda" for p in wan.blocks[0].parameters()):
        raise RuntimeError("Wan block parameters were not staged onto CUDA.")
    unload_module_to_meta(wan.blocks[0])
    if any(p.device.type != "meta" for p in wan.blocks[0].parameters()):
        raise RuntimeError("Wan block did not release its CUDA storage.")
    del wan
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print("Staging Flash block 0 from safetensors...")
    with safe_open(str(FLASH_PATH), framework="pt", device="cpu") as f:
        flash_bytes = load_safetensors_module(
            f, flash.backbone.blocks[0], checkpoint_prefix="backbone.blocks.0",
            device=DEVICE, dtype=DTYPE,
        )
    flash_peak = torch.cuda.max_memory_allocated()
    if any(p.device.type != "cuda" for p in flash.backbone.blocks[0].parameters()):
        raise RuntimeError("Flash block parameters were not staged onto CUDA.")
    unload_module_to_meta(flash.backbone.blocks[0])
    if any(p.device.type != "meta" for p in flash.backbone.blocks[0].parameters()):
        raise RuntimeError("Flash block did not release its CUDA storage.")
    torch.cuda.synchronize()

    print(f"PASS: Wan block 0 loaded and released ({wan_bytes / 2**20:.1f} MiB).")
    print(f"PASS: Flash block 0 loaded and released ({flash_bytes / 2**20:.1f} MiB).")
    print(f"Peak CUDA allocation: Wan {wan_peak / 2**20:.1f} MiB; Flash {flash_peak / 2**20:.1f} MiB.")
    print("Only one transformer block was materialized at a time; no full checkpoint was loaded.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        raise
