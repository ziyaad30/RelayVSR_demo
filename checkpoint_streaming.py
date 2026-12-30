from __future__ import annotations

import ctypes
import gc
from typing import Any

import torch
from safetensors import safe_open


def trim_host_working_set() -> None:
    """Return reclaimable Python/PyTorch pages to Windows between block groups."""
    gc.collect()
    if not hasattr(ctypes, "windll"):
        return
    try:
        process = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.EmptyWorkingSet(process)
    except (AttributeError, OSError):
        pass


def load_safetensors_module(
    handle: Any,
    module: torch.nn.Module,
    *,
    checkpoint_prefix: str,
    device: torch.device | str,
    dtype: torch.dtype = torch.float16,
) -> int:
    """Load one named module from a safetensors file without materializing other weights."""
    if not checkpoint_prefix.endswith("."):
        checkpoint_prefix += "."

    expected = module.state_dict()
    selected = {
        key[len(checkpoint_prefix):]: key
        for key in handle.keys()
        if key.startswith(checkpoint_prefix)
    }
    missing = sorted(set(expected) - set(selected))
    unexpected = sorted(set(selected) - set(expected))
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint prefix {checkpoint_prefix!r} does not match module: "
            f"{len(missing)} missing, {len(unexpected)} unexpected."
        )

    state: dict[str, torch.Tensor] = {}
    target = torch.device(device)
    total_bytes = 0
    for local_key, checkpoint_key in selected.items():
        tensor = handle.get_tensor(checkpoint_key)
        if tuple(tensor.shape) != tuple(expected[local_key].shape):
            raise RuntimeError(
                f"Shape mismatch for {checkpoint_key}: "
                f"checkpoint={tuple(tensor.shape)}, model={tuple(expected[local_key].shape)}"
            )
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        tensor = tensor.to(device=target, non_blocking=False)
        total_bytes += tensor.numel() * tensor.element_size()
        state[local_key] = tensor

    result = module.load_state_dict(state, strict=True, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Unexpected state_dict result: {result}")
    return total_bytes


def unload_module_to_meta(module: torch.nn.Module) -> None:
    """Release a staged module's parameter storage after its forward pass."""
    module.to(device="meta")
