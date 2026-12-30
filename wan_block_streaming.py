from __future__ import annotations

from pathlib import Path
from threading import RLock
from typing import Any

import torch
from safetensors import safe_open

from checkpoint_streaming import (
    load_safetensors_module,
    release_block_memory,
    unload_module_to_meta,
)


class WanBlockStreamer:
    """Stage one Wan transformer block onto the execution device for each call.

    Keep this object alive for the entire inference session. Its safetensors
    handle remains open while hooks are installed. Only one block is resident
    on the execution device at a time.
    """

    def __init__(
        self,
        wan_model: torch.nn.Module,
        checkpoint_path: str | Path,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float16,
        progress_callback=None,
    ) -> None:
        self.model = wan_model
        self.path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.dtype = dtype
        self.progress_callback = progress_callback
        self._handle: Any = None
        self._hooks: list[Any] = []
        self._lock = RLock()
        self._active: set[int] = set()
        self._completed_blocks = 0

        if not hasattr(wan_model, "blocks"):
            raise TypeError("Expected a Wan transformer with a .blocks ModuleList.")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        self._handle = safe_open(str(self.path), framework="pt", device=str(self.device))
        self._handle.__enter__()
        metadata = self._handle.metadata() or {}
        if metadata.get("format") != "refvsr-wan-v1":
            self._handle.__exit__(None, None, None)
            self._handle = None
            raise ValueError("Not a RelayVSR Wan checkpoint.")

        try:
            for index, block in enumerate(wan_model.blocks):
                self._attach(index, block)
        except Exception:
            self.close()
            raise

    def _attach(self, index: int, block: torch.nn.Module) -> None:
        prefix = f"blocks.{index}"

        def before(module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            with self._lock:
                if index in self._active:
                    raise RuntimeError(f"Wan block {index} was entered recursively.")
                load_safetensors_module(
                    self._handle,
                    module,
                    checkpoint_prefix=prefix,
                    device=self.device,
                    dtype=self.dtype,
                )
                self._active.add(index)

        def after(
            module: torch.nn.Module,
            inputs: tuple[Any, ...],
            output: Any,
        ) -> Any:
            with self._lock:
                if index in self._active:
                    unload_module_to_meta(module)
                    self._active.remove(index)
                    self._completed_blocks += 1
                    # Match lite_video: trim after every completed block.
                    release_block_memory()
                    if self.progress_callback is not None:
                        self.progress_callback("Wan", index, len(self.model.blocks))
            return output

        self._hooks.append(block.register_forward_pre_hook(before))
        self._hooks.append(block.register_forward_hook(after, always_call=True))

    def close(self) -> None:
        """Remove hooks and release any currently staged blocks."""
        with self._lock:
            for index, block in enumerate(getattr(self.model, "blocks", ())):
                if index in self._active:
                    unload_module_to_meta(block)
                    self._active.remove(index)
            for hook in self._hooks:
                hook.remove()
            self._hooks.clear()
            if self._handle is not None:
                self._handle.__exit__(None, None, None)
                self._handle = None

    def __enter__(self) -> "WanBlockStreamer":
        if self._handle is None:
            raise RuntimeError("WanBlockStreamer is closed.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
