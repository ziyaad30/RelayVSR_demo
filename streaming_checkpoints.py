from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from checkpoint_streaming import (
    load_safetensors_module,
    release_block_memory,
    unload_module_to_meta,
)


def load_safetensors_non_block_state(
    handle: Any,
    model: torch.nn.Module,
    *,
    block_prefix: str,
    device: torch.device | str,
    dtype: torch.dtype,
) -> int:
    """Load every model tensor except streamed transformer blocks."""
    prefix = block_prefix.rstrip(".") + "."
    expected = model.state_dict()
    selected_keys = [key for key in handle.keys() if not key.startswith(prefix)]
    expected_keys = {key for key in expected if not key.startswith(prefix)}
    selected_set = set(selected_keys)
    missing = sorted(expected_keys - selected_set)
    unexpected = sorted(selected_set - expected_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"Non-block checkpoint mismatch: {len(missing)} missing, "
            f"{len(unexpected)} unexpected."
        )

    state: dict[str, torch.Tensor] = {}
    total_bytes = 0
    target = torch.device(device)
    for key in selected_keys:
        tensor = handle.get_tensor(key)
        if tuple(tensor.shape) != tuple(expected[key].shape):
            raise RuntimeError(
                f"Shape mismatch for {key}: checkpoint={tuple(tensor.shape)}, "
                f"model={tuple(expected[key].shape)}"
            )
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        tensor = tensor.to(device=target)
        total_bytes += tensor.numel() * tensor.element_size()
        state[key] = tensor

    result = model.load_state_dict(state, strict=False, assign=True)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected non-block keys: {result.unexpected_keys[:8]}")
    missing_after = set(result.missing_keys)
    expected_block_keys = {key for key in expected if key.startswith(prefix)}
    if missing_after != expected_block_keys:
        raise RuntimeError("Only transformer block tensors may remain uninitialized.")
    return total_bytes


class _BlockStreamer:
    def __init__(
        self,
        model: torch.nn.Module,
        blocks: torch.nn.ModuleList,
        checkpoint_path: str | Path,
        *,
        block_prefix: str,
        format_name: str,
        device: torch.device | str,
        dtype: torch.dtype,
        progress_callback=None,
        progress_name: str = "Flash",
    ) -> None:
        self.model = model
        self.blocks = blocks
        self.path = Path(checkpoint_path)
        self.block_prefix = block_prefix.rstrip(".")
        self.device = torch.device(device)
        self.dtype = dtype
        self.progress_callback = progress_callback
        self.progress_name = progress_name
        self._handle: Any = safe_open(str(self.path), framework="pt", device=str(self.device))
        self._handle.__enter__()
        self._hooks: list[Any] = []
        self._active: set[int] = set()
        self._completed_blocks = 0
        metadata = self._handle.metadata() or {}
        if metadata.get("format") != format_name:
            self.close()
            raise ValueError(f"Expected checkpoint format {format_name!r}.")
        try:
            for index, block in enumerate(blocks):
                self._attach(index, block)
        except Exception:
            self.close()
            raise

    def _attach(self, index: int, block: torch.nn.Module) -> None:
        prefix = f"{self.block_prefix}.{index}"

        def before(module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if index in self._active:
                raise RuntimeError(f"Block {index} was entered recursively.")
            load_safetensors_module(
                self._handle, module, checkpoint_prefix=prefix,
                device=self.device, dtype=self.dtype,
            )
            self._active.add(index)

        def after(module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
            if index in self._active:
                unload_module_to_meta(module)
                self._active.remove(index)
                self._completed_blocks += 1
                # Match lite_video: trim after every completed block.
                release_block_memory()
                if self.progress_callback is not None:
                    self.progress_callback(
                        self.progress_name, index, len(self.blocks)
                    )
            return output

        self._hooks.append(block.register_forward_pre_hook(before))
        self._hooks.append(block.register_forward_hook(after, always_call=True))

    def close(self) -> None:
        for index, block in enumerate(self.blocks):
            if index in self._active:
                unload_module_to_meta(block)
                self._active.remove(index)
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        if getattr(self, "_handle", None) is not None:
            self._handle.__exit__(None, None, None)
            self._handle = None

    def __enter__(self):
        if self._handle is None:
            raise RuntimeError("Block streamer is closed.")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


class FlashBlockStreamer(_BlockStreamer):
    """Stream Flash blocks around its direct method calls.

    The Flash backbone calls block.prime_condition() and block.forward_video()
    directly rather than invoking block(...). PyTorch module forward hooks
    therefore do not run for these operations.
    """

    def _attach(self, index: int, block: torch.nn.Module) -> None:
        prefix = f"{self.block_prefix}.{index}"
        restorers = getattr(self, "_method_restorers", None)
        if restorers is None:
            self._method_restorers = []
            restorers = self._method_restorers

        for method_name in ("prime_condition", "forward_video"):
            original = getattr(block, method_name)

            def staged_call(
                *args: Any,
                _index: int = index,
                _block: torch.nn.Module = block,
                _prefix: str = prefix,
                _original: Any = original,
                **kwargs: Any,
            ) -> Any:
                if _index in self._active:
                    raise RuntimeError(f"Flash block {_index} was entered recursively.")
                load_safetensors_module(
                    self._handle,
                    _block,
                    checkpoint_prefix=_prefix,
                    device=self.device,
                    dtype=self.dtype,
                )
                self._active.add(_index)
                try:
                    return _original(*args, **kwargs)
                finally:
                    if _index in self._active:
                        unload_module_to_meta(_block)
                        self._active.remove(_index)
                        self._completed_blocks += 1
                        release_block_memory()
                        if self.progress_callback is not None:
                            self.progress_callback(
                                "Flash", _index, len(self.blocks)
                            )

            setattr(block, method_name, staged_call)

            def restore(
                _block: torch.nn.Module = block,
                _name: str = method_name,
                _original: Any = original,
            ) -> None:
                setattr(_block, _name, _original)

            restorers.append(restore)

    def close(self) -> None:
        super().close()
        for restore in getattr(self, "_method_restorers", []):
            restore()
        if hasattr(self, "_method_restorers"):
            self._method_restorers.clear()

    def __init__(
        self, flash_model, checkpoint_path, *, device="cuda",
        dtype=torch.float16, progress_callback=None,
    ):
        self._method_restorers = []
        super().__init__(
            flash_model, flash_model.backbone.blocks, checkpoint_path,
            block_prefix="backbone.blocks", format_name="refvsr-flash-v1",
            device=device, dtype=dtype, progress_callback=progress_callback,
            progress_name="Flash",
        )


@torch.no_grad()
def load_streaming_checkpoints(
    wan_path: str | Path,
    flash_path: str | Path,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float16,
    progress_callback=None,
):
    """Create meta skeletons and load only non-block weights onto the target device.

    Transformer blocks remain meta-resident and are staged by the returned streamers.
    The caller must keep both streamers alive for the complete inference session.
    """
    wan_path, flash_path = Path(wan_path), Path(flash_path)
    for path in (wan_path, flash_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    with safe_open(str(wan_path), framework="pt", device=str(target)) as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != "refvsr-wan-v1":
            raise ValueError("Expected a RelayVSR Wan checkpoint.")
        wan_config = json.loads(metadata["config"])
        prompt_shape = handle.get_slice("prompt_embeds").get_shape()
    with safe_open(str(flash_path), framework="pt", device=str(target)) as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != "refvsr-flash-v1":
            raise ValueError("Expected a RelayVSR Flash checkpoint.")
        flash_config = json.loads(metadata["config"])

    if flash_config.get("condition_mode") != "endpoints":
        raise ValueError("Flash checkpoint must use endpoint conditioning.")
    if flash_config.get("temporal_rope_policy") != "current_relative":
        raise ValueError("Flash checkpoint must use current_relative temporal RoPE.")
    if flash_config.get("upscale_factor", 4) != 4:
        raise ValueError("The RelayVSR pipeline requires 4x Flash upscaling.")

    wan_config["spatial_attention_backend"] = "sdpa"
    flash_config.setdefault("spatial_attention", {})["backend"] = "sdpa"
    variant = flash_config.pop("variant", "S")

    from refvsr_inference.models.flash.model import FlashVSRConditionNet
    from refvsr_inference.models.flash._flashvsr_ops import _RotaryEmbedding3D
    from refvsr_inference.models.wan.transformer import (
        WanRotaryPosEmbed,
        WanTransformer3DModel,
    )

    with torch.device("meta"):
        wan = WanTransformer3DModel.from_config(wan_config)
        wan.lq_proj = wan.build_lq_proj()
        wan.register_buffer("prompt_embeds", torch.empty(prompt_shape))
        flash = FlashVSRConditionNet.from_variant(variant, **flash_config)

    # RoPE frequencies are non-persistent buffers, absent from the checkpoint.
    # Rebuild them after creating the model skeleton on meta.
    wan.rope = WanRotaryPosEmbed(
        int(wan.config.attention_head_dim),
        tuple(int(value) for value in wan.config.patch_size),
        int(wan.config.rope_max_seq_len),
    ).to(device=target)

    # Flash RoPE frequencies are non-persistent buffers too. The Flash model
    # was built on meta, so replace its RoPE module with a real device instance.
    flash.backbone.rope = _RotaryEmbedding3D(
        theta=float(flash_config.get("rope_theta", 10_000.0))
    ).to(device=target)

    wan.eval().requires_grad_(False)
    flash.eval().requires_grad_(False)

    with safe_open(str(wan_path), framework="pt", device=str(target)) as handle:
        wan_non_block_bytes = load_safetensors_non_block_state(
            handle, wan, block_prefix="blocks", device=target, dtype=dtype,
        )
    with safe_open(str(flash_path), framework="pt", device=str(target)) as handle:
        flash_non_block_bytes = load_safetensors_non_block_state(
            handle, flash, block_prefix="backbone.blocks", device=target, dtype=dtype,
        )

    wan_streamer = None
    flash_streamer = None
    try:
        from wan_block_streaming import WanBlockStreamer
        wan_streamer = WanBlockStreamer(
            wan, wan_path, device=target, dtype=dtype,
            progress_callback=progress_callback,
        )
        flash_streamer = FlashBlockStreamer(
            flash, flash_path, device=target, dtype=dtype,
            progress_callback=progress_callback,
        )
    except Exception:
        if wan_streamer is not None:
            wan_streamer.close()
        if flash_streamer is not None:
            flash_streamer.close()
        raise

    return wan, flash, wan_streamer, flash_streamer, {
        "wan_non_block_bytes": wan_non_block_bytes,
        "flash_non_block_bytes": flash_non_block_bytes,
    }
