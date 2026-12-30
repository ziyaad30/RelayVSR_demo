from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

RELAYVSR_REPO = Path(r"C:\Users\User\Desktop\tests\RelayVSR")


def main() -> None:
    if str(RELAYVSR_REPO) not in sys.path:
        sys.path.insert(0, str(RELAYVSR_REPO))

    from refvsr_inference.models.flash.model import FlashVSRConditionNet

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this test.")

    torch.manual_seed(2026)
    device = torch.device("cuda")
    dtype = torch.float16

    model = FlashVSRConditionNet(
        condition_channels=48,
        condition_mode="endpoints",
        dim=64,
        depth=2,
        num_heads=1,
        num_kv_groups=1,
        encoder_channels=(8, 16, 16),
        mlp_ratio=2.0,
        spatial_head_dim=64,
        window_size=2,
        spatial_attention={
            "backend": "sdpa",
            "video_window_size": (2, 2),
            "start_condition_window_size": (2, 2),
            "end_condition_window_size": (2, 2),
            "condition_self_window_size": (2, 2),
        },
    ).to(device=device, dtype=dtype).eval().requires_grad_(False)

    height = width = 16
    total_frames = 6
    latent_h = math.ceil(height / 4)
    latent_w = math.ceil(width / 4)

    start_latent = torch.randn(1, 48, latent_h, latent_w, device=device, dtype=dtype)
    end_latent = torch.randn_like(start_latent)
    model.prepare_streaming(height, width, total_frames)

    outputs = []
    state = None
    for index in range(total_frames):
        frame = torch.rand(1, 3, height, width, device=device, dtype=dtype) * 2 - 1
        output, state = model.decode_step(
            frame,
            state,
            condition_latent=start_latent if index == 0 else None,
            end_condition_latent=end_latent if index == 0 else None,
            total_frames=total_frames if index == 0 else None,
        )
        expected = (1, 3, height * 4, width * 4)
        if tuple(output.shape) != expected:
            raise AssertionError(f"Frame {index}: expected {expected}, got {tuple(output.shape)}")
        if not torch.isfinite(output).all():
            raise AssertionError(f"Frame {index}: output contains NaN or Inf.")
        outputs.append(output)

    if state.frame_index != total_frames:
        raise AssertionError(f"Expected frame_index={total_frames}, got {state.frame_index}")
    for layer_index, cache in enumerate(state.video):
        if cache is None:
            raise AssertionError(f"Video KV cache missing at layer {layer_index}.")
        if cache.key.shape[2] > 2 or cache.value.shape[2] > 2:
            raise AssertionError(f"Video KV cache exceeded 2-frame window at layer {layer_index}.")
        if not torch.isfinite(cache.key).all() or not torch.isfinite(cache.value).all():
            raise AssertionError(f"Non-finite video KV cache at layer {layer_index}.")

    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"PASS: {total_frames} Flash frames; output={tuple(outputs[-1].shape)}")
    print(f"PASS: endpoint conditioning and SDPA local attention across {len(state.video)} layers")
    print("PASS: rolling video KV cache stayed within the 2-frame window")
    print(f"Peak allocated VRAM: {peak:.1f} MiB")
    print("PASS: Flash streaming forward")


if __name__ == "__main__":
    main()
