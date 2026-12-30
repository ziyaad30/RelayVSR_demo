from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

RELAYVSR_REPO = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
TOTAL_FRAMES = 32
WINDOW_FRAMES = 2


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
        window_size=WINDOW_FRAMES,
        spatial_attention={
            "backend": "sdpa",
            "video_window_size": (2, 2),
            "start_condition_window_size": (2, 2),
            "end_condition_window_size": (2, 2),
            "condition_self_window_size": (2, 2),
        },
    ).to(device=device, dtype=dtype).eval().requires_grad_(False)

    height = width = 16
    latent_h = math.ceil(height / 4)
    latent_w = math.ceil(width / 4)
    tokens_per_frame = latent_h * latent_w
    expected_cache_tokens = WINDOW_FRAMES * tokens_per_frame

    start_latent = torch.randn(1, 48, latent_h, latent_w, device=device, dtype=dtype)
    end_latent = torch.randn_like(start_latent)
    model.prepare_streaming(height, width, TOTAL_FRAMES)

    state = None
    rollover_count = 0
    previous_tokens = 0
    last_output = None

    with torch.inference_mode():
        for index in range(TOTAL_FRAMES):
            frame = torch.rand(1, 3, height, width, device=device, dtype=dtype) * 2 - 1
            last_output, state = model.decode_step(
                frame,
                state,
                condition_latent=start_latent if index == 0 else None,
                end_condition_latent=end_latent if index == 0 else None,
                total_frames=TOTAL_FRAMES if index == 0 else None,
            )

            expected_output = (1, 3, height * 4, width * 4)
            if tuple(last_output.shape) != expected_output:
                raise AssertionError(
                    f"Frame {index}: expected {expected_output}, got {tuple(last_output.shape)}"
                )
            if not torch.isfinite(last_output).all():
                raise AssertionError(f"Frame {index}: output contains NaN or Inf.")

            expected_this_frame = min(index + 1, WINDOW_FRAMES) * tokens_per_frame
            current_tokens = []
            for layer_index, cache in enumerate(state.video):
                if cache is None:
                    raise AssertionError(f"Video cache missing at layer {layer_index}.")
                key_tokens = cache.key.shape[2]
                value_tokens = cache.value.shape[2]
                if key_tokens != value_tokens or key_tokens != expected_this_frame:
                    raise AssertionError(
                        f"Frame {index}, layer {layer_index}: expected "
                        f"{expected_this_frame} K/V tokens, got K={key_tokens}, V={value_tokens}."
                    )
                if not torch.isfinite(cache.key).all() or not torch.isfinite(cache.value).all():
                    raise AssertionError(
                        f"Frame {index}, layer {layer_index}: non-finite cached K/V."
                    )
                current_tokens.append(key_tokens)

            if index >= WINDOW_FRAMES:
                rollover_count += 1
            previous_tokens = current_tokens[0] if current_tokens else 0

    if state.frame_index != TOTAL_FRAMES:
        raise AssertionError(f"Expected frame_index={TOTAL_FRAMES}, got {state.frame_index}")
    for layer_index, cache in enumerate(state.video):
        if cache.key.shape[2] != expected_cache_tokens:
            raise AssertionError(
                f"Layer {layer_index}: expected {expected_cache_tokens} cached tokens, "
                f"got {cache.key.shape[2]}."
            )

    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(
        f"PASS: {TOTAL_FRAMES} consecutive Flash frames; "
        f"final output={tuple(last_output.shape)}"
    )
    print(
        f"PASS: {rollover_count} cache rollovers after the window filled; "
        f"{expected_cache_tokens}/{expected_cache_tokens} tokens retained per layer"
    )
    print("PASS: outputs and cached K/V remained finite; cache stayed bounded")
    print(f"Peak allocated VRAM: {peak:.1f} MiB")
    print("PASS: extended Flash streaming stability with SDPA")


if __name__ == "__main__":
    main()
