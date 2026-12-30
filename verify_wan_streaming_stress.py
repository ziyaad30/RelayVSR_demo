from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

import torch

# PyCharm: open this file and press Run.
RELAYVSR_REPO = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
FRAME_COUNT = 32
CACHE_WINDOW = 4
HEIGHT = 4
WIDTH = 4


def main() -> int:
    repo = RELAYVSR_REPO
    transformer_path = repo / "refvsr_inference" / "models" / "wan" / "transformer.py"
    if not transformer_path.is_file():
        print(f"FAIL: patched transformer.py not found: {transformer_path}")
        print("Edit RELAYVSR_REPO at the top if your checkout is elsewhere.")
        return 2

    sys.path.insert(0, str(repo))
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("FAIL: this test requires CUDA.")
        return 2

    try:
        torch.cuda.reset_peak_memory_stats()
        module = importlib.import_module("refvsr_inference.models.wan.transformer")
        model = module.WanTransformer3DModel(
            patch_size=(1, 1, 1),
            num_attention_heads=2,
            attention_head_dim=32,
            in_channels=4,
            out_channels=4,
            text_dim=32,
            freq_dim=32,
            ffn_dim=128,
            num_layers=1,
            rope_max_seq_len=64,
            use_block_causal_attention=True,
            num_frames_per_block=1,
            local_attn_size=CACHE_WINDOW,
            sink_size=0,
            spatial_window_size=(2, 2),
            spatial_attention_backend="sdpa",
            spatial_attention_mode="local",
            temporal_context_frames=CACHE_WINDOW,
        )
        model.eval().to(device="cuda", dtype=torch.float16)
        state = model.create_streaming_state(kv_cache_window_size=CACHE_WINDOW)

        text = torch.randn(1, 6, 32, device="cuda", dtype=torch.float16)
        conditioning_timestep = torch.tensor([500], device="cuda", dtype=torch.long)
        dummy_frame = torch.empty(
            1, 4, 1, HEIGHT, WIDTH, device="cuda", dtype=torch.float16
        )

        with torch.inference_mode():
            model(
                lq_videos=None,
                hidden_states=dummy_frame,
                timestep=conditioning_timestep,
                encoder_hidden_states=text,
                use_lq_condition=False,
                streaming_state=state,
                precompute_streaming=True,
            )

            for frame_index in range(FRAME_COUNT):
                frame = torch.randn(
                    1, 4, 1, HEIGHT, WIDTH, device="cuda", dtype=torch.float16
                )
                timestep = torch.full((1, HEIGHT * WIDTH), 500, device="cuda", dtype=torch.long)
                output = model(
                    lq_videos=None,
                    hidden_states=frame,
                    timestep=timestep,
                    encoder_hidden_states=text,
                    use_lq_condition=False,
                    streaming_state=state,
                )
                if not isinstance(output, torch.Tensor):
                    raise TypeError(
                        f"Frame {frame_index}: expected tensor, got {type(output).__name__}."
                    )
                if tuple(output.shape) != (1, 4, 1, HEIGHT, WIDTH):
                    raise RuntimeError(
                        f"Frame {frame_index}: unexpected output shape {tuple(output.shape)}."
                    )
                if not torch.isfinite(output).all().item():
                    raise RuntimeError(f"Frame {frame_index}: output contains NaN or infinity.")

                cache = state.block_caches[0]
                if cache.key_value is None:
                    raise RuntimeError(f"Frame {frame_index}: KV cache became empty.")
                cached_tokens = cache.key_value[0].shape[1]
                maximum_tokens = CACHE_WINDOW * HEIGHT * WIDTH
                if cached_tokens > maximum_tokens:
                    raise RuntimeError(
                        f"Frame {frame_index}: cache grew to {cached_tokens} tokens "
                        f"(limit {maximum_tokens})."
                    )

        cache = state.block_caches[0]
        expected_tokens = CACHE_WINDOW * HEIGHT * WIDTH
        actual_tokens = cache.key_value[0].shape[1]
        if state.frame_index != FRAME_COUNT:
            raise RuntimeError(
                f"Expected frame_index={FRAME_COUNT}, got {state.frame_index}."
            )
        if cache.next_frame != FRAME_COUNT:
            raise RuntimeError(
                f"Expected KV next_frame={FRAME_COUNT}, got {cache.next_frame}."
            )
        if actual_tokens != expected_tokens:
            raise RuntimeError(
                f"Expected {expected_tokens} cached tokens after repeated rollover, "
                f"got {actual_tokens}."
            )
        if not torch.isfinite(cache.key_value[0]).all().item():
            raise RuntimeError("Cached keys contain NaN or infinity.")
        if not torch.isfinite(cache.key_value[1]).all().item():
            raise RuntimeError("Cached values contain NaN or infinity.")

        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"PASS: {FRAME_COUNT} consecutive streaming frames; final output={tuple(output.shape)}")
        print(
            f"PASS: {FRAME_COUNT - CACHE_WINDOW} cache rollovers; "
            f"{actual_tokens}/{expected_tokens} tokens retained"
        )
        print("PASS: outputs and cached K/V remained finite; cache stayed bounded")
        print(f"Peak allocated VRAM: {peak:.1f} MiB")
        print("PASS: extended streaming stability with SDPA")
        return 0

    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        lines = traceback.format_exc().strip().splitlines()
        print("\n".join(lines[-12:]))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
