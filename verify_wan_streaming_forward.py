from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

import torch

# PyCharm: open this file and press Run.
RELAYVSR_REPO = Path(r"C:\Users\User\Desktop\tests\RelayVSR")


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
            rope_max_seq_len=16,
            use_block_causal_attention=True,
            num_frames_per_block=1,
            local_attn_size=2,
            sink_size=0,
            spatial_window_size=(2, 2),
            spatial_attention_backend="sdpa",
            spatial_attention_mode="local",
            temporal_context_frames=2,
        )
        model.eval().to(device="cuda", dtype=torch.float16)
        state = model.create_streaming_state(kv_cache_window_size=2)

        # Streaming caches text cross-attention K/V once before frame sampling.
        conditioning_timestep = torch.tensor([500], device="cuda", dtype=torch.long)
        text = torch.randn(1, 6, 32, device="cuda", dtype=torch.float16)
        dummy_frame = torch.empty(1, 4, 1, 4, 4, device="cuda", dtype=torch.float16)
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

            frame = torch.randn(1, 4, 1, 4, 4, device="cuda", dtype=torch.float16)
            frame_timestep = torch.full((1, 16), 500, device="cuda", dtype=torch.long)
            output = model(
                lq_videos=None,
                hidden_states=frame,
                timestep=frame_timestep,
                encoder_hidden_states=text,
                use_lq_condition=False,
                streaming_state=state,
            )

        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Expected tensor output, got {type(output).__name__}.")
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Streaming output contains NaN or infinity.")
        if tuple(output.shape) != (1, 4, 1, 4, 4):
            raise RuntimeError(f"Unexpected streaming output shape: {tuple(output.shape)}")
        if state.frame_index != 1:
            raise RuntimeError(f"Streaming frame index should be 1, got {state.frame_index}.")
        if state.block_caches[0].key_value is None:
            raise RuntimeError("Streaming self-attention KV cache was not populated.")

        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"PASS: one-frame streaming forward; output={tuple(output.shape)}")
        print(f"Peak allocated VRAM: {peak:.1f} MiB")
        print("PASS: streaming conditioning cache, self-attention KV cache and SDPA spatial attention")
        return 0

    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        lines = traceback.format_exc().strip().splitlines()
        print("\n".join(lines[-12:]))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
