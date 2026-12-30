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
        print("Edit RELAYVSR_REPO at the top of this file if your checkout is elsewhere.")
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
        torch.cuda.reset_peak_memory_stats()

        video = torch.randn(1, 4, 2, 4, 4, device="cuda", dtype=torch.float16)
        # Wan 2.2 expects one timestep per video token: [batch, frames * height * width].
        timestep = torch.full((1, 2 * 4 * 4), 500, device="cuda", dtype=torch.long)
        text = torch.randn(1, 6, 32, device="cuda", dtype=torch.float16)

        with torch.inference_mode():
            output = model(
                lq_videos=None,
                hidden_states=video,
                timestep=timestep,
                encoder_hidden_states=text,
                use_lq_condition=False,
            )

        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Expected Tensor output, got {type(output).__name__}")
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Model output contains NaN or Inf")
        if output.ndim != 5 or output.shape[0] != 1 or output.shape[1] != 4:
            raise RuntimeError(f"Unexpected output shape: {tuple(output.shape)}")

        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"PASS: tiny Wan transformer forward; output={tuple(output.shape)}")
        print(f"Peak allocated VRAM: {peak:.1f} MiB")
        print("PASS: transformer block, cross-attention, FFN and SDPA spatial attention")
        return 0
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        lines = traceback.format_exc().strip().splitlines()
        print("\n".join(lines[-10:]))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
