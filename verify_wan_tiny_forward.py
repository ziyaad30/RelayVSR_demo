from __future__ import annotations

import argparse
import importlib
import sys
import traceback
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a tiny real WanTransformer3DModel forward using the patched SDPA backend."
    )
    parser.add_argument("--repo", required=True, help="Patched RelayVSR checkout")
    args = parser.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    if not (repo / "refvsr_inference" / "models" / "wan" / "transformer.py").is_file():
        print(f"FAIL: patched transformer.py not found under {repo}")
        return 2
    sys.path.insert(0, str(repo))

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("FAIL: this test specifically requires CUDA.")
        return 2

    try:
        module = importlib.import_module("refvsr_inference.models.wan.transformer")
        Model = module.WanTransformer3DModel
        model = Model(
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

        video = torch.randn(1, 4, 2, 4, 4, device="cuda", dtype=torch.float16)
        timestep = torch.tensor([500], device="cuda", dtype=torch.long)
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

        print(f"PASS: tiny Wan transformer forward on CUDA FP16; output={tuple(output.shape)}")
        print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
        print("PASS: full transformer block, cross-attention, FFN and SDPA spatial attention")
        return 0
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        lines = traceback.format_exc().strip().splitlines()
        print("\n".join(lines[-10:]))
        return 1
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()


if __name__ == "__main__":
    raise SystemExit(main())
