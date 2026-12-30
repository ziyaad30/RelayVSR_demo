from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import psutil
except ImportError:
    psutil = None

RELAYVSR_ROOT = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
WAN_PATH = RELAYVSR_ROOT / "weights" / "wan.safetensors"
FLASH_PATH = RELAYVSR_ROOT / "weights" / "flash.safetensors"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda")
DTYPE = torch.float16
FRAME_HEIGHT = 16
FRAME_WIDTH = 16

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(RELAYVSR_ROOT) not in sys.path:
    sys.path.insert(0, str(RELAYVSR_ROOT))


def report_memory(stage: str) -> None:
    if psutil is None:
        return
    memory = psutil.virtual_memory()
    process = psutil.Process()
    rss = process.memory_info().rss / 2**30
    available = memory.available / 2**30
    print(
        f"RAM [{stage}]: process {rss:.2f} GiB; "
        f"system available {available:.2f} GiB; "
        f"system used {memory.percent}%"
    )


def assert_blocks_released(model: torch.nn.Module, prefix: str) -> None:
    blocks = model.get_submodule(prefix)
    resident = [
        f"{prefix}.{index}"
        for index, block in enumerate(blocks)
        if any(parameter.device.type != "meta" for parameter in block.parameters())
    ]
    if resident:
        raise RuntimeError(f"Transformer blocks were not released: {resident[:4]}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    for path in (WAN_PATH, FLASH_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    from diffusers import __version__ as diffusers_version
    from refvsr_inference.models.wan.sampling import WanVSRPipeline
    from streaming_checkpoints import load_streaming_checkpoints

    print(f"PyTorch {torch.__version__}; Diffusers {diffusers_version}")
    report_memory("before loading")
    print("Loading real RelayVSR checkpoint weights with block streaming...")
    wan, flash, wan_streamer, flash_streamer, stats = load_streaming_checkpoints(
        WAN_PATH, FLASH_PATH, device=DEVICE, dtype=DTYPE,
    )
    report_memory("after checkpoint loading")
    print(
        "Non-block weights: "
        f"Wan {stats['wan_non_block_bytes'] / 2**20:.1f} MiB; "
        f"Flash {stats['flash_non_block_bytes'] / 2**20:.1f} MiB."
    )
    rope_buffers = (
        flash.backbone.rope.temporal_inv_freq,
        flash.backbone.rope.height_inv_freq,
        flash.backbone.rope.width_inv_freq,
    )
    if any(
        buffer.device.type != DEVICE.type
        or (DEVICE.index is not None and buffer.device.index != DEVICE.index)
        for buffer in rope_buffers
    ):
        devices = [str(buffer.device) for buffer in rope_buffers]
        raise RuntimeError(
            f"Flash RoPE frequency buffers are on unexpected devices: {devices}"
        )
    print("PASS: Flash RoPE frequency buffers are materialized on CUDA.")

    torch.cuda.reset_peak_memory_stats(DEVICE)
    pipeline = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": 42,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )

    try:
        print("1/4 Preparing Wan streaming conditioning (all 30 real blocks)...")
        pipeline.prepare_streaming(
            model=wan,
            prompt_embeds=wan.prompt_embeds,
            device=DEVICE,
            compute_dtype=DTYPE,
        )
        assert_blocks_released(wan, "blocks")
        print("PASS: Wan conditioning precompute completed; all Wan blocks released.")
        report_memory("after Wan conditioning")

        print("2/4 Running one real-checkpoint Wan streaming frame...")
        native = torch.rand(
            (1, 3, FRAME_HEIGHT, FRAME_WIDTH), device=DEVICE, dtype=DTYPE
        ).mul_(2).sub_(1)
        upsampled = F.interpolate(
            native, scale_factor=4, mode="bilinear", align_corners=False
        ).unsqueeze(2)
        wan_state = pipeline.create_streaming_state(wan)
        generator = [torch.Generator(device=DEVICE).manual_seed(42)]
        latent = pipeline.sample_streaming_latent_step(
            model=wan,
            lq_frame=upsampled,
            spatial_scale_factor=16,
            prompt_embeds=wan.prompt_embeds,
            streaming_state=wan_state,
            generator=generator,
            device=DEVICE,
            compute_dtype=DTYPE,
        )
        if latent.shape != (1, 48, 1, FRAME_HEIGHT // 4, FRAME_WIDTH // 4):
            raise RuntimeError(f"Unexpected Wan latent shape: {tuple(latent.shape)}")
        if not torch.isfinite(latent).all():
            raise RuntimeError("Wan produced non-finite latent values.")
        assert_blocks_released(wan, "blocks")
        print(f"PASS: Wan output {tuple(latent.shape)}; all 30 blocks released.")
        report_memory("after Wan frame")

        print("3/4 Preparing real Flash endpoint conditioning...")
        condition = flash.prepare_condition(latent[:, :, 0].to(dtype=DTYPE))
        assert_blocks_released(flash, "backbone.blocks")
        print("PASS: Flash endpoint condition prepared; all 10 Flash blocks released.")
        report_memory("after Flash conditioning")

        print("4/4 Running one real-checkpoint Flash restoration frame...")
        state = flash.begin_stream(
            condition,
            condition,
            total_frames=2,
            input_height=FRAME_HEIGHT,
            input_width=FRAME_WIDTH,
        )
        restored, state = flash.decode_step(native, state)
        expected_shape = (1, 3, FRAME_HEIGHT * 4, FRAME_WIDTH * 4)
        if tuple(restored.shape) != expected_shape:
            raise RuntimeError(
                f"Unexpected Flash output shape: {tuple(restored.shape)} != {expected_shape}"
            )
        if not torch.isfinite(restored).all():
            raise RuntimeError("Flash produced non-finite output values.")
        assert_blocks_released(flash, "backbone.blocks")
        print(f"PASS: Flash output {tuple(restored.shape)}; all 10 blocks released.")

        torch.cuda.synchronize(DEVICE)
        peak = torch.cuda.max_memory_allocated(DEVICE) / 2**20
        print(f"Peak allocated CUDA memory: {peak:.1f} MiB.")
        print("PASS: real Wan + Flash checkpoint-backed streaming forward.")
    finally:
        wan_streamer.close()
        flash_streamer.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nFAIL: {type(exc).__name__}: {exc}")
        raise
