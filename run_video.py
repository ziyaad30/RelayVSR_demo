from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Configuration — edit these paths/settings in PyCharm.
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RELAYVSR_ROOT = Path(r"C:\Users\User\Desktop\tests\RelayVSR")

INPUT_VIDEO = Path(r"C:\Users\User\Desktop\tests\lite_video\outputs\video_1212532685.mp4")

# The trained RelayVSR checkpoints are natively 4×. The final video can be
# delivered at 1×, 2× or 4× by high-quality downsampling of the 4× restoration.
OUTPUT_SCALE = 2  # choose 1, 2 or 4
OUTPUT_VIDEO = PROJECT_ROOT / "outputs" / f"relayvsr_{OUTPUT_SCALE}x_smoke.mp4"

WAN_CHECKPOINT = RELAYVSR_ROOT / "weights" / "wan.safetensors"
FLASH_CHECKPOINT = RELAYVSR_ROOT / "weights" / "flash.safetensors"

# Start with two frames to validate the complete video I/O path.
# Set to None after the smoke run to process the entire video.
MAX_FRAMES: int | None = 2

# Number of frames per overlapping reference window (upstream default: 16).
WINDOW_SIZE = 16

SEED = 42
CPU_THREADS = 4
DEVICE = "cuda"
DTYPE = torch.float16
OVERWRITE_OUTPUT = True


def _report_memory(label: str) -> None:
    try:
        import psutil

        process_gib = psutil.Process().memory_info().rss / 2**30
        available_gib = psutil.virtual_memory().available / 2**30
        print(
            f"RAM [{label}]: process {process_gib:.2f} GiB; "
            f"system available {available_gib:.2f} GiB"
        )
    except ImportError:
        pass


def _input_packets(frames, fps) -> Iterator:
    from refvsr_inference.runtime.streaming import InputFrame

    try:
        for index, rgb in enumerate(frames):
            yield InputFrame(
                index=index,
                rgb=rgb,
                source_time=index / float(fps),
            )
    finally:
        close = getattr(frames, "close", None)
        if close is not None:
            close()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    if WINDOW_SIZE < 2:
        raise ValueError("WINDOW_SIZE must be at least 2.")
    if OUTPUT_SCALE not in (1, 2, 4):
        raise ValueError("OUTPUT_SCALE must be 1, 2 or 4.")
    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(f"Input video not found: {INPUT_VIDEO}")
    for checkpoint in (WAN_CHECKPOINT, FLASH_CHECKPOINT):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if OUTPUT_VIDEO.exists() and not OVERWRITE_OUTPUT:
        raise FileExistsError(f"Output already exists: {OUTPUT_VIDEO}")
    if INPUT_VIDEO.resolve() == OUTPUT_VIDEO.resolve():
        raise ValueError("Input and output paths must differ.")

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    if str(RELAYVSR_ROOT) not in sys.path:
        sys.path.insert(0, str(RELAYVSR_ROOT))

    from refvsr_inference.media import VideoWriter, input_fps, iter_frames
    from refvsr_inference.models.wan.sampling import WanVSRPipeline
    from refvsr_inference.runtime.streaming import CollaborativeFrameStream
    from streaming_checkpoints import load_streaming_checkpoints

    torch.set_num_threads(CPU_THREADS)
    device = torch.device(DEVICE)
    fps = input_fps(INPUT_VIDEO)

    print(f"PyTorch {torch.__version__}; CUDA device: {torch.cuda.get_device_name(device)}")
    print(f"Input:  {INPUT_VIDEO}")
    print(f"Output: {OUTPUT_VIDEO}")
    print(f"FPS: {fps}; frame limit: {MAX_FRAMES or 'all'}; output scale: {OUTPUT_SCALE}x")
    _report_memory("before loading")

    print("Loading real Wan + Flash checkpoints with per-block streaming...")
    block_progress = tqdm(
        total=None,
        desc="Checkpoint blocks",
        unit="block",
        dynamic_ncols=True,
        position=0,
    )

    def report_block(model_name: str, index: int, total: int) -> None:
        block_progress.update(1)
        block_progress.set_postfix(model=model_name, block=f"{index + 1}/{total}")

    wan_streamer = flash_streamer = None
    try:
        wan, flash, wan_streamer, flash_streamer, stats = load_streaming_checkpoints(
            WAN_CHECKPOINT,
            FLASH_CHECKPOINT,
            device=device,
            dtype=DTYPE,
            progress_callback=report_block,
        )
    except Exception:
        block_progress.close()
        raise
    print(
        "Non-block weights resident on GPU: "
        f"Wan {stats['wan_non_block_bytes'] / 2**20:.1f} MiB; "
        f"Flash {stats['flash_non_block_bytes'] / 2**20:.1f} MiB."
    )
    _report_memory("after loading")
    torch.cuda.reset_peak_memory_stats(device)

    pipeline = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": SEED,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )
    print("Preparing Wan's static streaming conditioning...")
    pipeline.prepare_streaming(
        model=wan,
        prompt_embeds=wan.prompt_embeds,
        device=device,
        compute_dtype=DTYPE,
    )
    print("PASS: Wan conditioning ready; all Wan transformer blocks released.")

    stream = CollaborativeFrameStream(
        wan_model=wan,
        flash_model=flash,
        wan_pipeline=pipeline,
        prompt_embeds=wan.prompt_embeds,
        device=device,
        compute_dtype=DTYPE,
        window_size=WINDOW_SIZE,
        seed=SEED,
    )

    frames = iter_frames(INPUT_VIDEO, max_frames=MAX_FRAMES)
    packets = _input_packets(frames, fps)
    started = time.perf_counter()
    output_count = 0
    try:
        with VideoWriter(OUTPUT_VIDEO, fps) as writer:
            progress = tqdm(
                stream.frames(packets),
                total=MAX_FRAMES,
                desc="RelayVSR",
                unit="frame",
                dynamic_ncols=True,
            )
            for result in progress:
                prediction = result.rgb
                if OUTPUT_SCALE != 4:
                    prediction = F.interpolate(
                        prediction,
                        scale_factor=OUTPUT_SCALE / 4.0,
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                rgb = (
                    prediction[0]
                    .add(1)
                    .mul_(127.5)
                    .clamp_(0, 255)
                    .to(torch.uint8)
                )
                writer.write(rgb.permute(1, 2, 0).contiguous().cpu())
                output_count += 1
                progress.set_postfix(
                    keyframes=stream.keyframe_count,
                    window=f"{result.window_start}-{result.window_end}",
                )
            progress.close()
        elapsed = time.perf_counter() - started
        peak_mib = torch.cuda.max_memory_allocated(device) / 2**20
        print(f"PASS: saved {output_count} frames to {OUTPUT_VIDEO}")
        print(f"Elapsed: {elapsed:.2f}s; average: {elapsed / max(output_count, 1):.2f}s/frame")
        print(f"Peak allocated CUDA memory: {peak_mib:.1f} MiB")
        print(f"Wan reference frames generated: {stream.keyframe_count}")
    finally:
        packets.close()
        wan_streamer.close()
        flash_streamer.close()
        block_progress.close()


if __name__ == "__main__":
    main()
