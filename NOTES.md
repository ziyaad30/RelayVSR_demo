# NOTES

## Project
CodeFormer face restoration for LTX 2.3 generated talking videos.
Repository: https://github.com/ziyaad30/RelayVSR_demo

## Goal
Improve generated faces, especially teeth and mouth details, without GFPGAN or Real-ESRGAN. Preserve original frame dimensions and the original audio track.

## Runtime
- Windows 11, Python 3.12.16, PyTorch 2.6.0+cu124.
- NVIDIA GTX 1650 4 GB (SM75), system RAM 16 GB.
- Keep the existing PyTorch/CUDA installation; never upgrade torch as part of setup.
- Entry point: run_video.py (PyCharm-ready; edit paths/settings at top).
- Official CodeFormer source and model weights are downloaded automatically on first run.
- CodeFormer runs FP32; no GFPGAN, Real-ESRGAN, background upsampler, or face upsampler.
- RetinaFace Mobile detector is used to reduce overhead. Face parsing is disabled.
- Fidelity weight defaults to 0.80 and restored-frame blend to 0.65 to limit invented facial detail.
- Original audio is muxed back into the final MP4. FFmpeg or imageio-ffmpeg is required.

## Configuration
- INPUT_VIDEO: source LTX video.
- OUTPUT_VIDEO: restored output.
- MAX_FRAMES: 48-frame initial test; set to 0 for the entire video.
- FIDELITY_WEIGHT: higher values preserve more input detail.
- RESTORE_STRENGTH: blends CodeFormer output with the original frame.

## Important
CodeFormer is face restoration, not whole-frame super-resolution. It does not upscale the background. Its per-frame face restoration may still vary slightly between adjacent frames; inspect a short sample before processing a long video.

