# CodeFormer video face restoration

PyCharm-ready video face-restoration runner for LTX 2.3 talking videos.

1. Open `run_video.py` and set `INPUT_VIDEO`.
2. Run it in the existing PyTorch/CUDA environment.
3. First run downloads the official CodeFormer source and required pretrained weights.
4. The initial run processes 48 frames. Set `MAX_FRAMES = 0` for the full video after inspecting the sample.

The pipeline uses CodeFormer only: no GFPGAN, Real-ESRGAN, or background upscaler. It keeps the original resolution and remuxes the original audio into the output. FFmpeg or `imageio-ffmpeg` must be available.

Settings for fidelity and blending are at the top of `run_video.py`.
