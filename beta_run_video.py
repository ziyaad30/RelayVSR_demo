from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


# ---------------------------------------------------------------------------
# PyCharm configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_VIDEO = Path(os.environ.get("CODEFORMER_INPUT", r"C:\Users\User\Desktop\tests\lite_video\outputs\video.mp4"))
OUTPUT_VIDEO = Path(os.environ.get("CODEFORMER_OUTPUT", str(PROJECT_ROOT / "outputs" / "codeformer_restored.mp4")))

# CodeFormer controls:
# Higher FIDELITY_WEIGHT preserves the original face more strongly.
# RESTORE_STRENGTH blends the restored face result with the original frame.
FIDELITY_WEIGHT = float(os.environ.get("CODEFORMER_FIDELITY", "0.80"))
RESTORE_STRENGTH = float(os.environ.get("CODEFORMER_STRENGTH", "0.65"))

# 0 means process the whole video. Set to e.g. 24 for a one-second test.
MAX_FRAMES = int(os.environ.get("CODEFORMER_MAX_FRAMES", "0"))
BACKGROUND_ENHANCE = os.environ.get("CODEFORMER_BG_ENHANCE", "0") == "1"
BACKGROUND_STRENGTH = float(os.environ.get("CODEFORMER_BG_STRENGTH", "0.35"))
OUTPUT_SCALE = int(os.environ.get("CODEFORMER_OUTPUT_SCALE", "1"))
if OUTPUT_SCALE not in (1, 2):
    raise ValueError("CODEFORMER_OUTPUT_SCALE must be 1 or 2.")
# A 2× output necessarily requires Real-ESRGAN, even if the enhancement toggle is off.
BACKGROUND_ENHANCE = BACKGROUND_ENHANCE or OUTPUT_SCALE == 2

# Mobile RetinaFace is lighter than the ResNet50 detector.
DETECTION_MODEL = "retinaface_mobile0.25"
DEVICE = "cuda"
CPU_THREADS = 4
OVERWRITE_OUTPUT = True

VENDOR_ROOT = PROJECT_ROOT / "_vendor"
CODEFORMER_ROOT = VENDOR_ROOT / "CodeFormer"
WEIGHTS_ROOT = PROJECT_ROOT / "weights"
CODEFORMER_WEIGHTS = WEIGHTS_ROOT / "CodeFormer" / "codeformer.pth"
FACELIB_WEIGHTS = WEIGHTS_ROOT / "facelib"


def ensure_dependencies() -> None:
    packages = {
        "addict": "addict",
        "lmdb": "lmdb",
        "yaml": "PyYAML",
        "yapf": "yapf",
        "scipy": "scipy",
        "skimage": "scikit-image",
        "requests": "requests",
        # Imported by BasicSR losses during package initialization, even for inference.
        "lpips": "lpips",
    }
    if shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None:
        packages["imageio_ffmpeg"] = "imageio-ffmpeg"
    missing = [package for module, package in packages.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        print("Installing CodeFormer runtime dependencies: " + ", ".join(missing), flush=True)
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *missing
        ])


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 1024:
        return

    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "CodeFormer-video-runner"})
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length", "0"))
        with partial.open("wb") as output, tqdm(
            total=total or None, unit="B", unit_scale=True,
            desc=f"Downloading {destination.name}", dynamic_ncols=True
        ) as progress:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                progress.update(len(chunk))
    partial.replace(destination)


def ensure_codeformer_source() -> None:
    marker = CODEFORMER_ROOT / "basicsr" / "archs" / "codeformer_arch.py"
    if not marker.is_file():
        VENDOR_ROOT.mkdir(parents=True, exist_ok=True)
        archive = VENDOR_ROOT / "CodeFormer-main.zip"
        download_file("https://codeload.github.com/sczhou/CodeFormer/zip/refs/heads/master", archive)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(VENDOR_ROOT)
        extracted = VENDOR_ROOT / "CodeFormer-master"
        if not (extracted / "basicsr" / "archs" / "codeformer_arch.py").is_file():
            raise RuntimeError("Downloaded CodeFormer source has an unexpected layout.")
        if CODEFORMER_ROOT.exists():
            shutil.rmtree(CODEFORMER_ROOT)
        extracted.rename(CODEFORMER_ROOT)
        archive.unlink(missing_ok=True)

    # The upstream source archive omits this generated file in some revisions.
    # BasicSR imports these names from basicsr.version at package startup.
    version_file = CODEFORMER_ROOT / "basicsr" / "version.py"
    if not version_file.is_file():
        version_file.write_text(
            "# Generated compatibility version file.\n"
            "__version__ = '1.3.2'\n"
            "__gitsha__ = '1.3.2'\n"
            "version_info = (1, 3, 2)\n",
            encoding="utf-8",
        )


def ensure_weights() -> None:
    download_file(
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        CODEFORMER_WEIGHTS,
    )
    if DETECTION_MODEL == "retinaface_mobile0.25":
        detector_name = "detection_mobilenet0.25_Final.pth"
    else:
        detector_name = "detection_Resnet50_Final.pth"
    download_file(
        f"https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/{detector_name}",
        FACELIB_WEIGHTS / detector_name,
    )


def configure_imports() -> None:
    if str(CODEFORMER_ROOT) not in sys.path:
        sys.path.insert(0, str(CODEFORMER_ROOT))
    os.chdir(CODEFORMER_ROOT)


def enhance_frame_details(frame: np.ndarray, strength: float) -> np.ndarray:
    """Apply restrained luminance-only local contrast and sharpening."""
    if strength <= 0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    luminance, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.0 + 0.35 * strength, tileGridSize=(8, 8))
    enhanced = clahe.apply(luminance)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    amount = 0.55 * strength
    sharpened = cv2.addWeighted(enhanced, 1.0 + amount, blurred, -amount, 0)
    merged = cv2.merge((sharpened, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)



def ensure_realesrgan_weights() -> Path:
    weights_dir = PROJECT_ROOT / "weights" / "RealESRGAN"
    weights_dir.mkdir(parents=True, exist_ok=True)
    path = weights_dir / "RealESRGAN_x2plus.pth"
    download_file(
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        path,
    )
    return path


def build_realesrgan(device: torch.device):
    """Load the x2plus model in FP32; tiled inference keeps VRAM use manageable."""
    from basicsr.archs.rrdbnet_arch import RRDBNet

    weights_path = ensure_realesrgan_weights()
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=2,
    )
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    del checkpoint, state
    return model


def enhance_realesrgan_frame(frame: np.ndarray, model, device: torch.device,
                             blend: float, output_scale: int = 1,
                             tile: int = 128, tile_pad: int = 10) -> np.ndarray:
    """Run tiled Real-ESRGAN x2; retain 2× or downsample to source dimensions."""
    if blend <= 0:
        return frame
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().unsqueeze(0)
    tensor = tensor.to(device).div_(255.0)
    _, _, h, w = tensor.shape
    scale = 2
    output = torch.empty((1, 3, h * scale, w * scale), device=device, dtype=torch.float32)

    with torch.inference_mode():
        for top in range(0, h, tile):
            for left in range(0, w, tile):
                bottom = min(top + tile, h)
                right = min(left + tile, w)
                in_top = max(top - tile_pad, 0)
                in_left = max(left - tile_pad, 0)
                in_bottom = min(bottom + tile_pad, h)
                in_right = min(right + tile_pad, w)
                patch = tensor[:, :, in_top:in_bottom, in_left:in_right]
                restored = model(patch)
                crop_top = (top - in_top) * scale
                crop_left = (left - in_left) * scale
                crop_bottom = crop_top + (bottom - top) * scale
                crop_right = crop_left + (right - left) * scale
                output[:, :, top * scale:bottom * scale, left * scale:right * scale] = restored[
                    :, :, crop_top:crop_bottom, crop_left:crop_right
                ]
                del patch, restored

    output = output.clamp_(0, 1)[0].permute(1, 2, 0).mul_(255).byte().cpu().numpy()
    enhanced = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    del tensor, output
    if output_scale == 1:
        enhanced = cv2.resize(enhanced, (width, height), interpolation=cv2.INTER_AREA)
        base = frame
    else:
        base = cv2.resize(frame, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(base, 1.0 - blend, enhanced, blend, 0.0)


def create_audio_muxer(silent_video: Path, original: Path, final: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as error:
            raise RuntimeError(
                "FFmpeg is required to preserve the original speech/audio. "
                "Install imageio-ffmpeg in this Python environment and rerun."
            ) from error

    command = [
        ffmpeg, "-y", "-i", str(silent_video), "-i", str(original),
        "-map", "0:v:0", "-map", "1:a?",
        # OpenCV writes mp4v, which many browsers cannot decode in an HTML5 video element.
        # Produce browser-compatible H.264 video and AAC audio instead.
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", str(final),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this runner is configured for the GTX 1650.")
    if not INPUT_VIDEO.is_file():
        raise FileNotFoundError(f"Input video not found: {INPUT_VIDEO}")
    if INPUT_VIDEO.resolve() == OUTPUT_VIDEO.resolve():
        raise ValueError("Input and output paths must differ.")
    if OUTPUT_VIDEO.exists() and not OVERWRITE_OUTPUT:
        raise FileExistsError(OUTPUT_VIDEO)

    ensure_dependencies()
    ensure_codeformer_source()
    configure_imports()
    ensure_weights()

    from torchvision.transforms.functional import normalize
    from basicsr.archs.codeformer_arch import CodeFormer
    from basicsr.utils import img2tensor, tensor2img
    from facelib.utils.face_restoration_helper import FaceRestoreHelper
    import facelib.utils.face_restoration_helper as face_helper_module

    torch.set_num_threads(CPU_THREADS)
    device = torch.device(DEVICE)
    torch.backends.cudnn.benchmark = False

    print(f"PyTorch {torch.__version__}; CUDA device: {torch.cuda.get_device_name(device)}")
    print(f"Input:  {INPUT_VIDEO}")
    print(f"Output: {OUTPUT_VIDEO}")
    print(f"CodeFormer fidelity: {FIDELITY_WEIGHT:.2f}; blend: {RESTORE_STRENGTH:.2f}")
    print("Real-ESRGAN background enhancement: " + ("ON" if BACKGROUND_ENHANCE else "OFF") + f"; blend: {BACKGROUND_STRENGTH:.2f}")
    print(f"Output resolution: {OUTPUT_SCALE}x ({'upscaled' if OUTPUT_SCALE == 2 else 'source dimensions'})")
    print("Loading Real-ESRGAN x2plus and CodeFormer (both FP32)...", flush=True)

    realesrgan = build_realesrgan(device) if BACKGROUND_ENHANCE else None

    net = CodeFormer(
        dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
        connect_list=["32", "64", "128", "256"],
    ).to(device)
    checkpoint = torch.load(CODEFORMER_WEIGHTS, map_location="cpu", weights_only=False)
    state = checkpoint.get("params_ema", checkpoint)
    net.load_state_dict(state, strict=True)
    net.eval()
    del checkpoint, state

    # Parsing is disabled for a lighter pipeline. The upstream helper creates
    # its parser even when use_parse=False, so bypass that unnecessary model.
    face_helper_module.init_parsing_model = lambda *args, **kwargs: None
    face_helper = FaceRestoreHelper(
        upscale_factor=1,
        face_size=512,
        crop_ratio=(1, 1),
        det_model=DETECTION_MODEL,
        save_ext="png",
        use_parse=False,
        device=device,
    )

    capture = cv2.VideoCapture(str(INPUT_VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {INPUT_VIDEO}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 0:
        capture.release()
        raise RuntimeError("Could not determine input frame rate.")

    limit = frame_count if MAX_FRAMES == 0 else min(frame_count, MAX_FRAMES)
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    silent_video = OUTPUT_VIDEO.with_name(OUTPUT_VIDEO.stem + ".silent.mp4")
    output_width, output_height = width * OUTPUT_SCALE, height * OUTPUT_SCALE
    writer = cv2.VideoWriter(
        str(silent_video), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (output_width, output_height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not create temporary output video.")

    started = time.perf_counter()
    restored_frames = 0
    no_face_frames = 0
    try:
        with tqdm(total=limit, desc="Real-ESRGAN + CodeFormer", unit="frame", dynamic_ncols=True) as bar:
            while restored_frames < limit:
                ok, frame = capture.read()
                if not ok:
                    break

                original = frame.copy()
                working_frame = enhance_realesrgan_frame(
                    original, realesrgan, device, BACKGROUND_STRENGTH, OUTPUT_SCALE
                ) if BACKGROUND_ENHANCE else original
                face_helper.clean_all()
                face_helper.read_image(working_frame)
                face_count = face_helper.get_face_landmarks_5(
                    only_center_face=False, resize=640, eye_dist_threshold=5
                )

                if face_count:
                    face_helper.align_warp_face()
                    for cropped_face in face_helper.cropped_faces:
                        face_tensor = img2tensor(
                            cropped_face.astype(np.float32) / 255.0,
                            bgr2rgb=True, float32=True,
                        )
                        normalize(
                            face_tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5),
                            inplace=True,
                        )
                        face_tensor = face_tensor.unsqueeze(0).to(device)
                        with torch.inference_mode():
                            output = net(face_tensor, w=FIDELITY_WEIGHT, adain=True)[0]
                        restored_face = tensor2img(
                            output, rgb2bgr=True, min_max=(-1, 1)
                        ).astype(np.uint8)
                        face_helper.add_restored_face(restored_face, cropped_face)
                        del face_tensor, output

                    face_helper.get_inverse_affine(None)
                    restored = face_helper.paste_faces_to_input_image()
                    if restored is not None:
                        if restored.shape[:2] != working_frame.shape[:2]:
                            restored = cv2.resize(
                                restored, (output_width, output_height),
                                interpolation=cv2.INTER_LANCZOS4
                            )
                        frame_out = cv2.addWeighted(
                            working_frame, 1.0 - RESTORE_STRENGTH,
                            restored, RESTORE_STRENGTH, 0.0,
                        )
                    else:
                        frame_out = working_frame
                else:
                    no_face_frames += 1
                    frame_out = working_frame

                writer.write(frame_out)
                restored_frames += 1
                bar.update(1)
                bar.set_postfix(faces=int(face_count), no_face=no_face_frames)

                if restored_frames % 12 == 0:
                    del frame_out
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
    finally:
        capture.release()
        writer.release()

    if restored_frames == 0:
        silent_video.unlink(missing_ok=True)
        raise RuntimeError("No frames were read from the input video.")

    print(f"Processed {restored_frames} frames; frames without detected faces: {no_face_frames}")
    print(f"Enhancement + face-restoration time: {elapsed:.1f}s ({elapsed / restored_frames:.2f}s/frame)")
    print("Restoring the original audio track...", flush=True)
    try:
        create_audio_muxer(silent_video, INPUT_VIDEO, OUTPUT_VIDEO)
    finally:
        silent_video.unlink(missing_ok=True)

    print(f"PASS: saved video with original audio: {OUTPUT_VIDEO}")
    if realesrgan is not None:
        del realesrgan
    del net
    if torch.cuda.is_available():
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
