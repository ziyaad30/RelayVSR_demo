from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from uuid import uuid4

import cv2
from flask import Flask, jsonify, render_template_string, request, send_file
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "faceswap"
INSIGHTFACE_ROOT = WEIGHTS / "insightface"
MODEL_DIR = INSIGHTFACE_ROOT / "models" / "buffalo_l"
SWAPPER_PATH = WEIGHTS / "inswapper_128.onnx"
UPLOADS = ROOT / "uploads" / "faceswap"
OUTPUTS = ROOT / "outputs" / "faceswap"
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip"
SWAPPER_URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx"
ALLOWED_IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ALLOWED_VIDEOS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

for folder in (UPLOADS, OUTPUTS, WEIGHTS):
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024

lock = threading.Lock()
job = {
    "state": "idle", "message": "Choose a source face and target video.",
    "progress": 0, "current": 0, "total": 0, "faces": 0,
    "started": None, "eta": None, "output": None, "error": None, "logs": []
}
worker = None


def log(message: str) -> None:
    line = str(message).strip()
    if not line:
        return
    with lock:
        job["logs"] = (job["logs"] + [line[-220:]])[-35:]


def set_message(message: str) -> None:
    with lock:
        job["message"] = message


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 1024:
        return

    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "Local-FaceSwap-App"}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    request_obj = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request_obj, timeout=60)
    except Exception:
        if offset:
            partial.unlink(missing_ok=True)
            request_obj = urllib.request.Request(url, headers={"User-Agent": "Local-FaceSwap-App"})
            response = urllib.request.urlopen(request_obj, timeout=60)
            offset = 0
        else:
            raise

    status = getattr(response, "status", 200)
    if offset and status != 206:
        partial.unlink(missing_ok=True)
        offset = 0
        response.close()
        request_obj = urllib.request.Request(url, headers={"User-Agent": "Local-FaceSwap-App"})
        response = urllib.request.urlopen(request_obj, timeout=60)

    remaining = int(response.headers.get("Content-Length", "0"))
    total = offset + remaining if remaining else None
    from tqdm import tqdm
    mode = "ab" if offset else "wb"
    with response, partial.open(mode) as stream, tqdm(
        total=total, initial=offset, unit="B", unit_scale=True,
        desc=f"Downloading {destination.name}", dynamic_ncols=True
    ) as progress:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            stream.write(chunk)
            progress.update(len(chunk))
    if partial.stat().st_size < 1024:
        raise RuntimeError(f"Download appears incomplete: {destination.name}")
    partial.replace(destination)


def ensure_dependencies() -> None:
    # The WebUI must never modify the active Python environment.
    required = {
        "tqdm": "tqdm",
        "onnx": "onnx",
        "onnxruntime": "onnxruntime (GPU recommended; CPU also works)",
        "insightface": "insightface",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "skimage": "scikit-image",
        "prettytable": "prettytable",
        "easydict": "easydict",
        "albumentations": "albumentations",
        "requests": "requests",
        "PIL": "Pillow",
        "matplotlib": "matplotlib",
    }
    if shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None:
        required["imageio_ffmpeg"] = "imageio-ffmpeg (or install FFmpeg separately)"

    missing = []
    for module, package in required.items():
        try:
            available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            available = False
        if not available:
            missing.append(package)

    if missing:
        raise RuntimeError(
            "Required packages are missing from the current Python environment: "
            + ", ".join(missing)
            + ". The Face Swap WebUI will NOT install or change packages. "
              "Install dependencies manually in a separate environment, then restart the app."
        )


def ensure_models() -> None:
    set_message("Downloading face-analysis and swapper models…")
    buffalo_zip = WEIGHTS / "buffalo_l.zip"
    required_models = (
        "det_10g.onnx", "w600k_r50.onnx", "2d106det.onnx",
        "1k3d68.onnx", "genderage.onnx"
    )

    def model_is_ready(name: str) -> bool:
        path = MODEL_DIR / name
        return path.is_file() and path.stat().st_size > 1024

    if not all(model_is_ready(name) for name in required_models):
        download_file(BUFFALO_URL, buffalo_zip)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        # The release ZIP has appeared with different parent-folder layouts.
        # Copy the expected ONNX files by basename rather than assuming one
        # exact directory structure inside the archive.
        try:
            with zipfile.ZipFile(buffalo_zip) as archive:
                for info in archive.infolist():
                    basename = Path(info.filename).name
                    if basename not in required_models or info.is_dir():
                        continue
                    target = MODEL_DIR / basename
                    with archive.open(info) as source, target.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    if target.stat().st_size <= 1024:
                        target.unlink(missing_ok=True)
        except zipfile.BadZipFile as exc:
            buffalo_zip.unlink(missing_ok=True)
            raise RuntimeError(
                "The buffalo_l download is not a valid ZIP file. Delete weights/faceswap/buffalo_l.zip and retry."
            ) from exc

        missing = [name for name in required_models if not model_is_ready(name)]
        if missing:
            archive_entries = []
            with zipfile.ZipFile(buffalo_zip) as archive:
                archive_entries = archive.namelist()[:12]
            raise RuntimeError(
                "The buffalo_l archive was downloaded, but these model files were not found: "
                + ", ".join(missing)
                + ". Archive entries: "
                + ", ".join(archive_entries)
                + ". The app now searches nested ZIP folders automatically."
            )

    download_file(SWAPPER_URL, SWAPPER_PATH)


def load_models():
    ensure_dependencies()
    ensure_models()

    import numpy as np
    # Compatibility aliases used by older InsightFace code with newer NumPy.
    for alias, replacement in (("int", int), ("float", float), ("bool", bool)):
        if alias not in np.__dict__:
            setattr(np, alias, replacement)

    # On Windows, ONNX Runtime may not find the CUDA/cuDNN DLLs bundled
    # with the installed PyTorch CUDA build. Add those directories before
    # importing ONNX Runtime so CUDAExecutionProvider can initialize.
    dll_handles = []
    if os.name == "nt":
        try:
            import torch
            torch_package = Path(torch.__file__).resolve().parent
            torch_lib = torch_package / "lib"
            dll_dirs = [torch_lib]
            # pip/conda CUDA runtime wheels live beside the torch package,
            # under site-packages/nvidia, not inside torch/nvidia.
            nvidia_root = torch_package.parent / "nvidia"
            if nvidia_root.is_dir():
                dll_dirs.extend(path for path in nvidia_root.glob("*/bin") if path.is_dir())
            for dll_dir in dll_dirs:
                if dll_dir.is_dir():
                    dll_handles.append(os.add_dll_directory(str(dll_dir)))
                    os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
            log(
                "PyTorch CUDA: "
                + str(torch.version.cuda)
                + " | GPU available: "
                + str(torch.cuda.is_available())
            )
        except Exception as exc:
            log("Could not preload PyTorch CUDA DLL folders: " + str(exc)[:180])

    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            log("ONNX Runtime DLL preload note: " + str(exc)[:160])

    import insightface
    from insightface.app import FaceAnalysis

    available = ort.get_available_providers()
    log("ONNX Runtime " + getattr(ort, "__version__", "unknown") + " providers: " + ", ".join(available))
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            "ONNX Runtime CUDAExecutionProvider is unavailable. The app will not silently use CPU. "
            "Detected module: " + str(getattr(ort, "__file__", "unknown"))
            + " | ORT version: " + str(getattr(ort, "__version__", "unknown"))
            + " | Providers: " + ", ".join(available)
            + ". Check that onnxruntime-gpu is installed in this Python environment, "
              "that the CPU-only onnxruntime package is not shadowing it, and that its CUDA/cuDNN "
              "DLL requirements match the installed CUDA libraries."
        )

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    log("Preparing buffalo_l face analysis on CUDA…")

    # Face swapping only needs detection and recognition. Loading the
    # optional landmark_3d_68 and genderage models is unnecessary and can
    # cause an avoidable CPU-only session on some ONNX Runtime builds.
    analysis = FaceAnalysis(
        name="buffalo_l", root=str(INSIGHTFACE_ROOT),
        allowed_modules=["detection", "recognition"],
        providers=providers
    )
    analysis.prepare(ctx_id=0, det_size=(640, 640))
    swapper = insightface.model_zoo.get_model(
        str(SWAPPER_PATH), providers=providers
    )

    # Confirm CUDA is actually selected by every ONNX session, not merely
    # present in ONNX Runtime's global provider list.
    session_reports = []
    required_analysis_models = {"detection", "recognition"}
    loaded_analysis_models = set(analysis.models.keys())
    missing_analysis_models = required_analysis_models - loaded_analysis_models
    if missing_analysis_models:
        raise RuntimeError(
            "InsightFace did not load required face-swap models: "
            + ", ".join(sorted(missing_analysis_models))
            + ". Loaded models: " + ", ".join(sorted(loaded_analysis_models))
        )

    for model_name, model in analysis.models.items():
        session = getattr(model, "session", None)
        if session is None:
            raise RuntimeError(f"Face-analysis model {model_name} has no ONNX session.")
        session_providers = session.get_providers()
        session_reports.append((model_name, session_providers))
        if not session_providers or session_providers[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                f"Required face-analysis model {model_name} did not activate CUDA: {session_providers}"
            )
    swapper_providers = swapper.session.get_providers()
    session_reports.append(("inswapper_128", swapper_providers))
    if not swapper_providers or swapper_providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "inswapper_128 did not activate CUDA: " + str(swapper_providers)
        )

    for model_name, session_providers in session_reports:
        log(model_name + " providers: " + ", ".join(session_providers))
    log("Face models ready (CUDA).")
    return analysis, swapper, np, True


def select_face(faces, choice: str):
    if not faces:
        return None
    if choice == "leftmost":
        return min(faces, key=lambda face: float(face.bbox[0]))
    if choice == "rightmost":
        return max(faces, key=lambda face: float(face.bbox[0]))
    return max(faces, key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))


def process_job(source_path: Path, video_path: Path, output_path: Path,
                source_choice: str, target_choice: str, blend: float, max_frames: int) -> None:
    silent_path = output_path.with_name(output_path.stem + "_silent.mp4")
    capture = None
    writer = None
    started = time.time()
    try:
        log("Preparing face-swap models…")
        analysis, swapper, np, use_cuda = load_models()

        source_image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if source_image is None:
            raise RuntimeError("Could not read the source face image.")
        source_faces = analysis.get(source_image)
        if not source_faces:
            raise RuntimeError("No face was detected in the source image.")
        source_face = select_face(source_faces, source_choice)
        log(f"Source image: {len(source_faces)} face(s) detected; selected one.")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError("Could not open the target video.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not fps or fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError("Could not read the target video's frame rate or dimensions.")
        total = frame_count if max_frames == 0 else min(frame_count, max_frames)
        if total <= 0:
            raise RuntimeError("The target video contains no readable frames.")

        writer = cv2.VideoWriter(
            str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError("Could not create the temporary output video.")

        with lock:
            job.update(state="running", message="Swapping faces frame by frame…",
                       progress=0, current=0, total=total, faces=0,
                       started=started, eta=None)

        from tqdm import tqdm
        progress = tqdm(total=total, desc="Face swap", unit="frame", dynamic_ncols=True)
        processed_faces = 0
        current = 0
        while current < total:
            ok, frame = capture.read()
            if not ok:
                break
            target_faces = analysis.get(frame)
            if target_faces:
                if target_choice == "all":
                    chosen = sorted(target_faces, key=lambda face: float(face.bbox[0]))
                else:
                    chosen_face = select_face(target_faces, target_choice)
                    chosen = [chosen_face] if chosen_face is not None else []
                swapped = frame
                for target_face in chosen:
                    swapped = swapper.get(swapped, target_face, source_face, paste_back=True)
                    processed_faces += 1
                if blend < 1.0:
                    swapped = cv2.addWeighted(frame, 1.0 - blend, swapped, blend, 0.0)
                frame = swapped

            writer.write(frame)
            current += 1
            progress.update(1)
            elapsed = max(time.time() - started, 0.01)
            eta = max(0, int((elapsed / current) * (total - current)))
            with lock:
                job.update(
                    current=current, progress=min(99, int(current * 100 / total)),
                    faces=processed_faces, eta=eta,
                    message="Swapping faces…"
                )
            if current % 10 == 0 or current == total:
                log(f"Processed {current}/{total} frames; swapped faces: {processed_faces}.")
        progress.close()
        capture.release()
        capture = None
        writer.release()
        writer = None

        if current == 0:
            raise RuntimeError("No video frames could be decoded.")
        if current < total:
            log(f"Video ended after {current} frames.")
        set_message("Restoring the original audio…")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg, "-y", "-i", str(silent_path), "-i", str(video_path),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart", str(output_path)
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        silent_path.unlink(missing_ok=True)
        with lock:
            job.update(state="complete", message="Face swap complete.",
                       progress=100, current=current, total=current,
                       eta=0, output=output_path.name,
                       elapsed=round(time.time() - started, 1))
        log(f"PASS: saved video with original audio; {processed_faces} face swaps.")
    except Exception as exc:
        log("ERROR: " + str(exc))
        with lock:
            job.update(state="error", message="Face swap failed.", error=str(exc),
                       elapsed=round(time.time() - started, 1))
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        silent_path.unlink(missing_ok=True)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Framework · Face swap</title>
<style>
:root{color-scheme:dark;--bg:#111412;--side:#171b18;--panel:#1a1f1c;--line:#2b332e;--text:#edf0e9;--muted:#929c93;--accent:#c7e58b;--warm:#d8a66d;--danger:#d77c70}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px "Segoe UI",sans-serif}.shell{max-width:1500px;margin:auto;padding:0 38px}.top{height:68px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;color:var(--muted);font-size:11px}.top b{color:var(--text);font-weight:600}.local{font:9px Consolas,monospace;letter-spacing:1px;color:var(--accent)}.heading{padding:38px 0 27px;display:flex;justify-content:space-between;align-items:end;gap:20px}.eyebrow{font:10px Consolas,monospace;letter-spacing:1.5px;color:var(--accent)}h1{font-size:38px;letter-spacing:-1.5px;margin:10px 0 7px}.heading p{margin:0;color:var(--muted);font-size:13px}.model{border:1px solid #344034;border-radius:7px;padding:11px 14px;font:10px Consolas,monospace;color:var(--accent);white-space:nowrap}.grid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(300px,.8fr);gap:18px;align-items:start}.column{display:grid;gap:18px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:21px}.panel-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}.panel-head h2{font-size:14px;margin:0}.tag{font:10px Consolas,monospace;color:var(--accent);border:1px solid #3c493d;border-radius:5px;padding:5px 7px;margin-right:9px}.meta{font:9px Consolas,monospace;color:#78837a;letter-spacing:.7px}.upload-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.upload{height:174px;border:1px dashed #48564a;border-radius:7px;background:#1d241f;display:flex;flex-direction:column;align-items:center;justify-content:center;cursor:pointer;text-align:center;padding:12px;overflow:hidden}.upload:hover,.upload.drag{border-color:var(--accent);background:#222c23}.upload input{display:none}.upload .symbol{font-size:25px;color:var(--accent);margin-bottom:10px}.upload strong{font-size:12px}.upload small{font-size:10px;color:var(--muted);margin-top:6px}.upload img,.upload video{max-width:100%;max-height:105px;object-fit:contain;border-radius:4px}.file-name{font:9px Consolas,monospace;color:var(--accent);margin-top:8px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.setting{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:13px 0;border-bottom:1px solid #2a322d}.setting label{font-size:12px;font-weight:600}.setting p{font-size:10px;color:var(--muted);margin:5px 0 0}.setting select,.setting input[type=number]{width:190px;max-width:48%;padding:9px 10px;border:1px solid #39443b;border-radius:5px;background:#202722;color:var(--text);font:11px Consolas,monospace}.range{width:220px;max-width:48%;display:flex;align-items:center;gap:10px}.range output{font:11px Consolas,monospace;color:var(--accent);min-width:34px;text-align:right}.range input{width:100%;accent-color:var(--accent)}.note{margin:16px 0;background:#202720;border-radius:5px;padding:11px;color:#a4afa4;font-size:10px;line-height:1.6}.note b{color:var(--accent)}button{cursor:pointer}.run{width:100%;height:45px;border:0;border-radius:6px;background:var(--accent);color:#1a2118;font-weight:700}.run:disabled{opacity:.35;cursor:not-allowed}.status{font-size:11px;color:#c6cec4;margin:2px 0 15px;min-height:16px}.track{height:5px;background:#303831;border-radius:5px;overflow:hidden}.fill{height:100%;width:0;background:var(--accent);transition:width .3s}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:18px 0}.stat{padding:11px;background:#202722;border:1px solid #2e3931;border-radius:5px}.stat small{display:block;color:#778278;font:8px Consolas,monospace}.stat b{display:block;font-size:17px;margin-top:7px}.logs{border-top:1px solid #2d352f;padding-top:10px;max-height:145px;overflow:auto;font:9px/1.7 Consolas,monospace;color:#8e9b8f}.output video{width:100%;max-height:380px;background:#080a09;border-radius:6px}.empty{height:125px;display:grid;place-items:center;border:1px dashed #3b463d;border-radius:6px;color:var(--muted);font-size:11px}.download{display:block;text-align:center;margin-top:12px;padding:12px;background:#303c2e;color:var(--accent);border:1px solid #485a3f;border-radius:5px;text-decoration:none;font-size:11px}.download.disabled{opacity:.3;pointer-events:none}.footer{border-top:1px solid var(--line);margin-top:28px;padding:17px 0 22px;display:flex;justify-content:space-between;color:#69746b;font:8px Consolas,monospace;letter-spacing:1px}.toast{position:fixed;right:20px;bottom:20px;background:#30231f;border:1px solid #705044;color:#f0c0a0;padding:12px 16px;border-radius:6px;display:none;max-width:380px}
@media(max-width:900px){.shell{padding:0 20px}.grid{grid-template-columns:1fr}.heading{padding-top:28px}}@media(max-width:580px){.shell{padding:0 13px}.heading{display:block}.model{display:inline-block;margin-top:15px}h1{font-size:31px}.upload-grid{grid-template-columns:1fr}.upload{height:145px}.panel{padding:15px}.setting{gap:8px}.setting>div:first-child{max-width:53%}.range{max-width:45%}.setting select,.setting input[type=number]{max-width:45%}.footer{font-size:7px;gap:10px}}
</style></head><body><div class="shell">
<header class="top"><div>WORKSPACE <span style="padding:0 8px;color:#566057">/</span><b>Face swap</b></div><div class="local">LOCAL GPU WORKFLOW · <span id="engine">READY</span></div></header>
<section class="heading"><div><div class="eyebrow">AI VIDEO WORKFLOW</div><h1>Face swap<span style="color:var(--accent)">.</span></h1><p>Use a face from an image as the identity source for a face in a video.</p></div><div class="model">INSIGHTFACE · INSWAPPER 128</div></section>
<div class="grid"><main class="column">
<section class="panel"><div class="panel-head"><h2><span class="tag">01</span>Input files</h2><span class="meta">SOURCE IMAGE + TARGET VIDEO</span></div>
<div class="upload-grid">
<label class="upload" id="sourceDrop"><input id="sourceFile" type="file" accept="image/png,image/jpeg,image/webp,image/bmp"><span class="symbol">▧</span><strong>Source face image</strong><small>Choose a clear image containing the face to use</small><img id="sourcePreview" style="display:none"><span class="file-name" id="sourceName"></span></label>
<label class="upload" id="videoDrop"><input id="videoFile" type="file" accept="video/*"><span class="symbol">▶</span><strong>Target video</strong><small>Choose the video where the face will be replaced</small><video id="targetPreview" muted playsinline style="display:none"></video><span class="file-name" id="videoName"></span></label>
</div></section>
<section class="panel"><div class="panel-head"><h2><span class="tag">02</span>Swap settings</h2><span class="meta">IDENTITY + BLENDING</span></div>
<div class="setting"><div><label for="sourceChoice">Source face selection</label><p>If the source image contains multiple faces.</p></div><select id="sourceChoice"><option value="largest">Largest face</option><option value="leftmost">Leftmost face</option><option value="rightmost">Rightmost face</option></select></div>
<div class="setting"><div><label for="targetChoice">Target face selection</label><p>Choose which detected face(s) in each frame to replace.</p></div><select id="targetChoice"><option value="largest">Largest face</option><option value="leftmost">Leftmost face</option><option value="rightmost">Rightmost face</option><option value="all">All detected faces</option></select></div>
<div class="setting"><div><label for="blend">Swap blend</label><p>Blend the swapped frame with the original video frame.</p></div><div class="range"><output id="blendValue">1.00</output><input id="blend" type="range" min="0" max="1" step=".01" value="1"></div></div>
<div class="setting"><div><label for="maxFrames">Maximum frames</label><p>0 processes the full video; use 24 for a short test.</p></div><input id="maxFrames" type="number" min="0" max="1000000" value="0"></div>
<div class="note"><b>Model downloads:</b> On first run the app downloads the buffalo_l face-analysis pack and inswapper_128 model into <code>weights/faceswap</code>. Later runs reuse them. Processing is local. The pretrained models are licensed for non-commercial research use only; contact InsightFace for commercial licensing. Only edit faces and videos you have permission to use.</div>
<button class="run" id="start" disabled>Start face swap</button></section>
</main><aside class="column">
<section class="panel"><div class="panel-head"><h2><span class="tag">03</span>Job monitor</h2><span class="meta" id="state">IDLE</span></div>
<div class="status" id="message">Choose a source face and target video.</div><div class="track"><div class="fill" id="fill"></div></div>
<div class="stats"><div class="stat"><small>FRAMES</small><b id="frames">—</b></div><div class="stat"><small>FACES SWAPPED</small><b id="faces">—</b></div><div class="stat"><small>ETA</small><b id="eta">—</b></div></div><div class="logs" id="logs">Processing activity will appear here.</div></section>
<section class="panel output"><div class="panel-head"><h2><span class="tag">04</span>Output</h2><span class="meta">MP4 · AUDIO PRESERVED</span></div>
<div class="empty" id="empty">Your swapped video will appear here.</div><video id="result" controls playsinline style="display:none"></video><a class="download disabled" id="download" href="#">Download swapped video</a></section>
</aside></div><footer class="footer"><span>FRAMEWORK · LOCAL FACE SWAP</span><span>INSIGHTFACE / ONNX RUNTIME</span></footer></div><div class="toast" id="toast"></div>
<script>
(function(){
const $=id=>document.getElementById(id);
let source=null,video=null,lastState="";
function toast(message){$('toast').textContent=message;$('toast').style.display='block';setTimeout(()=>$('toast').style.display='none',4000)}
function wireFile(input,preview,name,isVideo){
$(input).addEventListener('change',()=>{
const file=$(input).files[0];if(!file)return;
if(isVideo)video=file;else source=file;
$(name).textContent=file.name;
const url=URL.createObjectURL(file);$(preview).src=url;$(preview).style.display='block';
$(preview).parentElement.querySelector('.symbol').style.display='none';
$(preview).parentElement.querySelector('strong').textContent=isVideo?'Target video selected':'Source image selected';
$(preview).parentElement.querySelector('small').textContent=(file.size/1048576).toFixed(1)+' MB';
$('start').disabled=!(source&&video);
});
}
wireFile('sourceFile','sourcePreview','sourceName',false);
wireFile('videoFile','targetPreview','videoName',true);
$('blend').addEventListener('input',()=>{$('blendValue').textContent=Number($('blend').value).toFixed(2)});
$('start').addEventListener('click',async()=>{
if(!source||!video)return;
$('start').disabled=true;$('message').textContent='Uploading files…';
const data=new FormData();data.append('source',source);data.append('video',video);
data.append('source_choice',$('sourceChoice').value);data.append('target_choice',$('targetChoice').value);
data.append('blend',$('blend').value);data.append('max_frames',$('maxFrames').value);
try{const response=await fetch('/api/jobs',{method:'POST',body:data});const result=await response.json();if(!response.ok)throw new Error(result.error||'Could not start face swap.');poll();}
catch(error){toast(error.message);$('start').disabled=false;}
});
async function poll(){
try{const response=await fetch('/api/status');const data=await response.json();
$('state').textContent=data.state.toUpperCase();$('engine').textContent=data.state==='running'?'PROCESSING':'READY';
$('message').textContent=data.message;$('fill').style.width=data.progress+'%';
$('frames').textContent=data.total?(data.current+' / '+data.total):'—';
$('faces').textContent=data.faces||'0';$('eta').textContent=data.eta===null?'—':(data.state==='complete'?'00:00':formatTime(data.eta));
$('logs').innerHTML=(data.logs||[]).map(line=>'<div>'+escapeHtml(line)+'</div>').join('')||'Processing activity will appear here.';
if(data.state==='complete'&&data.output){
$('empty').style.display='none';$('result').style.display='block';$('result').src='/api/output?'+Date.now();
$('download').href='/api/download';$('download').classList.remove('disabled');$('start').disabled=false;
}else if(data.state==='error'){$('start').disabled=false;toast(data.error||'Face swap failed.');}
else if(data.state==='idle'){$('start').disabled=false;}
if(data.state==='running'||data.state==='queued'){setTimeout(poll,1000);}
}catch(error){setTimeout(poll,2000);}
}
function formatTime(value){value=Math.max(0,Math.floor(value));return String(Math.floor(value/60)).padStart(2,'0')+':'+String(value%60).padStart(2,'0')}
function escapeHtml(value){return String(value).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]))}
})();
</script></body></html>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/status")
def status():
    with lock:
        snapshot = dict(job)
        snapshot["logs"] = list(job["logs"])
    return jsonify(snapshot)


@app.post("/api/jobs")
def start_job():
    global worker
    if "source" not in request.files or "video" not in request.files:
        return jsonify(error="Choose both a source face image and a target video."), 400
    source_upload, video_upload = request.files["source"], request.files["video"]
    if not source_upload.filename or not video_upload.filename:
        return jsonify(error="Choose both input files."), 400
    source_name = secure_filename(source_upload.filename)
    video_name = secure_filename(video_upload.filename)
    if Path(source_name).suffix.lower() not in ALLOWED_IMAGES:
        return jsonify(error="Unsupported source image format."), 400
    if Path(video_name).suffix.lower() not in ALLOWED_VIDEOS:
        return jsonify(error="Unsupported video format."), 400
    try:
        source_choice = request.form.get("source_choice", "largest")
        target_choice = request.form.get("target_choice", "largest")
        blend = float(request.form.get("blend", "1"))
        max_frames = int(request.form.get("max_frames", "0"))
        if source_choice not in {"largest", "leftmost", "rightmost"}:
            raise ValueError
        if target_choice not in {"largest", "leftmost", "rightmost", "all"}:
            raise ValueError
        if not 0 <= blend <= 1 or not 0 <= max_frames <= 1000000:
            raise ValueError
    except ValueError:
        return jsonify(error="One or more settings are invalid."), 400

    with lock:
        if job["state"] == "running":
            return jsonify(error="A face-swap job is already running."), 409
        job_id = uuid4().hex[:10]
        source_path = UPLOADS / f"{job_id}_{source_name}"
        video_path = UPLOADS / f"{job_id}_{video_name}"
        output_path = OUTPUTS / f"{Path(video_name).stem}_faceswap_{job_id}.mp4"
        source_upload.save(source_path)
        video_upload.save(video_path)
        job.update(state="running", message="Job queued…", progress=0, current=0,
                   total=0, faces=0, started=time.time(), eta=None,
                   output=None, error=None, logs=[])
        worker = threading.Thread(
            target=process_job,
            args=(source_path, video_path, output_path, source_choice,
                  target_choice, blend, max_frames),
            daemon=True
        )
        worker.start()
    return jsonify(ok=True)


@app.get("/api/output")
def output():
    with lock:
        name = job.get("output")
    if not name:
        return "No output is ready.", 404
    path = OUTPUTS / name
    if not path.is_file():
        return "Output file not found.", 404
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.get("/api/download")
def download():
    with lock:
        name = job.get("output")
    if not name:
        return "No output is ready.", 404
    path = OUTPUTS / name
    if not path.is_file():
        return "Output file not found.", 404
    return send_file(path, as_attachment=True, download_name=name)


if __name__ == "__main__":
    print("Face swap app: http://127.0.0.1:7863", flush=True)
    app.run(host="127.0.0.1", port=7863, threaded=True, use_reloader=False)
