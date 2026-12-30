from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

# Reuse the tested model setup and tiled Real-ESRGAN implementation from the beta
# video runner. This does not start or modify the video application.
import beta_run_video as pipeline

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "image_uploads"
OUTPUT_DIR = ROOT / "image_outputs"
ALLOWED = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

lock = threading.Lock()
job = {
    "id": None, "state": "idle", "message": "Ready when you are.", "input_file": None,
    "progress": 0, "faces": 0, "input_name": None, "output": None,
    "input_width": 0, "input_height": 0, "output_width": 0,
    "output_height": 0, "started": None, "elapsed": None, "error": None,
}
worker_active = False


def update_job(**values):
    with lock:
        job.update(values)


def process_image(input_path: Path, output_path: Path,
                  fidelity: float, face_strength: float,
                  esrgan_strength: float) -> None:
    started = time.perf_counter()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This image app is configured for the NVIDIA GPU.")

    update_job(progress=3, message="Preparing CodeFormer dependencies…")
    pipeline.ensure_dependencies()
    pipeline.ensure_codeformer_source()
    pipeline.configure_imports()
    pipeline.ensure_weights()
    pipeline.ensure_realesrgan_weights()

    from torchvision.transforms.functional import normalize
    from basicsr.archs.codeformer_arch import CodeFormer
    from basicsr.utils import img2tensor, tensor2img
    from facelib.utils.face_restoration_helper import FaceRestoreHelper
    import facelib.utils.face_restoration_helper as face_helper_module

    torch.set_num_threads(pipeline.CPU_THREADS)
    torch.backends.cudnn.benchmark = False

    update_job(progress=12, message="Loading Real-ESRGAN x2plus…")
    realesrgan = pipeline.build_realesrgan(device)

    update_job(progress=30, message="Loading CodeFormer…")
    net = CodeFormer(
        dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
        connect_list=["32", "64", "128", "256"],
    ).to(device)
    checkpoint = torch.load(
        pipeline.CODEFORMER_WEIGHTS, map_location="cpu", weights_only=False
    )
    state = checkpoint.get("params_ema", checkpoint)
    net.load_state_dict(state, strict=True)
    net.eval()
    del checkpoint, state

    # Parsing is unnecessary for this inference path and would load another model.
    face_helper_module.init_parsing_model = lambda *args, **kwargs: None
    face_helper = FaceRestoreHelper(
        upscale_factor=1, face_size=512, crop_ratio=(1, 1),
        det_model=pipeline.DETECTION_MODEL, save_ext="png",
        use_parse=False, device=device,
    )

    raw = np.fromfile(str(input_path), dtype=np.uint8)
    original = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if original is None:
        raise RuntimeError("Could not decode the uploaded image.")
    height, width = original.shape[:2]
    update_job(
        progress=42, message="Upscaling image with Real-ESRGAN…",
        input_width=width, input_height=height,
    )

    enhanced = pipeline.enhance_realesrgan_frame(
        original, realesrgan, device, esrgan_strength, output_scale=2,
        tile=128, tile_pad=10,
    )
    del realesrgan
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    update_job(progress=65, message="Detecting faces…")
    face_helper.clean_all()
    face_helper.read_image(enhanced)
    face_count = face_helper.get_face_landmarks_5(
        only_center_face=False, resize=640, eye_dist_threshold=5
    )

    result = enhanced
    if face_count:
        update_job(progress=72, message=f"Restoring {face_count} face(s) with CodeFormer…")
        face_helper.align_warp_face()
        for index, cropped_face in enumerate(face_helper.cropped_faces):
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
                output = net(face_tensor, w=fidelity, adain=True)[0]
            restored_face = tensor2img(
                output, rgb2bgr=True, min_max=(-1, 1)
            ).astype(np.uint8)
            face_helper.add_restored_face(restored_face, cropped_face)
            del face_tensor, output
            update_job(
                progress=min(90, 72 + int(18 * (index + 1) / max(1, face_count))),
                message=f"CodeFormer restoring face {index + 1}/{face_count}…",
            )

        face_helper.get_inverse_affine(None)
        restored = face_helper.paste_faces_to_input_image()
        if restored is not None:
            if restored.shape[:2] != enhanced.shape[:2]:
                restored = cv2.resize(
                    restored, (enhanced.shape[1], enhanced.shape[0]),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            result = cv2.addWeighted(
                enhanced, 1.0 - face_strength,
                restored, face_strength, 0.0,
            )

    update_job(progress=94, message="Saving enhanced image…", faces=int(face_count))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extension = output_path.suffix.lower()
    ok, encoded = cv2.imencode(extension, result)
    if not ok:
        raise RuntimeError("Could not encode the enhanced image.")
    encoded.tofile(str(output_path))

    elapsed = round(time.perf_counter() - started, 1)
    update_job(
        state="complete", progress=100,
        message="Image enhancement complete.",
        faces=int(face_count), output=output_path.name,
        output_width=int(result.shape[1]), output_height=int(result.shape[0]),
        elapsed=elapsed,
    )


def run_worker(input_path: Path, output_path: Path,
               fidelity: float, face_strength: float,
               esrgan_strength: float) -> None:
    global worker_active
    try:
        process_image(input_path, output_path, fidelity, face_strength, esrgan_strength)
    except Exception as exc:
        update_job(
            state="error", message="Image enhancement failed.",
            error=f"{type(exc).__name__}: {exc}",
            elapsed=round(time.perf_counter() - job["started"], 1)
            if job.get("started") else None,
        )
    finally:
        with lock:
            worker_active = False


@app.get("/")
def index():
    return render_template("image_index.html")


@app.get("/api/status")
def status():
    with lock:
        return jsonify(dict(job))


@app.post("/api/jobs")
def start_job():
    global worker_active
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify(error="Choose an image first."), 400

    filename = secure_filename(upload.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        return jsonify(error="Use PNG, JPG, JPEG, WEBP, BMP, TIF or TIFF."), 400

    try:
        fidelity = float(request.form.get("fidelity", "0.80"))
        face_strength = float(request.form.get("face_strength", "0.65"))
        esrgan_strength = float(request.form.get("esrgan_strength", "0.65"))
    except ValueError:
        return jsonify(error="One or more settings are invalid."), 400

    if not all(0 <= value <= 1 for value in (fidelity, face_strength, esrgan_strength)):
        return jsonify(error="Settings must be between 0 and 1."), 400
    if esrgan_strength <= 0:
        return jsonify(error="Real-ESRGAN blend strength must be greater than 0 for 2× upscaling."), 400

    with lock:
        if worker_active:
            return jsonify(error="An image is already being processed."), 409
        job_id = uuid.uuid4().hex[:12]
        input_path = UPLOAD_DIR / f"{job_id}_{filename}"
        output_path = OUTPUT_DIR / f"{Path(filename).stem}_enhanced_2x_{job_id}.png"
        try:
            upload.save(input_path)
        except Exception as exc:
            return jsonify(error=f"Could not save uploaded image: {exc}"), 500

        worker_active = True
        job.update(
            id=job_id, state="running", message="Starting image enhancement…",
            progress=1, faces=0, input_name=filename, output=None,
            input_width=0, input_height=0, output_width=0, output_height=0,
            started=time.perf_counter(), elapsed=None, error=None, input_file=input_path.name,
        )

    thread = threading.Thread(
        target=run_worker,
        args=(input_path, output_path, fidelity, face_strength, esrgan_strength),
        daemon=True,
    )
    thread.start()
    return jsonify(id=job_id, state="running"), 202


@app.get("/api/input-preview")
def input_preview():
    with lock:
        filename = job.get("input_file")
    if not filename:
        return jsonify(error="The original image is not available."), 404
    path = UPLOAD_DIR / filename
    if not path.is_file():
        return jsonify(error="Original image not found."), 404
    import mimetypes
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return send_file(path, mimetype=mime, as_attachment=False, max_age=0)


@app.get("/api/preview")
def preview():
    with lock:
        filename = job.get("output") if job.get("state") == "complete" else None
    if not filename:
        return jsonify(error="The enhanced image is not ready yet."), 404
    path = OUTPUT_DIR / filename
    if not path.is_file():
        return jsonify(error="Output image not found."), 404
    return send_file(path, mimetype="image/png", as_attachment=False, max_age=0)


@app.get("/api/download")
def download():
    with lock:
        filename = job.get("output") if job.get("state") == "complete" else None
    if not filename:
        return jsonify(error="The enhanced image is not ready yet."), 404
    path = OUTPUT_DIR / filename
    if not path.is_file():
        return jsonify(error="Output image not found."), 404
    return send_file(path, as_attachment=True, download_name=filename)


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Image exceeds the 100 MB upload limit."), 413


if __name__ == "__main__":
    print("CodeFormer + Real-ESRGAN Image App: http://127.0.0.1:7862", flush=True)
    app.run(host="127.0.0.1", port=7862, debug=False, threaded=True)
