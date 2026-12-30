from __future__ import annotations
import importlib.util, os, re, subprocess, sys, threading, time, uuid
from pathlib import Path

if importlib.util.find_spec('flask') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', 'Flask>=3.0,<4'])

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "beta_run_video.py"
UPLOAD_DIR, OUTPUT_DIR = ROOT / "uploads", ROOT / "outputs"
ALLOWED = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
lock = threading.Lock()
job = {"id": None, "state": "idle", "message": "Ready when you are.", "progress": 0,
       "current": 0, "total": 0, "faces": 0, "no_face": 0, "started": None,
       "elapsed": None, "output": None, "logs": [], "error": None}
process_ref = None

def add_log(line):
    line = line.strip()
    if not line: return
    with lock:
        job["logs"] = (job["logs"] + [line[-260:]])[-45:]
        if "Loading CodeFormer" in line: job["message"] = "Loading Real-ESRGAN and CodeFormer…"
        elif "Downloading" in line: job["message"] = line[:110]
        elif "Restoring the original audio" in line: job["message"] = "Restoring original audio…"
        elif "PASS: saved video" in line: job["message"] = "Video restoration complete."

def parse_progress(line):
    match = re.search(r"(\d+)\s*/\s*(\d+)", line)
    if not match: return
    current, total = int(match.group(1)), int(match.group(2))
    if total <= 0: return
    with lock:
        job.update(current=current, total=total, progress=min(99, int(current * 100 / total)),
                   message="Enhancing frames and restoring faces…")
        face = re.search(r"faces[=:]\s*(\d+)", line, re.I)
        no_face = re.search(r"no_face[=:]\s*(\d+)", line, re.I)
        if face: job["faces"] = int(face.group(1))
        if no_face: job["no_face"] = int(no_face.group(1))

def consume_output(proc, output_path):
    global process_ref
    pending = ""
    try:
        while True:
            char = proc.stdout.read(1)
            if not char: break
            if char in "\r\n":
                if pending:
                    parse_progress(pending); add_log(pending); pending = ""
            else:
                pending += char
                if len(pending) > 1200: pending = pending[-1200:]
        if pending: parse_progress(pending); add_log(pending)
        code = proc.wait()
        with lock:
            if code == 0 and output_path.is_file():
                job.update(state="complete", progress=100, message="Your restored video is ready.", output=output_path.name)
            else:
                job.update(state="error", message="Restoration stopped with an error.", error="Runner exited with code " + str(code) + ".")
            if job["started"] is not None: job["elapsed"] = round(time.time() - job["started"], 1)
    except Exception as exc:
        with lock: job.update(state="error", message="Could not read the restoration process.", error=str(exc))
    finally:
        process_ref = None

@app.get("/")
def index():
    return render_template("beta_index.html")

@app.get("/api/status")
def status():
    with lock: snapshot = dict(job); snapshot["logs"] = list(job["logs"])
    return jsonify(snapshot)

@app.post("/api/jobs")
def start_job():
    global process_ref
    if "video" not in request.files or not request.files["video"].filename:
        return jsonify(error="Choose a video file first."), 400
    upload = request.files["video"]
    filename = secure_filename(upload.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        return jsonify(error="Unsupported format. Use MP4, MOV, MKV, WEBM or AVI."), 400
    try:
        frames = int(request.form.get("max_frames", "0"))
        if frames > 1000000: return jsonify(error='Frame limit must be 1,000,000 or less.'), 400
        fidelity = float(request.form.get("fidelity", "0.80"))
        strength = float(request.form.get("strength", "0.65"))
        background_strength = float(request.form.get("background_strength", "0.35"))
        output_resolution = request.form.get("output_resolution", "original")
        if output_resolution not in {"original", "2x"}:
            return jsonify(error="Choose either original resolution or 2× upscale."), 400
        background_enhance = request.form.get("background_enhance") == "1" or output_resolution == "2x"
    except ValueError:
        return jsonify(error="One or more settings are invalid."), 400
    if frames < 0 or not 0 <= fidelity <= 1 or not 0 <= strength <= 1 or not 0 <= background_strength <= 1:
        return jsonify(error="Settings are outside their valid ranges."), 400
    with lock:
        if job["state"] == "running": return jsonify(error="A restoration job is already running."), 409
        job_id = uuid.uuid4().hex[:10]
        input_path = UPLOAD_DIR / (job_id + "_" + filename)
        output_path = OUTPUT_DIR / (Path(filename).stem + "_restored_" + job_id + ".mp4")
        try:
            upload.save(input_path)
            env = os.environ.copy()
            env.update(CODEFORMER_INPUT=str(input_path), CODEFORMER_OUTPUT=str(output_path),
                       CODEFORMER_MAX_FRAMES=str(frames), CODEFORMER_FIDELITY=str(fidelity),
                       CODEFORMER_STRENGTH=str(strength),
                       CODEFORMER_BG_ENHANCE=("1" if background_enhance else "0"),
                       CODEFORMER_BG_STRENGTH=str(background_strength),
                       CODEFORMER_OUTPUT_SCALE=("2" if output_resolution == "2x" else "1"))
            proc = subprocess.Popen([sys.executable, str(RUNNER)], cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                encoding="utf-8", errors="replace")
        except Exception as exc:
            input_path.unlink(missing_ok=True)
            return jsonify(error="Could not start beta restoration: " + str(exc)), 500
        job.update(id=job_id, state="running", message="Starting Real-ESRGAN + CodeFormer…", progress=0,
                   current=0, total=0, faces=0, no_face=0, started=time.time(),
                   elapsed=None, output=None, logs=[], error=None)
        process_ref = proc
        threading.Thread(target=consume_output, args=(proc, output_path), daemon=True).start()
    return jsonify(id=job_id, state="running"), 202

@app.get("/api/preview")
def preview():
    with lock:
        filename, ready = job.get("output"), job.get("state") == "complete"
    if not ready or not filename:
        return jsonify(error="The restored video is not ready yet."), 404
    path = OUTPUT_DIR / filename
    if not path.is_file():
        return jsonify(error="Output file not found."), 404
    # conditional=True enables HTTP byte-range requests for seeking in the player.
    return send_file(path, mimetype="video/mp4", as_attachment=False,
                     conditional=True, etag=True, max_age=0)

@app.get("/api/download")
def download():
    with lock:
        filename, ready = job.get("output"), job.get("state") == "complete"
    if not ready or not filename: return jsonify(error="The restored video is not ready yet."), 404
    path = OUTPUT_DIR / filename
    if not path.is_file(): return jsonify(error="Output file not found."), 404
    return send_file(path, as_attachment=True, download_name=filename)

@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Upload exceeds the configured 4 GB limit."), 413

if __name__ == "__main__":
    print("CodeFormer + Real-ESRGAN Beta: http://127.0.0.1:7861", flush=True)
    app.run(host="127.0.0.1", port=7861, debug=False, threaded=True)
