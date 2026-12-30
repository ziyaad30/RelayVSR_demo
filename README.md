# CodeFormer Studio — local video face restoration

A Flask web interface for restoring faces in LTX 2.3 talking videos with the official CodeFormer pipeline.

## Start

1. Open app.py in PyCharm and run it with the existing comfyui Python environment.
2. On first launch, app.py installs Flask if it is missing. It does not reinstall or upgrade PyTorch.
3. Open http://127.0.0.1:7860 in your browser.
4. Upload a video, adjust fidelity/blend, and start restoration.

HTML is in templates/index.html. CSS and browser JavaScript are in static/css/style.css and static/js/app.js.

## Processing

- Uses CodeFormer FP32 and RetinaFace Mobile; no GFPGAN, Real-ESRGAN or background upscaler.
- Keeps input frame dimensions and remuxes the original audio track.
- The frame limit selector supports short samples or the full video.
- Progress, frame count, face count and recent runner output appear in the UI.
- Only one restoration job runs at a time.
- Uploaded and generated videos are stored locally in uploads/ and outputs/.

The Flask server binds to localhost only. Do not expose it directly to an untrusted network.
