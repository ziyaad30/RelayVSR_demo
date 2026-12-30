from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from safetensors import safe_open

RELAYVSR_REPO = Path(r"C:\\Users\\User\\Desktop\\tests\\RelayVSR")
WEIGHTS_DIR = RELAYVSR_REPO / "weights"

CHECKPOINTS = (
    {
        "name": "wan.safetensors",
        "url": "https://huggingface.co/kopper/RelayVSR/resolve/main/wan.safetensors?download=true",
        "format": "refvsr-wan-v1",
    },
    {
        "name": "flash.safetensors",
        "url": "https://huggingface.co/kopper/RelayVSR/resolve/main/flash.safetensors?download=true",
        "format": "refvsr-flash-v1",
    },
)

CHUNK_SIZE = 8 * 1024 * 1024
USER_AGENT = "RelayVSR-demo-checkpoint-downloader/1.0"


def download_checkpoint(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    existing = partial.stat().st_size if partial.exists() else 0

    headers = {"User-Agent": USER_AGENT}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=90)
    except urllib.error.HTTPError as exc:
        if existing and exc.code == 416:
            partial.unlink(missing_ok=True)
            return download_checkpoint(url, destination)
        raise RuntimeError(f"Download failed for {destination.name}: HTTP {exc.code}") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not download {destination.name}: {exc}") from exc

    with response:
        status = getattr(response, "status", response.getcode())
        if existing and status == 206:
            mode = "ab"
            downloaded = existing
            content_range = response.headers.get("Content-Range", "")
            total = int(content_range.rsplit("/", 1)[-1]) if "/" in content_range else 0
        else:
            mode = "wb"
            downloaded = 0
            existing = 0
            length = response.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else 0

        print(f"Downloading {destination.name}" + (f" (resume at {downloaded / 1024**3:.2f} GiB)" if downloaded else ""))
        last_report = -1
        started = time.monotonic()

        with partial.open(mode) as output:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                output.write(chunk)
                downloaded += len(chunk)

                if total:
                    percent = min(100, int(downloaded * 100 / total))
                    if percent != last_report:
                        print(
                            f"  {percent:3d}%  {downloaded / 1024**3:.2f} / "
                            f"{total / 1024**3:.2f} GiB",
                            end="\\r",
                            flush=True,
                        )
                        last_report = percent
                else:
                    print(f"  {downloaded / 1024**3:.2f} GiB downloaded", end="\\r", flush=True)

        print()
        if total and downloaded != total:
            raise RuntimeError(
                f"Incomplete download for {destination.name}: "
                f"received {downloaded} of {total} bytes. Run again to resume."
            )
        if downloaded == 0:
            raise RuntimeError(f"Downloaded file is empty: {destination.name}")

    partial.replace(destination)
    elapsed = max(time.monotonic() - started, 0.001)
    print(f"  Saved: {destination} ({destination.stat().st_size / 1024**3:.2f} GiB, {elapsed:.1f}s)")


def ensure_checkpoint(item: dict) -> Path:
    path = WEIGHTS_DIR / item["name"]
    if path.is_file() and path.stat().st_size > 0:
        print(f"Found: {path.name} ({path.stat().st_size / 1024**3:.2f} GiB)")
        return path

    print(f"Missing checkpoint: {path.name}")
    print("Fetching the official checkpoint from Hugging Face...")
    download_checkpoint(item["url"], path)
    return path


def inspect_checkpoint(path: Path, expected_format: str) -> None:
    print(f"\\nInspecting: {path.name}")
    print(f"Size: {path.stat().st_size / (1024 ** 3):.3f} GiB")

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        actual_format = metadata.get("format")
        if actual_format != expected_format:
            raise RuntimeError(
                f"{path.name}: expected format {expected_format!r}, got {actual_format!r}."
            )
        if "config" not in metadata:
            raise RuntimeError(f"{path.name}: missing config metadata.")

        config = json.loads(metadata["config"])
        keys = list(handle.keys())
        if not keys:
            raise RuntimeError(f"{path.name}: checkpoint contains no tensors.")

        print(f"Format: {actual_format}")
        print(f"Tensor entries: {len(keys):,}")
        print(f"Config: {json.dumps(config, sort_keys=True)}")
        print("PASS: checkpoint header and metadata are valid.")


def main() -> None:
    print("RelayVSR checkpoint download + compatibility audit")
    print("Missing original upstream checkpoints are downloaded automatically.")
    print("Header-only audit: tensor payloads are not loaded into RAM or VRAM.\\n")

    if not RELAYVSR_REPO.is_dir():
        raise FileNotFoundError(
            f"RelayVSR checkout not found: {RELAYVSR_REPO}\\n"
            "Update RELAYVSR_REPO at the top of this script."
        )

    free_gib = shutil.disk_usage(RELAYVSR_REPO).free / 1024**3
    print(f"Free disk space: {free_gib:.2f} GiB")
    missing_bytes = sum(
        10_850_000_000 if item["name"] == "wan.safetensors" else 140_000_000
        for item in CHECKPOINTS
        if not (WEIGHTS_DIR / item["name"]).is_file()
    )
    if free_gib < missing_bytes / 1024**3 + 1:
        raise RuntimeError(
            f"Not enough free disk space for the missing checkpoint(s). "
            f"Approximately {missing_bytes / 1024**3:.2f} GiB plus 1 GiB is required."
        )

    paths = []
    for item in CHECKPOINTS:
        path = ensure_checkpoint(item)
        inspect_checkpoint(path, item["format"])
        paths.append(path)

    print("\\nPASS: both official checkpoint files are present and their headers are valid.")
    print("The model weights were not loaded; this audit does not test inference compatibility.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\\nDownload interrupted. The .part file is retained; run again to resume.")
        sys.exit(130)
