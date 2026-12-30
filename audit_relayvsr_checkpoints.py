from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from safetensors import safe_open

RELAYVSR_REPO = Path(r"C:\Users\User\Desktop\tests\RelayVSR")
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

CHUNK_SIZE = 4 * 1024 * 1024
REPORT_INTERVAL = 0.5
USER_AGENT = "RelayVSR-demo-checkpoint-downloader/1.1"


def format_bytes(value: int) -> str:
    return f"{value / (1024 ** 3):.2f} GiB"


def download_checkpoint(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    existing = partial.stat().st_size if partial.exists() else 0

    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    print(f"\nDownloading {destination.name}", flush=True)
    if existing:
        print(f"  Existing partial file: {format_bytes(existing)}; requesting resume...", flush=True)
    else:
        print("  Connecting to Hugging Face...", flush=True)

    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as exc:
        if existing and exc.code == 416:
            print("  Server rejected the resume range; restarting this file.", flush=True)
            partial.unlink(missing_ok=True)
            return download_checkpoint(url, destination)
        raise RuntimeError(f"HTTP {exc.code} while downloading {destination.name}: {exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not connect to Hugging Face for {destination.name}: {exc}") from exc

    with response:
        status = getattr(response, "status", response.getcode())
        content_range = response.headers.get("Content-Range", "")

        if existing and status == 206:
            try:
                range_start = int(content_range.split(" ", 1)[1].split("-", 1)[0])
            except (IndexError, ValueError):
                raise RuntimeError(
                    f"{destination.name}: server returned an invalid Content-Range "
                    f"while resuming: {content_range!r}"
                )
            if range_start != existing:
                raise RuntimeError(
                    f"{destination.name}: resume offset mismatch "
                    f"(requested {existing}, server started at {range_start})."
                )
            mode = "ab"
            downloaded = existing
            total = int(content_range.rsplit("/", 1)[-1])
        else:
            if existing:
                print("  Server does not support this resume response; restarting from byte zero.", flush=True)
            mode = "wb"
            downloaded = 0
            length = response.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else 0

        started = time.monotonic()
        last_report = started
        last_report_bytes = downloaded
        last_percent = -1

        with partial.open(mode) as output:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break

                output.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()

                if now - last_report >= REPORT_INTERVAL:
                    elapsed = max(now - started, 0.001)
                    speed = (downloaded - (existing if mode == "ab" else 0)) / elapsed
                    if total:
                        percent = downloaded * 100 / total
                        eta = (total - downloaded) / speed if speed > 0 else 0
                        line = (
                            f"  {percent:5.1f}% | {format_bytes(downloaded)} / "
                            f"{format_bytes(total)} | {speed / 1024**2:.1f} MiB/s | "
                            f"ETA {int(eta // 60):02d}:{int(eta % 60):02d}"
                        )
                        last_percent = int(percent)
                    else:
                        line = f"  {format_bytes(downloaded)} downloaded | {speed / 1024**2:.1f} MiB/s"
                    sys.stdout.write("\r" + line.ljust(100))
                    sys.stdout.flush()
                    last_report = now
                    last_report_bytes = downloaded

        sys.stdout.write("\n")
        sys.stdout.flush()

        if total and downloaded != total:
            raise RuntimeError(
                f"Incomplete {destination.name}: received {downloaded} of {total} bytes. "
                f"The partial file was kept; run again to resume."
            )
        if downloaded == 0:
            raise RuntimeError(f"Downloaded file is empty: {destination.name}")

    partial.replace(destination)
    print(f"  Complete: {destination} ({format_bytes(destination.stat().st_size)})", flush=True)


def ensure_checkpoint(item: dict) -> Path:
    path = WEIGHTS_DIR / item["name"]
    if path.is_file() and path.stat().st_size > 0:
        print(f"Found existing checkpoint: {path.name} ({format_bytes(path.stat().st_size)})", flush=True)
        return path

    download_checkpoint(item["url"], path)
    return path


def inspect_checkpoint(path: Path, expected_format: str) -> None:
    print(f"\nInspecting: {path.name}", flush=True)
    print(f"Size: {format_bytes(path.stat().st_size)}", flush=True)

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
    print("Missing official checkpoints download automatically.")
    print("Only safetensors headers are inspected; tensor payloads are not loaded.")

    if not RELAYVSR_REPO.is_dir():
        raise FileNotFoundError(f"RelayVSR checkout not found: {RELAYVSR_REPO}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(RELAYVSR_REPO).free / 1024**3
    print(f"Free disk space: {free_gib:.2f} GiB")

    required_gib = sum(
        9.38 if item["name"] == "wan.safetensors" else 0.13
        for item in CHECKPOINTS
        if not (WEIGHTS_DIR / item["name"]).is_file()
    )
    if free_gib < required_gib + 1:
        raise RuntimeError(
            f"Insufficient disk space: need approximately {required_gib + 1:.2f} GiB, "
            f"have {free_gib:.2f} GiB."
        )

    for item in CHECKPOINTS:
        path = ensure_checkpoint(item)
        inspect_checkpoint(path, item["format"])

    print("\nPASS: both official checkpoint files are present and their headers are valid.")
    print("This audit does not load the models or test inference.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Any .part file is kept so the next run can resume.")
        sys.exit(130)
