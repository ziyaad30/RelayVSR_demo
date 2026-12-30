from __future__ import annotations

import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

from safetensors import safe_open
from tqdm import tqdm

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

CHUNK_SIZE = 4 * 1024 * 1024
USER_AGENT = "RelayVSR-demo-checkpoint-downloader/1.2"


def format_bytes(value: int) -> str:
    return f"{value / (1024 ** 3):.2f} GiB"


def download_checkpoint(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    existing = partial.stat().st_size if partial.exists() else 0

    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Encoding": "identity",
    }
    if existing:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    print(f"\\nDownloading {destination.name}", flush=True)
    if existing:
        print(f"Resuming from {format_bytes(existing)}...", flush=True)

    try:
        response = urllib.request.urlopen(request, timeout=90)
    except urllib.error.HTTPError as exc:
        if existing and exc.code == 416:
            print("Resume offset was rejected; restarting this checkpoint.", flush=True)
            partial.unlink(missing_ok=True)
            return download_checkpoint(url, destination)
        raise RuntimeError(
            f"HTTP {exc.code} while downloading {destination.name}: {exc.reason}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Could not connect to Hugging Face for {destination.name}: {exc}"
        ) from exc

    with response:
        status = getattr(response, "status", response.getcode())
        content_range = response.headers.get("Content-Range", "")

        if existing and status == 206:
            try:
                range_spec = content_range.split(" ", 1)[1]
                range_start, range_end = range_spec.split("/", 1)[0].split("-", 1)
                range_start = int(range_start)
                range_end = int(range_end)
                total = int(range_spec.rsplit("/", 1)[1])
            except (IndexError, ValueError):
                raise RuntimeError(
                    f"Invalid Content-Range while resuming {destination.name}: "
                    f"{content_range!r}"
                )
            if range_start != existing:
                raise RuntimeError(
                    f"Resume offset mismatch for {destination.name}: "
                    f"requested {existing}, server started at {range_start}."
                )
            if range_end >= total or range_end < range_start:
                raise RuntimeError(f"Invalid byte range returned for {destination.name}.")
            mode = "ab"
            initial = existing
        else:
            if existing:
                print("Server restarted the response; downloading from byte zero.", flush=True)
            mode = "wb"
            initial = 0
            length = response.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else None

        with partial.open(mode) as output:
            with tqdm(
                total=total,
                initial=initial,
                desc=destination.name,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                dynamic_ncols=True,
                smoothing=0.08,
                mininterval=0.2,
                file=sys.stdout,
            ) as progress:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    output.write(chunk)
                    progress.update(len(chunk))

        downloaded = partial.stat().st_size
        if total is not None and downloaded != total:
            raise RuntimeError(
                f"Incomplete {destination.name}: received {downloaded} of {total} bytes. "
                "The .part file was kept; run again to resume."
            )
        if downloaded == 0:
            raise RuntimeError(f"Downloaded file is empty: {destination.name}")

    partial.replace(destination)
    print(f"Complete: {destination.name} ({format_bytes(destination.stat().st_size)})", flush=True)


def ensure_checkpoint(item: dict) -> Path:
    path = WEIGHTS_DIR / item["name"]
    if path.is_file() and path.stat().st_size > 0:
        print(f"Found: {path.name} ({format_bytes(path.stat().st_size)})", flush=True)
        return path

    download_checkpoint(item["url"], path)
    return path


def inspect_checkpoint(path: Path, expected_format: str) -> None:
    print(f"\\nInspecting: {path.name}", flush=True)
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

    print("\\nPASS: both official checkpoint files are present and their headers are valid.")
    print("This audit does not load the models or test inference.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\\nInterrupted. Any .part file is kept so the next run can resume.")
        sys.exit(130)
