from __future__ import annotations

import json
import shutil
import sys
import time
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
MAX_DOWNLOAD_ATTEMPTS = 20
RETRY_DELAY_SECONDS = 3
USER_AGENT = "RelayVSR-demo-checkpoint-downloader/2.0"


def format_bytes(value: int) -> str:
    return f"{value / (1024 ** 3):.2f} GiB"


def parse_content_range(value: str) -> tuple[int, int, int]:
    try:
        unit, spec = value.strip().split(" ", 1)
        byte_range, total_text = spec.split("/", 1)
        start_text, end_text = byte_range.split("-", 1)
        if unit.lower() != "bytes" or total_text == "*":
            raise ValueError
        start, end, total = int(start_text), int(end_text), int(total_text)
        if start < 0 or end < start or total <= end:
            raise ValueError
        return start, end, total
    except (ValueError, TypeError):
        raise RuntimeError(f"Invalid Content-Range header: {value!r}") from None


def download_checkpoint(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    expected_total: int | None = None

    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
        existing = partial.stat().st_size if partial.exists() else 0
        headers = {
            "User-Agent": USER_AGENT,
            "Accept-Encoding": "identity",
            "Cache-Control": "no-cache",
        }
        if existing:
            headers["Range"] = f"bytes={existing}-"

        request = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=90)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing:
                content_range = exc.headers.get("Content-Range", "")
                if content_range.startswith("bytes */"):
                    server_total = int(content_range.rsplit("/", 1)[1])
                    if existing == server_total:
                        partial.replace(destination)
                        print(f"Complete: {destination.name} ({format_bytes(server_total)})")
                        return
                raise RuntimeError(
                    f"Server rejected resume at byte {existing}; "
                    f"Content-Range={content_range!r}"
                ) from exc
            if attempt == MAX_DOWNLOAD_ATTEMPTS:
                raise RuntimeError(
                    f"HTTP {exc.code} downloading {destination.name}: {exc.reason}"
                ) from exc
            print(f"HTTP {exc.code}; retrying in {RETRY_DELAY_SECONDS}s "
                  f"({attempt}/{MAX_DOWNLOAD_ATTEMPTS})...", flush=True)
            time.sleep(RETRY_DELAY_SECONDS)
            continue
        except Exception as exc:
            if attempt == MAX_DOWNLOAD_ATTEMPTS:
                raise RuntimeError(
                    f"Could not connect to Hugging Face for {destination.name}: {exc}"
                ) from exc
            print(f"Connection interrupted ({exc}); retrying in "
                  f"{RETRY_DELAY_SECONDS}s ({attempt}/{MAX_DOWNLOAD_ATTEMPTS})...",
                  flush=True)
            time.sleep(RETRY_DELAY_SECONDS)
            continue

        try:
            with response:
                status = getattr(response, "status", response.getcode())
                if status == 206:
                    start, end, total = parse_content_range(
                        response.headers.get("Content-Range", "")
                    )
                    if start != existing:
                        raise RuntimeError(
                            f"Resume offset mismatch: requested {existing}, "
                            f"server started at {start}."
                        )
                    if expected_total is not None and total != expected_total:
                        raise RuntimeError(
                            f"File size changed during download: "
                            f"{expected_total} -> {total} bytes."
                        )
                    expected_total = total
                    mode = "ab"
                    initial = existing
                    expected_response_bytes = end - start + 1
                elif status == 200:
                    # The server ignored Range. Restart cleanly rather than append
                    # a complete response to a partial file.
                    total_header = response.headers.get("Content-Length")
                    if not total_header or not total_header.isdigit():
                        raise RuntimeError("Server omitted a valid Content-Length.")
                    total = int(total_header)
                    if expected_total is not None and total != expected_total:
                        raise RuntimeError(
                            f"File size changed during download: "
                            f"{expected_total} -> {total} bytes."
                        )
                    expected_total = total
                    mode = "wb"
                    initial = 0
                    expected_response_bytes = total
                else:
                    raise RuntimeError(f"Unexpected HTTP status {status}.")

                if expected_total <= 0:
                    raise RuntimeError("Server reported an invalid file size.")

                received_this_attempt = 0
                with partial.open(mode) as output, tqdm(
                    total=expected_total,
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
                        received_this_attempt += len(chunk)
                        progress.update(len(chunk))
                    output.flush()

                actual_size = partial.stat().st_size
                if actual_size == expected_total:
                    partial.replace(destination)
                    print(
                        f"Complete: {destination.name} "
                        f"({format_bytes(actual_size)})",
                        flush=True,
                    )
                    return

                if actual_size > expected_total:
                    raise RuntimeError(
                        f"Download exceeded expected size: "
                        f"{actual_size} > {expected_total} bytes."
                    )

                missing = expected_total - actual_size
                print(
                    f"Connection ended early: {format_bytes(actual_size)} of "
                    f"{format_bytes(expected_total)}; {format_bytes(missing)} "
                    f"remaining. Resuming automatically "
                    f"({attempt}/{MAX_DOWNLOAD_ATTEMPTS})...",
                    flush=True,
                )
        except Exception as exc:
            if isinstance(exc, RuntimeError) and (
                "Resume offset mismatch" in str(exc)
                or "File size changed" in str(exc)
                or "Invalid Content-Range" in str(exc)
                or "exceeded expected size" in str(exc)
            ):
                raise
            if attempt == MAX_DOWNLOAD_ATTEMPTS:
                raise RuntimeError(
                    f"Download failed after {MAX_DOWNLOAD_ATTEMPTS} attempts: {exc}. "
                    f"Partial data remains at {partial}."
                ) from exc
            print(
                f"Download connection failed ({exc}); retrying automatically "
                f"({attempt}/{MAX_DOWNLOAD_ATTEMPTS})...",
                flush=True,
            )

        if attempt < MAX_DOWNLOAD_ATTEMPTS:
            time.sleep(RETRY_DELAY_SECONDS)

    current = partial.stat().st_size if partial.exists() else 0
    raise RuntimeError(
        f"Could not finish {destination.name} after {MAX_DOWNLOAD_ATTEMPTS} "
        f"attempts. Kept {format_bytes(current)} in {partial}; run again to resume."
    )


def ensure_checkpoint(item: dict) -> Path:
    path = WEIGHTS_DIR / item["name"]
    if path.is_file() and path.stat().st_size > 0:
        print(f"Found: {path.name} ({format_bytes(path.stat().st_size)})", flush=True)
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
    print("Interrupted transfers resume automatically using .part files.")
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
