# NOTES

## Project
Build a Windows-compatible RelayVSR demo targeting the user's NVIDIA GeForce GTX 1650 (4 GB VRAM), 16 GB system RAM, and existing Windows/Python environment.

Working repository: https://github.com/ziyaad30/RelayVSR_demo
Default branch: main

## Goal
Run genuine video super-resolution/restoration with temporal consistency. The result must improve visual detail, not merely resize frames.

## Model architecture
Keep both RelayVSR components:
- **Wan reference generator** — generates sparse high-quality reference frames.
- **Flash video restoration network** — uses those references to reconstruct and restore intermediate frames.

Flash is required for the intended RelayVSR pipeline; do not silently replace it with a basic resize or frame interpolation-only path.

## Hardware constraints
- GPU: NVIDIA GeForce GTX 1650, 4 GB VRAM (Turing / SM75).
- System RAM: 16 GB.
- OS: Windows 11.
- Existing environment previously reported: Python 3.12.16, PyTorch 2.6.0+cu124, CUDA 12.4.

The upstream project targets a newer PyTorch/CUDA stack and Linux. Windows compatibility and dependency compatibility must be verified rather than assumed.

The Wan weights are approximately 10.1 GB, while Flash weights are approximately 128 MB. Full GPU residency is impossible on a 4 GB card. Investigate CPU/model-block offload, FP16 compatibility, reduced windows, attention/KV-cache memory, and spatial tiling. System RAM is also limited, so measure actual memory use.

## Progress

### 2026-12-30 — Initial setup
- Confirmed repository access and push permission.
- Confirmed repository was empty apart from a placeholder README.
- Added `RULES.md` with the required test-and-continue rule.
- Added this `NOTES.md` project log.
- Confirmed Flash remains part of the intended architecture.
- No model inference has been run yet.

## Test log
Record each test with:
- Test name and purpose.
- Exact command/configuration.
- Pass/fail result.
- Relevant concise error or measured VRAM/RAM usage.
- Next action.

Only mark a test as passed when the user reports success or a verifiable test result confirms it.
