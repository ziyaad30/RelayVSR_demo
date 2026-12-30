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
- Existing environment: Python 3.12.16, PyTorch 2.6.0+cu124, CUDA 12.4.
- Preflight result (2026-12-30): CUDA available; GPU free VRAM 3,297 / 4,096 MB; available system RAM only 2.1 GB at test time.
- Preflight packages: safetensors, einops, av, PIL and numpy available; diffusers and accelerate missing; Triton missing.

The upstream project targets PyTorch >=2.10,<2.11 and its uv environment is Linux-only. Do not assume the user's PyTorch 2.6 Windows environment is compatible. Do not upgrade the existing ComfyUI environment blindly.

The Wan weights are approximately 10.1 GB, while Flash weights are approximately 128 MB. Full GPU residency is impossible on a 4 GB card. Investigate CPU/model-block offload, FP16 compatibility, reduced windows, attention/KV-cache memory, and spatial tiling. System RAM is also limited, so measure actual memory use.

## Triton decision
- User explicitly wants to avoid Triton during initial implementation/testing because it caused issues previously.
- Do not install or import Triton in the initial Windows path.
- Upstream Flash local attention supports a portable PyTorch SDPA backend; select it explicitly rather than allowing the CUDA auto path to import Triton.
- Upstream Wan spatial attention imports Triton unconditionally and its CUDA implementation is Triton-only. A genuine non-Triton PyTorch attention replacement is required before the upstream Wan model can run in this environment.
- Revisit Triton only after the complete non-Triton pipeline has been implemented and tested, if still necessary.

## Progress

### 2026-12-30 — Initial setup
- Confirmed repository access and push permission.
- Confirmed repository was empty apart from a placeholder README.
- Added RULES.md with the required test-and-continue rule.
- Added this NOTES.md project log.
- Confirmed Flash remains part of the intended architecture.
- No model inference has been run yet.

### 2026-12-30 — Preflight and upstream compatibility review
- User ran `preflight.py` successfully.
- Confirmed Windows 11, Python 3.12.16, PyTorch 2.6.0+cu124, CUDA 12.4, GTX 1650 SM75.
- Available system RAM was only 2.1 GB; do not begin large checkpoint loading until memory headroom is improved.
- Confirmed upstream requires PyTorch >=2.10,<2.11 and declares a Linux-only uv environment.
- Confirmed Wan spatial attention imports Triton directly; Flash local attention has an SDPA fallback.
- Decision: first implementation must remove Triton from the Windows path and use a PyTorch Wan attention fallback. Triton remains deferred.
- No model weights have been loaded and no inference has been attempted.
- User ran `backend_probe.py`: all 5/5 CUDA tests passed (FP16 matmul, Conv2d, Conv3d, SDPA and RMSNorm); 3,261 MB VRAM free after probe.
- Added `wan_sdpa.py`, a chunked PyTorch SDPA replacement for Wan's shifted local spatial/causal temporal attention, without Triton imports.
- Added `wan_sdpa_probe.py` to compare the replacement numerically against a straightforward reference implementation. Awaiting user test.

## Test log
Record each test with:
- Test name and purpose.
- Exact command/configuration.
- Pass/fail result.
- Relevant concise error or measured VRAM/RAM usage.
- Next action.

Only mark a test as passed when the user reports success or a verifiable test result confirms it.


### 2026-12-30 — Low-memory strategy and Comfy-Org checkpoint review
- Reviewed the user's measured low-VRAM work in `ziyaad30/lite_video/dev_notes.md`. Adopt the independently implemented Windows working-set policy for long block traversals: call `psapi.EmptyWorkingSet` and `gc.collect()` every 7 completed blocks, plus unconditionally at the final block boundary. This reclaims reclaimable resident pages; it does not guarantee committed host memory is released. Keep CUDA cache cleanup at stage boundaries, not every block. Retain readers/indexes across the run.
- The user's earlier corrected 48-block diagnostic passed: 48/48 blocks staged/released, peak allocated CUDA 1,546,783,744 bytes, minimum free VRAM 1,909,194,752 bytes, with seven working-set trims. This proves the block weight staging/release lifecycle in that separate project, not RelayVSR forward execution.
- Reviewed `Comfy-Org/RelayVSR`: it is a ComfyUI repack, not simply a smaller copy of `kopper/RelayVSR/wan.safetensors`. It offers `relayvsr_x4_int8_convrot.safetensors` and `relayvsr_x2_lightx2v_int8_convrot.safetensors`, paired with separate FP32 Flash VAE files. The published x2 diffusion file is about 5.16 GB; its paired VAE is about 121.8 MB. The x2 model is identified as a LightX2V variant. The original kopper checkpoint remains 10.1 GB Wan plus 128 MB Flash.
- Important compatibility caveat: Comfy's INT8-ConvRot files are ComfyUI-specific quantized checkpoints, not drop-in replacements for the upstream `wan.safetensors` loader. Their smaller disk size does not prove smaller execution RAM/VRAM. Kernel/backend and GTX 1650 (SM75) compatibility must be established before considering them; do not assume native ComfyUI INT8 kernels or Triton are available in this Windows environment.
- Fixed `wan_sdpa_probe.py` reference output layout: removed an erroneous final transpose. Awaiting user rerun; no pass claimed.


### 2026-12-30 — SDPA correctness and integration installer
- User confirmed `wan_sdpa_probe.py` passes on CUDA FP16: full-sequence and streaming paths both match the explicit reference (maximum absolute error 0.000977); the upstream `SpatialAttentionSpec.mask_mod()` interface check also passes.
- Added `apply_wan_sdpa_patch.py`. It applies the tested SDPA implementation to a clean upstream RelayVSR checkout, updates the Wan backend selector to accept `sdpa`, routes both full-sequence local-window inference and streaming local-window inference through the tested implementation, removes FlexAttention imports/dispatcher helpers from the patched transformer path, and writes original-file backups.
- The installer refuses unknown source layouts and parses both transformed Python files before writing. The actual upstream model import/inference has not yet been tested; that is the next user-side validation after applying the patch.
- SDPA mode is inference-only and requires a local spatial window plus `torch.inference_mode()`. The normal Flex backend is not used by this patched path.

### 2026-12-30 — User applied Wan SDPA patch; verification script added
- User successfully ran `apply_wan_sdpa_patch.py` against the upstream checkout at `C:\\Users\\User\\Desktop\\tests\\RelayVSR`; installer reported `PASS: SDPA patch applied` and created `.pre_sdpa` backups.
- Added `verify_wan_sdpa_patch.py` to run the next lightweight validation entirely from Python: syntax checks, absence of FlexAttention/Triton imports, SDPA route checks, direct import of the patched spatial-attention module, and a small real SDPA forward pass. It does not load model weights or require diffusers/accelerate.
- Not yet run by the user. No full Wan transformer import or model inference pass is claimed.

### 2026-12-30 — Extended Wan streaming validation
- User ran `verify_wan_streaming_rollover.py`: 5 sequential frames passed; 32 cached tokens retained for the 2-frame window.
- User ran `verify_wan_streaming_stress.py`: 32 sequential frames passed; 28 cache rollovers; exactly 64/64 tokens retained; outputs and cached K/V remained finite; cache stayed bounded; peak allocated VRAM 9.4 MiB.
- These results validate the synthetic tiny Wan streaming path, not full checkpoint inference.
- Added `verify_flash_streaming_sdpa.py` to validate the separate Flash restoration network's endpoint conditioning, SDPA local attention, multi-frame decode, and bounded per-layer video KV cache. Awaiting user run.

### 2026-12-30 — Flash SDPA streaming validation
- User ran `verify_flash_streaming_sdpa.py`: six consecutive frames passed with endpoint conditioning and SDPA local attention across two layers; 64×64 output frames; each layer retained 32 tokens (two frames × 4×4 latent grid); peak allocated VRAM 9.8 MiB.
- Corrected the cache test to count spatial tokens rather than treating the cache sequence dimension as a frame count.
- Added `verify_flash_streaming_stress.py`: 32-frame Flash streaming stress test with two-frame KV window, per-frame finite-output/cache checks, bounded cache assertions, and final exact token count. Awaiting user run.
- These are tiny synthetic-network tests; they do not establish full-checkpoint memory feasibility or visual restoration quality.

### 2026-12-30 — Flash stress-test accounting and checkpoint audit
- User ran the original 32-frame Flash stress test successfully: output shape 64×64, finite outputs and caches, bounded 32-token cache, peak allocated VRAM 9.7 MiB.
- Corrected the rollover metric: the implementation trims the previous cache before appending the current frame, so cache length remains at the fixed limit after it fills. The revised test checks the exact expected token count after every frame and counts rollover frames after the window fills.
- Added `audit_relayvsr_checkpoints.py`. It reads only safetensors headers and JSON metadata for Wan and Flash; it does not materialize tensor payloads or load model weights. It validates the expected RelayVSR checkpoint formats and Flash endpoint/temporal/upscale settings.
- Upstream `load_checkpoints()` currently uses `load_file(..., device="cpu")` for both complete checkpoints before moving both models to CUDA. That is not an acceptable assumption for this 16 GB RAM / 4 GB VRAM target; checkpoint header audit comes first, followed by a deliberate low-memory loading design.

### 2026-12-30 — Full checkpoint structure validation and repository cleanup
- User ran `verify_checkpoint_model_structure.py` successfully on PyTorch 2.6.0+cu124 / Diffusers 0.37.1.
- Wan: all 834 checkpoint tensor keys and shapes match; 5,033,156,288 parameters.
- Flash: all 200 checkpoint tensor keys and shapes match; 31,934,208 parameters.
- Both models were instantiated on the meta device; no checkpoint tensor payloads were loaded.
- Moved all diagnostic/probe scripts into `tests/\`. Root is reserved for operational entry points, reusable implementation modules, and project documentation. Checkpoint downloader/auditor and SDPA patch installer remain at root because they are actual project utilities.
- Next engineering task: implement the real low-memory checkpoint loader/weight streaming path. Do not add another standalone test script unless it directly validates a concrete implementation milestone. Keep test scripts under `tests/\`.
- Important: matching tensor names/shapes is not a full load test. Wan's checkpoint metadata selects Triton by default; the loader must explicitly override it to SDPA. Flash's backend must likewise be set to SDPA. Full inference memory feasibility remains unproven.

### 2026-12-30 — First real-checkpoint block staging implementation
- Added root module `checkpoint_streaming.py`: reads only the tensors belonging to one named module from a safetensors handle, transfers them to the requested device/dtype, assigns them into a meta-initialized module, and can release that module back to meta after use.
- Added `tests/verify_block_weight_streaming.py`: constructs Wan and Flash skeletons on meta, stages Wan block 0 and Flash block 0 from the actual downloaded checkpoint files onto CUDA FP16, verifies the parameters reside on CUDA, releases them back to meta, and reports per-block/peak CUDA memory.
- This is the next real-weight milestone. It does not yet perform a transformer forward pass or prove the full pipeline fits; successful execution will validate the storage/staging mechanism before integrating staging into the 30-block Wan forward loop and Flash execution.

### 2026-12-30 — Automatic Wan block staging hooks
- User successfully ran `tests/verify_block_weight_streaming.py` against the real downloaded checkpoints on GTX 1650.
- Actual checkpoint staging results: Wan block 0 = 312.2 MiB; Flash block 0 = 5.6 MiB. Both were loaded to CUDA FP16, verified, and released back to meta. Peak allocations matched those sizes.
- Added `wan_block_streaming.py`. `WanBlockStreamer` installs pre/post-forward hooks on every Wan transformer block. Each block's tensors are loaded from the open safetensors checkpoint immediately before its forward call and released back to meta immediately after. The hooks also cover the model's streaming precompute and normal block loops because both call the same ModuleList.
- Added `streaming_checkpoints.py`: constructs both models on meta, loads only non-block weights to CUDA FP16, leaves Wan and Flash transformer blocks on meta, and attaches forward hooks that stage/release one real checkpoint block per call. This is a checkpoint-residency loader milestone; no full forward pass has been run yet. Next validation: run `tests/verify_streaming_checkpoint_loader.py`.


### 2026-12-30 — Full checkpoint-backed forward validation script
- Added `tests/verify_streaming_checkpoint_forward.py`. It loads the actual Wan and Flash checkpoint non-block weights, runs Wan's real 30-block streaming conditioning precompute and one generated latent frame, primes Flash endpoint conditioning using that latent, then runs one real Flash restoration frame.
- Every transformer block is staged from the real safetensors checkpoint by its forward hook and returned to meta after execution. The script checks latent/output shapes, finite values, and that all transformer blocks are released after each stage.
- This is the first real model-forward milestone. It is a small 16×16 input smoke test, not a claim of practical full-resolution speed or video quality.


### 2026-12-30 — Real checkpoint-backed Wan + Flash forward passed
- User ran `tests/verify_streaming_checkpoint_forward.py` successfully using the original Wan and Flash safetensors checkpoints.
- Wan: all 30 real transformer blocks streamed through static conditioning and one generated latent frame.
- Flash: all 10 real transformer blocks streamed through endpoint conditioning and one restoration frame.
- Flash output shape: `(1, 3, 64, 64)`; peak allocated CUDA memory: 833.9 MiB.
- Both models released every streamed transformer block back to meta after execution.
- Fixed Flash staging to wrap its direct `prime_condition()` and `forward_video()` method calls; normal PyTorch forward hooks are not invoked by those direct calls.
- Added root `run_video.py`, a PyCharm-ready video-to-MP4 runner using the upstream collaborative streaming pipeline and the low-memory checkpoint loader. It defaults to a two-frame smoke run; set `MAX_FRAMES = None` for the full input after the smoke run passes.
- Next: run `run_video.py` on the bundled upstream demo input. This validates decoding, collaborative windowing, frame output, and MP4 encoding. Full-resolution memory feasibility and visual quality are not yet established.
