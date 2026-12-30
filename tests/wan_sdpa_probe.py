"""Numerical correctness tests for non-Triton Wan SDPA attention."""
from __future__ import annotations

import torch

from wan_sdpa import SpatialAttentionSpec, spatial_attention


def reference(q, k, v, spec):
    _, _, _, dim = q.shape
    h, w = spec.height, spec.width
    kf = spec.frames if spec.key_frames is None else spec.key_frames
    wh, ww = min(spec.window_height, h), min(spec.window_width, w)
    out = torch.empty_like(q)
    scale = dim ** -0.5
    for qi in range(spec.frames * h * w):
        tf, pos = divmod(qi, h * w)
        y, x = divmod(pos, w)
        logical_t = tf + spec.query_frame_offset - spec.key_frame_offset
        top = min(max(y - wh // 2, 0), h - wh)
        left = min(max(x - ww // 2, 0), w - ww)
        ids = []
        for kt in range(kf):
            if not (logical_t - spec.temporal_window < kt <= logical_t):
                continue
            for ky in range(top, top + wh):
                for kx in range(left, left + ww):
                    ids.append(kt * h * w + ky * w + kx)
        idx = torch.tensor(ids, device=q.device)
        qv = q[:, qi]
        kv = k[:, idx].permute(0, 2, 1, 3)
        vv = v[:, idx].permute(0, 2, 1, 3)
        scores = (qv.unsqueeze(2) * kv).sum(-1) * scale
        probs = scores.softmax(-1)
        out[:, qi] = (probs.unsqueeze(-1) * vv).sum(2)
    return out


def run_case(device, dtype, spec, key_frames):
    q = torch.randn(1, spec.frames * spec.height * spec.width, 2, 8,
                    device=device, dtype=dtype)
    k = torch.randn(1, key_frames * spec.height * spec.width, 2, 8,
                    device=device, dtype=dtype)
    v = torch.randn_like(k)
    actual = spatial_attention(q, k, v, spec, query_chunk_size=7)
    expected = reference(q, k, v, spec)
    error = (actual.float() - expected.float()).abs().max().item()
    tolerance = 2e-2 if dtype == torch.float16 else 1e-5
    if not torch.isfinite(actual).all().item() or error > tolerance:
        raise RuntimeError(f"FAIL: max error {error:.6f} > {tolerance}")
    return tuple(actual.shape), error


def main():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    full_spec = SpatialAttentionSpec(
        frames=3, height=5, width=6,
        window_height=4, window_width=4, temporal_window=2,
        key_frames=3,
    )
    stream_spec = SpatialAttentionSpec(
        frames=1, height=5, width=6,
        window_height=4, window_width=4, temporal_window=3,
        key_frames=3, query_frame_offset=2,
    )

    full_shape, full_error = run_case(device, dtype, full_spec, 3)
    stream_shape, stream_error = run_case(device, dtype, stream_spec, 3)

    print(f"Device: {device}; dtype: {dtype}")
    print(f"Full-sequence shape: {full_shape}; max error: {full_error:.6f}")
    print(f"Streaming shape: {stream_shape}; max error: {stream_error:.6f}")

    # Verify the callback expected by upstream's create_block_mask path.
    mask = stream_spec.mask_mod()
    if not bool(mask(0, 0, torch.tensor(0, device=device),
                     torch.tensor(2 * 30, device=device)).item()):
        raise RuntimeError("FAIL: upstream mask_mod callback rejected the matching frame")
    print("PASS: full-sequence and streaming SDPA match reference")
    print("PASS: upstream SpatialAttentionSpec.mask_mod interface")


if __name__ == "__main__":
    main()
