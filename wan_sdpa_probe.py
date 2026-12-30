"""Numerical correctness test for the non-Triton Wan SDPA attention."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from wan_sdpa import SpatialAttentionSpec, spatial_attention


def reference(q, k, v, spec):
    b, _, heads, dim = q.shape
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
        # [B, heads, D] x [B, heads, neighborhood, D]
        qv = q[:, qi].transpose(1, 2)
        kv = k[:, idx].permute(0, 2, 1, 3)
        vv = v[:, idx].permute(0, 2, 1, 3)
        scores = (qv.unsqueeze(2) * kv).sum(-1) * scale
        probs = scores.softmax(-1)
        out[:, qi] = (probs.unsqueeze(-1) * vv).sum(2).transpose(1, 2)
    return out


def main():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    spec = SpatialAttentionSpec(
        frames=3, height=5, width=6,
        window_height=4, window_width=4, temporal_window=2,
        key_frames=3,
    )
    q = torch.randn(1, 3 * 5 * 6, 2, 8, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    actual = spatial_attention(q, k, v, spec, query_chunk_size=7)
    expected = reference(q, k, v, spec)
    error = (actual.float() - expected.float()).abs().max().item()
    print(f"Device: {device}; dtype: {dtype}")
    print(f"Output shape: {tuple(actual.shape)}")
    print(f"Max absolute error vs reference: {error:.6f}")
    tolerance = 2e-2 if dtype == torch.float16 else 1e-5
    if not torch.isfinite(actual).all().item() or error > tolerance:
        raise SystemExit("FAIL: attention output differs from reference")
    print("PASS: non-Triton Wan spatial attention matches reference")


if __name__ == "__main__":
    main()
