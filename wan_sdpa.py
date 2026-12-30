"""Portable Wan spatial attention using PyTorch SDPA only.

Matches RelayVSR's shifted, boundary-preserving spatial window and causal
temporal window. No Triton import or dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SpatialAttentionSpec:
    frames: int
    height: int
    width: int
    window_height: int
    window_width: int
    temporal_window: int
    key_frames: int | None = None
    query_frame_offset: int = 0
    key_frame_offset: int = 0

    def mask_mod(self):
        """Return the same logical mask callback used by upstream FlexAttention."""
        height, width = self.height, self.width
        wh = min(self.window_height, height)
        ww = min(self.window_width, width)
        span = height * width
        q_offset = self.query_frame_offset
        k_offset = self.key_frame_offset
        window = self.temporal_window

        def mask(batch, head, q, k):
            del batch, head
            qt = torch.div(q, span, rounding_mode="floor") + q_offset
            kt = torch.div(k, span, rounding_mode="floor") + k_offset
            qpos = q.remainder(span)
            kpos = k.remainder(span)
            qy = torch.div(qpos, width, rounding_mode="floor")
            qx = qpos.remainder(width)
            ky = torch.div(kpos, width, rounding_mode="floor")
            kx = kpos.remainder(width)
            top = (qy - wh // 2).clamp(0, height - wh)
            left = (qx - ww // 2).clamp(0, width - ww)
            return (
                (kt <= qt)
                & (kt > qt - window)
                & (ky >= top)
                & (ky < top + wh)
                & (kx >= left)
                & (kx < left + ww)
            )

        return mask


def spatial_attention(query: torch.Tensor, key: torch.Tensor,
                      value: torch.Tensor, spec: SpatialAttentionSpec,
                      *, query_chunk_size: int = 32) -> torch.Tensor:
    """Apply local attention to [B,T*H*W,heads,dim] Q/K/V tensors."""
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Expected Q/K/V as 4-D tensors with matching K/V.")
    if query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]:
        raise ValueError("Q/K/V batch, head and head-dimension shapes must match.")
    if query.device != key.device or key.device != value.device:
        raise ValueError("Q/K/V must be on the same device.")
    if query.dtype != key.dtype or key.dtype != value.dtype:
        raise ValueError("Q/K/V must use the same dtype.")
    if query_chunk_size <= 0:
        raise ValueError("query_chunk_size must be positive.")

    _, q_tokens, _, _ = query.shape
    h, w = spec.height, spec.width
    key_frames = spec.frames if spec.key_frames is None else spec.key_frames
    if min(spec.frames, h, w, key_frames, spec.temporal_window) <= 0:
        raise ValueError("Frame counts, dimensions and temporal window must be positive.")
    if min(spec.window_height, spec.window_width) <= 0:
        raise ValueError("Spatial windows must be positive.")
    if q_tokens != spec.frames * h * w:
        raise ValueError("Query length does not match frames × height × width.")
    if key.shape[1] != key_frames * h * w:
        raise ValueError("Key length does not match key_frames × height × width.")
    first_q = spec.query_frame_offset - spec.key_frame_offset
    if first_q < 0 or first_q + spec.frames > key_frames:
        raise ValueError("Every query must have a corresponding key frame.")

    wh, ww = min(spec.window_height, h), min(spec.window_width, w)
    span = h * w
    device = query.device
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    output = torch.empty_like(q)

    key_frame = torch.arange(key_frames, device=device).repeat_interleave(span)
    key_pos = torch.arange(span, device=device).repeat(key_frames)
    key_y = torch.div(key_pos, w, rounding_mode="floor")
    key_x = key_pos.remainder(w)

    for start in range(0, q_tokens, query_chunk_size):
        stop = min(start + query_chunk_size, q_tokens)
        qi = torch.arange(start, stop, device=device)
        local_frame = torch.div(qi, span, rounding_mode="floor")
        pos = qi.remainder(span)
        qy = torch.div(pos, w, rounding_mode="floor")
        qx = pos.remainder(w)
        logical_frame = local_frame + spec.query_frame_offset - spec.key_frame_offset

        top = (qy - wh // 2).clamp(0, h - wh)
        left = (qx - ww // 2).clamp(0, w - ww)
        visible_t = (key_frame[None, :] <= logical_frame[:, None]) & (
            key_frame[None, :] > logical_frame[:, None] - spec.temporal_window
        )
        visible_y = (key_y[None, :] >= top[:, None]) & (
            key_y[None, :] < top[:, None] + wh
        )
        visible_x = (key_x[None, :] >= left[:, None]) & (
            key_x[None, :] < left[:, None] + ww
        )
        mask = (visible_t & visible_y & visible_x)[None, None, :, :]
        output[:, :, start:stop] = F.scaled_dot_product_attention(
            q[:, :, start:stop], k, v, attn_mask=mask,
            dropout_p=0.0, is_causal=False,
        )

    return output.transpose(1, 2).contiguous()


__all__ = ["SpatialAttentionSpec", "spatial_attention"]
