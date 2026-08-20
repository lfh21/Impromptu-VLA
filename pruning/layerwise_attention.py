"""Utilities for the no-pruning, layer-wise attention observation study.

The observation experiment deliberately keeps the complete attention tensor
for one decoder layer at a time.  Qwen2.5-VL returns attention after the
query heads have been expanded (16 heads for the 3B checkpoint), so the
stored tensor has the conventional ``[heads, query, key]`` layout.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor


def direct_interpolation_resize(image: Image.Image, size: int = 1596) -> Image.Image:
    """Directly interpolate an image to the square model input.

    This is intentionally *not* aspect-ratio preserving and does not use
    padding or cropping.  Keeping this operation explicit makes the
    1596x1596 observation protocol reproducible.
    """

    if int(size) <= 0:
        raise ValueError("size must be positive")
    return image.convert("RGB").resize(
        (int(size), int(size)), resample=Image.Resampling.BICUBIC
    )


def visual_token_positions(
    input_ids: Tensor,
    *,
    image_token_id: int,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Return ordered image-placeholder positions for a single sample."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must have shape [1, sequence_length]")
    mask = input_ids[0] == int(image_token_id)
    if attention_mask is not None:
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        mask = mask & attention_mask[0].bool()
    positions = torch.nonzero(mask, as_tuple=False).flatten()
    if positions.numel() == 0:
        raise ValueError("no image-token positions were found")
    return positions


def action_prediction_positions(
    prompt_length: int, target_token_indices: Sequence[int]
) -> Tensor:
    """Map generated-token indices to causal attention query rows.

    The row immediately before generated token ``t`` predicts that token, so
    the corresponding query row is ``prompt_length + t - 1``.
    """

    if int(prompt_length) <= 0:
        raise ValueError("prompt_length must be positive")
    indices = torch.as_tensor(list(target_token_indices), dtype=torch.long)
    if indices.numel() == 0:
        raise ValueError("at least one target token index is required")
    if int(indices.min()) < 0:
        raise ValueError("target token indices must be non-negative")
    return indices + int(prompt_length) - 1


def action_to_visual_attention(
    attention: Tensor,
    query_positions: Tensor,
    visual_positions: Tensor,
) -> Tensor:
    """Extract complete per-head action-query to visual-key attention.

    Args:
        attention: ``[H, L, L]`` or ``[1, H, L, L]`` attention tensor.
        query_positions: causal rows associated with action/coordinate tokens.
        visual_positions: image-placeholder key columns.

    Returns:
        Tensor with shape ``[H, num_action_queries, num_visual_tokens]``.
    """

    if attention.ndim == 4:
        if attention.shape[0] != 1:
            raise ValueError("only batch size one is supported")
        attention = attention[0]
    if attention.ndim != 3:
        raise ValueError("attention must have shape [H,L,L] or [1,H,L,L]")
    queries = query_positions.to(device=attention.device, dtype=torch.long).flatten()
    visuals = visual_positions.to(device=attention.device, dtype=torch.long).flatten()
    length = int(attention.shape[-1])
    if queries.numel() == 0 or visuals.numel() == 0:
        raise ValueError("query and visual positions cannot be empty")
    if int(queries.min()) < 0 or int(queries.max()) >= length:
        raise ValueError("query position is outside attention matrix")
    if int(visuals.min()) < 0 or int(visuals.max()) >= length:
        raise ValueError("visual position is outside attention matrix")
    return attention.index_select(1, queries).index_select(2, visuals)


def aggregate_visual_attention(action_visual_attention: Tensor) -> Tensor:
    """Average action-query and head dimensions into one score per visual token."""

    if action_visual_attention.ndim != 3:
        raise ValueError("expected [heads, queries, visual_tokens]")
    return action_visual_attention.float().mean(dim=(0, 1))


def minmax_normalize(values: Tensor) -> Tensor:
    """Normalize scores to [0, 1] without making constant maps NaN."""

    values = values.float()
    low = values.min()
    high = values.max()
    span = high - low
    if not torch.isfinite(span) or float(span) <= 0:
        return torch.zeros_like(values)
    return (values - low) / span


def top_fraction_mask(scores: Tensor, fraction: float = 0.20) -> Tensor:
    """Return a deterministic exact Top-K boolean mask."""

    if scores.ndim != 1 or scores.numel() == 0:
        raise ValueError("scores must be a non-empty vector")
    if not 0 < float(fraction) <= 1:
        raise ValueError("fraction must be in (0,1]")
    count = max(1, int(np.ceil(float(scores.numel()) * float(fraction))))
    order = torch.argsort(scores.float(), descending=True, stable=True)
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    mask[order[:count]] = True
    return mask


def score_grid(scores: Tensor, grid_h: int, grid_w: int) -> Tensor:
    """Reshape ordered Qwen visual tokens to their spatial grid."""

    if int(grid_h) * int(grid_w) != int(scores.numel()):
        raise ValueError("grid dimensions do not match visual-token count")
    return scores.reshape(int(grid_h), int(grid_w))


def heatmap_rgb(values: Tensor | np.ndarray) -> Image.Image:
    """Build a dependency-free blue-to-red heatmap image."""

    array = values.detach().cpu().numpy() if isinstance(values, Tensor) else np.asarray(values)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("heatmap values must be a 2-D array")
    finite = np.isfinite(array)
    if not finite.any():
        normalized = np.zeros_like(array)
    else:
        low = float(array[finite].min())
        high = float(array[finite].max())
        normalized = (array - low) / (high - low) if high > low else np.zeros_like(array)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
        normalized = np.clip(normalized, 0.0, 1.0)

    # Compact jet-like map, avoiding a matplotlib dependency on the remote host.
    red = np.clip(1.5 - np.abs(4.0 * normalized - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * normalized - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * normalized - 1.0), 0.0, 1.0)
    rgb = np.stack((red, green, blue), axis=-1)
    return Image.fromarray(np.uint8(np.round(rgb * 255.0)), mode="RGB")


def save_attention_tensor(path: str | Path, attention: Tensor) -> None:
    """Save a complete attention tensor while preserving its torch dtype.

    ``torch.save`` is used instead of converting BF16 to FP16 so the raw
    matrix remains faithful to the model's eager-attention output.  The file
    can be loaded with ``torch.load(path, map_location='cpu', weights_only=True)``.
    """

    if not isinstance(attention, Tensor) or attention.ndim != 4:
        raise ValueError("attention must have shape [1,heads,query,key]")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(attention.detach().cpu(), temporary)
    os.replace(temporary, destination)


__all__ = [
    "action_prediction_positions",
    "action_to_visual_attention",
    "aggregate_visual_attention",
    "direct_interpolation_resize",
    "heatmap_rgb",
    "minmax_normalize",
    "score_grid",
    "save_attention_tensor",
    "top_fraction_mask",
    "visual_token_positions",
]
