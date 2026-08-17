"""One-boundary compact gather for Transformers 4.52 Qwen2.5-VL.

Qwen2.5-VL builds the causal mask and multimodal RoPE tensors once before its
decoder loop.  A layer-only hidden-state gather is therefore incorrect: every
later decoder layer would still receive full-sequence masks and position
embeddings.  This context manager hooks the pruning boundary and all suffix
layers, gathering every sequence-aligned layer argument consistently.

The implementation deliberately supports batch size one, eager attention, and
DynamicCache generation only.  Early decoder layers retain their full cache;
the suffix cache contains the compact prompt followed by every generated
token.  Decode-time masks select the retained original prompt positions plus
all generated positions.  Original multimodal position values are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType
from typing import Any

import torch
from torch import Tensor, nn

from .scuds_jvp import build_compaction_keep_indices


@dataclass(slots=True)
class CompactionReport:
    boundary_layer: int
    original_prompt_tokens: int
    original_visual_tokens: int
    retained_visual_tokens: int
    compact_prompt_tokens: int
    pruned_visual_tokens: int
    prefill_calls: int = 0
    decode_calls: int = 0
    suffix_layer_calls: int = 0
    real_compact_sequence: bool = False
    original_position_values_preserved: bool = True

    def as_dict(self) -> dict[str, int | bool | str]:
        return {
            "selector": "scuds_jvp_online_teacher",
            "boundary_layer": self.boundary_layer,
            "original_prompt_tokens": self.original_prompt_tokens,
            "original_visual_tokens": self.original_visual_tokens,
            "retained_visual_tokens": self.retained_visual_tokens,
            "compact_prompt_tokens": self.compact_prompt_tokens,
            "pruned_visual_tokens": self.pruned_visual_tokens,
            "prefill_calls": self.prefill_calls,
            "decode_calls": self.decode_calls,
            "suffix_layer_calls": self.suffix_layer_calls,
            "real_compact_sequence": self.real_compact_sequence,
            "original_position_values_preserved": (
                self.original_position_values_preserved
            ),
            "cache_contract": "full_prefix_layers_compact_suffix_layers",
        }


class Qwen25VLTokenCompactor:
    """Compact selected visual tokens once before a decoder layer."""

    def __init__(
        self,
        model: nn.Module,
        *,
        boundary_layer: int,
        original_prompt_length: int,
        visual_positions: Tensor,
        selected_visual_positions: Tensor,
    ) -> None:
        language_model = getattr(getattr(model, "model", None), "language_model", None)
        layers = getattr(language_model, "layers", None)
        if layers is None:
            raise ValueError("model does not expose model.language_model.layers")
        if not 0 <= int(boundary_layer) < len(layers):
            raise ValueError("boundary_layer is out of range")
        if int(original_prompt_length) <= 1:
            raise ValueError("original_prompt_length must exceed one")

        visual = visual_positions.detach().flatten().to(dtype=torch.long, device="cpu")
        selected = (
            selected_visual_positions.detach()
            .flatten()
            .to(dtype=torch.long, device="cpu")
        )
        keep = build_compaction_keep_indices(
            int(original_prompt_length), visual, selected
        ).cpu()
        if keep.numel() >= int(original_prompt_length):
            raise ValueError("compaction must remove at least one visual token")

        self.model = model
        self.layers = layers
        self.boundary_layer = int(boundary_layer)
        self.original_prompt_length = int(original_prompt_length)
        self.visual_positions = visual
        self.selected_visual_positions = selected
        self.prompt_keep_indices = keep
        self.report = CompactionReport(
            boundary_layer=self.boundary_layer,
            original_prompt_tokens=self.original_prompt_length,
            original_visual_tokens=int(visual.numel()),
            retained_visual_tokens=int(selected.numel()),
            compact_prompt_tokens=int(keep.numel()),
            pruned_visual_tokens=int(visual.numel() - selected.numel()),
        )
        self._handles: list[Any] = []
        self._current_prefill: bool | None = None
        self._active = False

    def __enter__(self) -> "Qwen25VLTokenCompactor":
        if self._active:
            raise RuntimeError("compactor is already active")
        config = getattr(self.model, "config", None)
        attn_implementation = getattr(config, "_attn_implementation", None)
        if attn_implementation != "eager":
            raise ValueError(
                "Qwen25VLTokenCompactor currently requires eager attention, "
                f"got {attn_implementation!r}"
            )
        for index in range(self.boundary_layer, len(self.layers)):
            handle = self.layers[index].register_forward_pre_hook(
                self._make_hook(index), with_kwargs=True
            )
            self._handles.append(handle)
        self._active = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._active = False
        self._current_prefill = None

    @staticmethod
    def _hidden_from(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Tensor, bool]:
        hidden = kwargs.get("hidden_states")
        if isinstance(hidden, Tensor):
            return hidden, True
        if args and isinstance(args[0], Tensor):
            return args[0], False
        raise RuntimeError("decoder hook did not receive tensor hidden states")

    @staticmethod
    def _replace_hidden(
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        hidden: Tensor,
        in_kwargs: bool,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if in_kwargs:
            updated = dict(kwargs)
            updated["hidden_states"] = hidden
            return args, updated
        return (hidden, *args[1:]), dict(kwargs)

    @staticmethod
    def _index(tensor: Tensor, dimension: int, indices: Tensor) -> Tensor:
        return tensor.index_select(
            dimension, indices.to(device=tensor.device, dtype=torch.long)
        )

    def _decode_key_indices(self, kwargs: dict[str, Any]) -> Tensor:
        cache_position = kwargs.get("cache_position")
        if not isinstance(cache_position, Tensor) or cache_position.numel() != 1:
            raise RuntimeError(
                "decode compaction requires a scalar cache_position from generation"
            )
        current_position = int(cache_position.item())
        if current_position < self.original_prompt_length:
            raise RuntimeError("decode cache_position precedes the original prompt")
        generated = torch.arange(
            self.original_prompt_length,
            current_position + 1,
            dtype=torch.long,
        )
        return torch.cat((self.prompt_keep_indices, generated))

    def _compact_attention_mask(
        self,
        mask: Tensor | None,
        *,
        prefill: bool,
        key_indices: Tensor,
    ) -> Tensor | None:
        if mask is None:
            return None
        if mask.ndim == 4:
            compact = self._index(mask, -1, key_indices)
            if prefill:
                compact = self._index(compact, -2, self.prompt_keep_indices)
            return compact
        if mask.ndim == 2:
            return self._index(mask, -1, key_indices)
        raise RuntimeError(
            f"unsupported decoder attention mask rank {mask.ndim}; expected 2 or 4"
        )

    def _compact_prefill_kwargs(
        self, kwargs: dict[str, Any], *, at_boundary: bool
    ) -> dict[str, Any]:
        updated = dict(kwargs)
        keep = self.prompt_keep_indices
        attention_mask = updated.get("attention_mask")
        if isinstance(attention_mask, Tensor):
            if attention_mask.shape[-1] == self.original_prompt_length:
                updated["attention_mask"] = self._compact_attention_mask(
                    attention_mask, prefill=True, key_indices=keep
                )
            elif attention_mask.shape[-1] != self.report.compact_prompt_tokens:
                raise RuntimeError("prefill attention mask has an unexpected length")

        position_ids = updated.get("position_ids")
        if isinstance(position_ids, Tensor):
            if position_ids.shape[-1] == self.original_prompt_length:
                updated["position_ids"] = self._index(position_ids, -1, keep)
            elif position_ids.shape[-1] != self.report.compact_prompt_tokens:
                raise RuntimeError("prefill position_ids have an unexpected length")

        position_embeddings = updated.get("position_embeddings")
        if position_embeddings is not None:
            if not (
                isinstance(position_embeddings, tuple)
                and len(position_embeddings) == 2
                and all(isinstance(value, Tensor) for value in position_embeddings)
            ):
                raise RuntimeError("position_embeddings must be a (cos, sin) tuple")
            cos, sin = position_embeddings
            if cos.shape[-2] == self.original_prompt_length:
                updated["position_embeddings"] = (
                    self._index(cos, -2, keep),
                    self._index(sin, -2, keep),
                )
            elif cos.shape[-2] != self.report.compact_prompt_tokens:
                raise RuntimeError("prefill RoPE tensors have an unexpected length")

        cache_position = updated.get("cache_position")
        if isinstance(cache_position, Tensor):
            if cache_position.numel() == self.original_prompt_length:
                compact_cache_position = self._index(cache_position, 0, keep)
                expected = cache_position.index_select(
                    0, keep.to(device=cache_position.device)
                )
                if not torch.equal(compact_cache_position, expected):
                    self.report.original_position_values_preserved = False
                    raise RuntimeError("compaction renumbered original cache positions")
                updated["cache_position"] = compact_cache_position
            elif cache_position.numel() != self.report.compact_prompt_tokens:
                raise RuntimeError("prefill cache_position has an unexpected length")
        if at_boundary:
            self.report.real_compact_sequence = True
        return updated

    def _compact_decode_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        updated = dict(kwargs)
        key_indices = self._decode_key_indices(updated)
        attention_mask = updated.get("attention_mask")
        if isinstance(attention_mask, Tensor):
            if int(key_indices.max().item()) >= attention_mask.shape[-1]:
                raise RuntimeError("decode attention mask does not cover cache_position")
            updated["attention_mask"] = self._compact_attention_mask(
                attention_mask, prefill=False, key_indices=key_indices
            )
        return updated

    def _make_hook(self, layer_index: int):
        is_boundary = layer_index == self.boundary_layer

        def hook(
            _module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            hidden, hidden_in_kwargs = self._hidden_from(args, kwargs)
            if hidden.shape[0] != 1:
                raise RuntimeError("SCUDS-JVP compaction currently requires batch size one")

            if is_boundary:
                if hidden.shape[1] == self.original_prompt_length:
                    self._current_prefill = True
                    self.report.prefill_calls += 1
                elif hidden.shape[1] == 1:
                    self._current_prefill = False
                    self.report.decode_calls += 1
                else:
                    raise RuntimeError(
                        "boundary hidden length is neither original prefill nor "
                        f"single-token decode: {hidden.shape[1]}"
                    )
            if self._current_prefill is None:
                raise RuntimeError("suffix hook ran before the pruning boundary")

            if self._current_prefill:
                updated_kwargs = self._compact_prefill_kwargs(
                    kwargs, at_boundary=is_boundary
                )
                if is_boundary:
                    hidden = self._index(hidden, 1, self.prompt_keep_indices)
                    if hidden.shape[1] != self.report.compact_prompt_tokens:
                        raise RuntimeError("hidden-state gather did not produce exact size")
                    self.report.real_compact_sequence = True
                elif hidden.shape[1] != self.report.compact_prompt_tokens:
                    raise RuntimeError("suffix layer did not receive compact hidden states")
            else:
                if hidden.shape[1] != 1:
                    raise RuntimeError("decode suffix must receive one query token")
                updated_kwargs = self._compact_decode_kwargs(kwargs)

            self.report.suffix_layer_calls += 1
            new_args, new_kwargs = self._replace_hidden(
                args, updated_kwargs, hidden, hidden_in_kwargs
            )
            return new_args, new_kwargs

        return hook


__all__ = ["CompactionReport", "Qwen25VLTokenCompactor"]
