"""GT-free SCUDS-JVP teacher primitives for autoregressive Impromptu-VLA.

Impromptu-VLA emits trajectory waypoints as text instead of exposing a
differentiable trajectory head.  The teacher therefore uses the unpruned
model's own ``<PLANNING>`` generation as a self target, teacher-forces that
answer, and measures the Jacobian of coordinate-token log probabilities with
respect to scalar visual-token gates at a decoder-layer boundary.

For ``J = d outputs / d gates`` and a Rademacher vector ``r``,
``E[(J.T @ r) ** 2]`` is the squared column norm of ``J``.  One reverse pass
produces an importance value for every visual gate.  Model parameters remain
frozen and no trajectory ground truth participates in the teacher.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import torch
from torch import Tensor, nn


SCUDS_JVP_TEACHER_TARGET = (
    "self_generated_planning_coordinate_logprob_jacobian_"
    "hutchinson_gate_norm"
)

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_PAIR_RE = re.compile(rf"\[\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\]")


def freeze_model_parameters(model: nn.Module) -> None:
    """Freeze all weights while preserving gradients that start at a gate."""

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def apply_visual_gates(
    hidden_states: Tensor,
    visual_positions: Tensor,
    gates: Tensor,
) -> Tensor:
    """Multiply selected sequence positions by differentiable scalar gates."""

    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape [B,L,D]")
    if visual_positions.ndim == 1:
        visual_positions = visual_positions.unsqueeze(0).expand(
            hidden_states.shape[0], -1
        )
    if visual_positions.ndim != 2:
        raise ValueError("visual_positions must have shape [V] or [B,V]")
    if gates.ndim != 2 or gates.shape != visual_positions.shape:
        raise ValueError("gates must align with visual_positions")
    if visual_positions.shape[0] != hidden_states.shape[0]:
        raise ValueError("gate batch does not match hidden-state batch")
    if visual_positions.numel() == 0:
        raise ValueError("at least one visual position is required")
    if int(visual_positions.min().item()) < 0:
        raise ValueError("visual positions must be non-negative")
    if int(visual_positions.max().item()) >= hidden_states.shape[1]:
        raise ValueError("visual position exceeds the sequence length")

    scale = torch.ones(
        hidden_states.shape[:2],
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    scale = scale.scatter(
        1,
        visual_positions.to(device=hidden_states.device, dtype=torch.long),
        gates.to(device=hidden_states.device, dtype=hidden_states.dtype),
    )
    return hidden_states * scale.unsqueeze(-1)


def hutchinson_gate_importance(
    outputs: Tensor,
    gates: Tensor,
    *,
    num_probes: int = 8,
    seed: int = 3407,
    normalize_by_output_dim: bool = True,
) -> Tensor:
    """Estimate per-gate output-Jacobian energy with Rademacher VJPs."""

    if outputs.ndim < 2:
        raise ValueError("outputs must include batch and output dimensions")
    if gates.ndim != 2:
        raise ValueError("gates must have shape [B,V]")
    if outputs.shape[0] != gates.shape[0]:
        raise ValueError("outputs and gates must have the same batch size")
    if not gates.requires_grad:
        raise ValueError("gates must require gradients")
    if not outputs.requires_grad:
        raise ValueError("outputs must retain a graph connected to gates")
    if num_probes <= 0:
        raise ValueError("num_probes must be positive")

    output_dim = int(outputs[0].numel())
    if output_dim <= 0:
        raise ValueError("outputs cannot be empty")
    normalization = math.sqrt(float(output_dim)) if normalize_by_output_dim else 1.0
    generator = torch.Generator(device=outputs.device)
    generator.manual_seed(int(seed))
    importance = torch.zeros_like(gates, dtype=torch.float32)

    for probe_index in range(int(num_probes)):
        bits = torch.randint(
            0,
            2,
            outputs.shape,
            generator=generator,
            device=outputs.device,
            dtype=torch.int64,
        )
        probe = bits.to(dtype=torch.float32).mul_(2).sub_(1)
        projected = (outputs.float() * probe).sum() / normalization
        gradient = torch.autograd.grad(
            projected,
            gates,
            retain_graph=probe_index + 1 < int(num_probes),
            create_graph=False,
            allow_unused=False,
        )[0]
        importance.add_(gradient.detach().float().square())

    return importance / float(num_probes)


def planning_coordinate_spans(text: str) -> list[tuple[int, int]]:
    """Return six waypoint-pair numeric spans inside the first PLANNING block.

    The released checkpoint usually emits explanatory text containing numbers
    such as ``3 seconds`` and ``0.5-second intervals`` before the trajectory.
    Only numbers captured by six ``[x, y]`` pairs belong to the teacher target,
    matching the formal trajectory parser contract.
    """

    opening_tag = "<PLANNING>"
    closing_tag = "</PLANNING>"
    opening = text.find(opening_tag)
    closing = text.find(closing_tag, opening + len(opening_tag))
    if opening < 0 or closing < 0:
        raise ValueError("self target does not contain a complete <PLANNING> block")
    body_start = opening + len(opening_tag)
    body = text[body_start:closing]
    pairs = list(_PAIR_RE.finditer(body))
    if len(pairs) != 6:
        raise ValueError(
            "expected six waypoint pairs in <PLANNING>, "
            f"found {len(pairs)}"
        )
    spans = []
    for pair in pairs:
        spans.extend(
            (body_start + pair.start(group), body_start + pair.end(group))
            for group in (1, 2)
        )
    return spans


def _prefix_decode_offsets(
    tokenizer: Any,
    token_ids: Sequence[int],
) -> tuple[str, list[tuple[int, int]]]:
    """Map generated tokens to decoded character offsets without re-tokenizing."""

    decoded_prefix = ""
    offsets: list[tuple[int, int]] = []
    ids = [int(value) for value in token_ids]
    for end in range(1, len(ids) + 1):
        current = tokenizer.decode(
            ids[:end],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not current.startswith(decoded_prefix):
            raise ValueError(
                "tokenizer prefix decoding is not monotonic; coordinate-token "
                "alignment cannot be proven"
            )
        offsets.append((len(decoded_prefix), len(current)))
        decoded_prefix = current
    return decoded_prefix, offsets


def coordinate_token_indices(
    tokenizer: Any,
    token_ids: Sequence[int] | Tensor,
) -> tuple[str, list[int]]:
    """Locate generated tokens overlapping the twelve waypoint coordinates."""

    if isinstance(token_ids, Tensor):
        if token_ids.ndim != 1:
            raise ValueError("token_ids must be one-dimensional")
        values = token_ids.detach().cpu().tolist()
    else:
        values = list(token_ids)
    if not values:
        raise ValueError("self-target token sequence is empty")

    text, offsets = _prefix_decode_offsets(tokenizer, values)
    coordinate_spans = planning_coordinate_spans(text)
    selected = [
        token_index
        for token_index, (token_start, token_end) in enumerate(offsets)
        if token_end > token_start
        and any(
            token_start < coordinate_end and coordinate_start < token_end
            for coordinate_start, coordinate_end in coordinate_spans
        )
    ]
    if not selected:
        raise ValueError("no generated token overlaps a waypoint coordinate")
    return text, selected


def teacher_coordinate_log_probs(
    logits: Tensor,
    target_ids: Tensor,
    *,
    prompt_length: int,
    target_token_indices: Sequence[int],
) -> Tensor:
    """Extract causal log probabilities for selected self-target tokens."""

    if logits.ndim != 3:
        raise ValueError("logits must have shape [B,L,Vocab]")
    if target_ids.ndim != 2 or target_ids.shape[0] != logits.shape[0]:
        raise ValueError("target_ids must have shape [B,T] and match logits")
    if prompt_length <= 0:
        raise ValueError("prompt_length must be positive")
    indices = torch.as_tensor(
        list(target_token_indices), device=logits.device, dtype=torch.long
    )
    if indices.numel() == 0:
        raise ValueError("at least one target token index is required")
    if int(indices.min().item()) < 0 or int(indices.max().item()) >= target_ids.shape[1]:
        raise ValueError("target token index is out of range")

    prediction_positions = indices + int(prompt_length) - 1
    if int(prediction_positions.max().item()) >= logits.shape[1]:
        raise ValueError("teacher logits do not cover all target tokens")
    selected_logits = logits.index_select(1, prediction_positions)
    selected_targets = target_ids.index_select(1, indices).unsqueeze(-1)
    target_logits = selected_logits.gather(-1, selected_targets).squeeze(-1).float()
    return target_logits - torch.logsumexp(selected_logits.float(), dim=-1)


@contextmanager
def gated_decoder_layer(
    layer: nn.Module,
    visual_positions: Tensor,
    gates: Tensor,
) -> Iterator[dict[str, Any]]:
    """Inject gates at a decoder layer input and expose hook diagnostics."""

    state: dict[str, Any] = {"calls": 0, "hidden_shape": None}

    def hook(
        _module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        hidden = kwargs.get("hidden_states")
        hidden_in_kwargs = hidden is not None
        if hidden is None and args:
            hidden = args[0]
        if not isinstance(hidden, Tensor):
            raise RuntimeError("decoder pre-hook did not receive hidden states")
        state["calls"] += 1
        state["hidden_shape"] = list(hidden.shape)
        gated = apply_visual_gates(hidden, visual_positions, gates)
        if hidden_in_kwargs:
            updated = dict(kwargs)
            updated["hidden_states"] = gated
            return args, updated
        if not args:
            raise RuntimeError("decoder hidden states were absent from args and kwargs")
        return (gated, *args[1:]), kwargs

    handle = layer.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield state
    finally:
        handle.remove()


def select_topk_visual_positions(
    importance: Tensor,
    visual_positions: Tensor,
    retain_visual_tokens: int,
) -> tuple[Tensor, Tensor]:
    """Select deterministic exact Top-K visual tokens and restore sequence order."""

    scores = importance.flatten()
    positions = visual_positions.flatten().to(device=scores.device, dtype=torch.long)
    if scores.numel() != positions.numel():
        raise ValueError("importance and visual_positions must have equal length")
    if not 0 < int(retain_visual_tokens) <= scores.numel():
        raise ValueError("retain_visual_tokens must be in [1,V]")
    ranked = torch.argsort(scores, descending=True, stable=True)
    selected_visual_indices = ranked[: int(retain_visual_tokens)]
    selected_positions = positions.index_select(0, selected_visual_indices)
    sequence_order = torch.argsort(selected_positions, stable=True)
    return (
        selected_positions.index_select(0, sequence_order),
        selected_visual_indices.index_select(0, sequence_order),
    )


def build_compaction_keep_indices(
    sequence_length: int,
    visual_positions: Tensor,
    selected_visual_positions: Tensor,
) -> Tensor:
    """Keep all nonvisual tokens and only selected visual tokens."""

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    visual = visual_positions.flatten().to(dtype=torch.long)
    selected = selected_visual_positions.flatten().to(dtype=torch.long)
    if visual.numel() == 0 or selected.numel() == 0:
        raise ValueError("visual and selected positions cannot be empty")
    if int(visual.min().item()) < 0 or int(visual.max().item()) >= sequence_length:
        raise ValueError("visual position is out of range")
    if torch.unique(visual).numel() != visual.numel():
        raise ValueError("visual positions must be unique")
    if torch.unique(selected).numel() != selected.numel():
        raise ValueError("selected visual positions must be unique")
    visual_set = set(visual.cpu().tolist())
    if not set(selected.cpu().tolist()).issubset(visual_set):
        raise ValueError("selected positions must be a subset of visual positions")

    keep = torch.ones(sequence_length, dtype=torch.bool, device=visual.device)
    keep[visual] = False
    keep[selected.to(device=visual.device)] = True
    return torch.nonzero(keep, as_tuple=False).flatten()


__all__ = [
    "SCUDS_JVP_TEACHER_TARGET",
    "apply_visual_gates",
    "build_compaction_keep_indices",
    "coordinate_token_indices",
    "freeze_model_parameters",
    "gated_decoder_layer",
    "hutchinson_gate_importance",
    "planning_coordinate_spans",
    "select_topk_visual_positions",
    "teacher_coordinate_log_probs",
]
