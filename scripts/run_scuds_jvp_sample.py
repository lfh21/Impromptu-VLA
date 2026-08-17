#!/usr/bin/env python3
"""Run one unpruned/SCUDS-JVP Impromptu-VLA trajectory comparison.

This is an online-teacher research driver, not the deployable scorer path.  It
generates an unpruned self target, estimates visual-token utility from selected
coordinate-token log probabilities, performs an exact compact Top-K gather at
decoder layer 3, and generates the pruned trajectory.  Batch size is fixed to
one so Qwen2.5-VL's heterogeneous prefix/suffix cache lengths are explicit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = Path(
    "/iag_ad_vepfs_volc/iag_ad_vepfs_volc/liangfenghe/Impromptu-VLA-runtime"
)
for path in (REPO_ROOT, RUNTIME_ROOT / "runtime"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from impromptu_cuda import DEFAULT_MODEL_PATH, load_model, load_processor  # noqa: E402
from nuscenes_mini_eval import (  # noqa: E402
    DEFAULT_ANNOTATION,
    DEFAULT_MEDIA_ROOT,
    multimodal_message,
    parse_waypoints,
    point_errors,
    regularize_image,
    resolve_media,
)
from pruning import (  # noqa: E402
    Qwen25VLTokenCompactor,
    SCUDS_JVP_TEACHER_TARGET,
    build_compaction_keep_indices,
    coordinate_token_indices,
    freeze_model_parameters,
    gated_decoder_layer,
    hutchinson_gate_importance,
    select_topk_visual_positions,
    teacher_coordinate_log_probs,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _cuda_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.to("cuda") if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def _reset_rope_state(model: torch.nn.Module) -> None:
    """Clear Qwen2.5-VL's model-level generation RoPE delta cache."""

    multimodal_model = getattr(model, "model", None)
    if multimodal_model is None or not hasattr(multimodal_model, "rope_deltas"):
        raise RuntimeError("model does not expose Qwen2.5-VL rope_deltas state")
    multimodal_model.rope_deltas = None


def _generate(
    model: torch.nn.Module,
    processor: Any,
    inputs: dict[str, Any],
    *,
    max_new_tokens: int,
) -> tuple[torch.Tensor, str, float]:
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            use_cache=True,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    new_ids = generated[0, inputs["input_ids"].shape[1] :]
    text = processor.decode(
        new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return new_ids.detach(), text, elapsed


def _teacher_importance(
    model: torch.nn.Module,
    processor: Any,
    inputs: dict[str, Any],
    self_target_ids: torch.Tensor,
    *,
    layer_idx: int,
    probes: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, str, list[int], dict[str, Any]]:
    if inputs["input_ids"].shape[0] != 1:
        raise ValueError("SCUDS-JVP sample driver requires batch size one")
    prompt_length = int(inputs["input_ids"].shape[1])
    visual_positions = torch.nonzero(
        (inputs["input_ids"][0] == int(model.config.image_token_id))
        & inputs["attention_mask"][0].bool(),
        as_tuple=False,
    ).flatten()
    if visual_positions.numel() != 336:
        raise ValueError(
            f"expected the canonical 336 LLM visual tokens, got {visual_positions.numel()}"
        )
    target_text, coordinate_indices = coordinate_token_indices(
        processor.tokenizer, self_target_ids
    )
    teacher_input_ids = torch.cat(
        (inputs["input_ids"], self_target_ids.unsqueeze(0)), dim=1
    )
    teacher_attention = torch.cat(
        (
            inputs["attention_mask"],
            torch.ones(
                (1, self_target_ids.numel()),
                dtype=inputs["attention_mask"].dtype,
                device=inputs["attention_mask"].device,
            ),
        ),
        dim=1,
    )
    teacher_inputs = dict(inputs)
    teacher_inputs["input_ids"] = teacher_input_ids
    teacher_inputs["attention_mask"] = teacher_attention
    teacher_inputs["use_cache"] = False
    teacher_inputs["return_dict"] = True
    gates = torch.ones(
        (1, visual_positions.numel()),
        dtype=torch.float32,
        device=teacher_input_ids.device,
        requires_grad=True,
    )
    layer = model.model.language_model.layers[int(layer_idx)]
    _reset_rope_state(model)
    with gated_decoder_layer(layer, visual_positions, gates) as hook_state:
        with torch.enable_grad():
            outputs = model(**teacher_inputs)
            coordinate_log_probs = teacher_coordinate_log_probs(
                outputs.logits,
                self_target_ids.unsqueeze(0),
                prompt_length=prompt_length,
                target_token_indices=coordinate_indices,
            )
            importance = hutchinson_gate_importance(
                coordinate_log_probs,
                gates,
                num_probes=int(probes),
                seed=int(seed),
                normalize_by_output_dim=True,
            )[0]
    _reset_rope_state(model)
    return (
        importance.detach(),
        visual_positions.detach(),
        target_text,
        coordinate_indices,
        {
            **hook_state,
            "coordinate_log_prob_count": int(coordinate_log_probs.numel()),
            "coordinate_log_prob_mean": float(coordinate_log_probs.detach().mean()),
        },
    )


def _trajectory_metrics(
    prediction_text: str, gt_text: str
) -> dict[str, Any]:
    prediction, parse_error = parse_waypoints(prediction_text)
    gt, gt_error = parse_waypoints(gt_text)
    if gt is None:
        raise RuntimeError(f"invalid annotation trajectory: {gt_error}")
    if prediction is None:
        return {"parse_ok": False, "parse_error": parse_error}
    errors = point_errors(prediction, gt, sign_invariant=False)
    cumulative = [sum(errors[: index + 1]) / (index + 1) for index in range(6)]
    return {
        "parse_ok": True,
        "parse_error": None,
        "prediction": prediction,
        "point_l2_m": errors,
        "horizon_l2_m": {
            "1s": cumulative[1],
            "2s": cumulative[3],
            "3s": cumulative[5],
        },
        "official_avg_m": sum((cumulative[1], cumulative[3], cumulative[5])) / 3,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--media-root", type=Path, default=DEFAULT_MEDIA_ROOT)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--retain-visual-tokens", type=int, default=256)
    parser.add_argument("--layer-idx", type=int, default=3)
    parser.add_argument("--hutchinson-probes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--image-max-pixels", type=int, default=512 * 512)
    parser.add_argument("--image-min-pixels", type=int, default=32 * 32)
    parser.add_argument("--min-free-gib", type=float, default=12.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.sample_index < 0:
        raise ValueError("sample-index must be non-negative")
    if args.layer_idx < 0:
        raise ValueError("layer-idx must be non-negative")
    if args.hutchinson_probes <= 0:
        raise ValueError("hutchinson-probes must be positive")
    if not 0 < args.retain_visual_tokens < 336:
        raise ValueError("retain-visual-tokens must be in [1,335] for real pruning")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    free_bytes, _ = torch.cuda.mem_get_info()
    free_gib = free_bytes / 1024**3
    if free_gib < args.min_free_gib:
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB GPU memory free; require {args.min_free_gib:.2f} GiB"
        )
    rows = json.loads(args.annotation.read_text(encoding="utf-8"))
    if args.sample_index >= len(rows):
        raise ValueError(
            f"sample-index {args.sample_index} exceeds {len(rows)} annotation rows"
        )
    row = rows[int(args.sample_index)]

    with Image.open(resolve_media(args.media_root, row["images"][0])) as opened:
        image = regularize_image(
            opened.copy(), args.image_max_pixels, args.image_min_pixels
        )
    processor = load_processor(args.model_path)
    processor.tokenizer.padding_side = "left"
    prompt = processor.apply_chat_template(
        multimodal_message(row["messages"][0]["content"], image),
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _cuda_inputs(
        processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
    )

    model = load_model(args.model_path)
    freeze_model_parameters(model)
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed_all(int(args.seed))
    torch.cuda.reset_peak_memory_stats()

    self_target_ids, full_text, full_generation_s = _generate(
        model, processor, inputs, max_new_tokens=args.max_new_tokens
    )
    self_target_waypoints, self_target_parse_error = parse_waypoints(full_text)
    if self_target_waypoints is None:
        raise RuntimeError(
            "unpruned generation did not produce a parseable self target: "
            f"{self_target_parse_error}"
        )
    importance_start = time.perf_counter()
    (
        importance,
        visual_positions,
        aligned_target_text,
        coordinate_indices,
        teacher_report,
    ) = _teacher_importance(
        model,
        processor,
        inputs,
        self_target_ids,
        layer_idx=args.layer_idx,
        probes=args.hutchinson_probes,
        seed=args.seed,
    )
    torch.cuda.synchronize()
    importance_s = time.perf_counter() - importance_start
    if parse_waypoints(aligned_target_text)[0] != parse_waypoints(full_text)[0]:
        raise RuntimeError("self-target alignment changed the parsed trajectory")

    selected_positions, selected_visual_indices = select_topk_visual_positions(
        importance, visual_positions, args.retain_visual_tokens
    )
    keep_indices = build_compaction_keep_indices(
        int(inputs["input_ids"].shape[1]), visual_positions, selected_positions
    )
    _reset_rope_state(model)
    compactor = Qwen25VLTokenCompactor(
        model,
        boundary_layer=args.layer_idx,
        original_prompt_length=int(inputs["input_ids"].shape[1]),
        visual_positions=visual_positions,
        selected_visual_positions=selected_positions,
    )
    with compactor:
        _, pruned_text, pruned_generation_s = _generate(
            model, processor, inputs, max_new_tokens=args.max_new_tokens
        )
    # Ground truth is intentionally read only after both the selector and
    # pruned generation have finished. It participates in reporting only.
    full_metrics = _trajectory_metrics(full_text, row["messages"][1]["content"])
    pruned_metrics = _trajectory_metrics(
        pruned_text, row["messages"][1]["content"]
    )

    finite = torch.isfinite(importance)
    report = {
        "created_at": utc_now(),
        "method": "SCUDS-JVP adapted to autoregressive Impromptu-VLA",
        "teacher_target": SCUDS_JVP_TEACHER_TARGET,
        "uses_ground_truth_for_selection": False,
        "ground_truth_use": "metrics_only_after_generation",
        "deployment_status": "online_teacher_prototype_not_deployable_scorer",
        "sample_index": int(args.sample_index),
        "sample_id": row.get("id"),
        "image": row["images"][0],
        "model_path": str(args.model_path),
        "layer_idx": int(args.layer_idx),
        "hutchinson_probes": int(args.hutchinson_probes),
        "seed": int(args.seed),
        "image_grid_thw": inputs["image_grid_thw"].tolist(),
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "visual_tokens": int(visual_positions.numel()),
        "retained_visual_tokens": int(args.retain_visual_tokens),
        "compact_prompt_tokens": int(keep_indices.numel()),
        "coordinate_target_token_indices": coordinate_indices,
        "importance": {
            "finite_fraction": float(finite.float().mean()),
            "positive_fraction": float((importance > 0).float().mean()),
            "min": float(importance[finite].min()),
            "mean": float(importance[finite].mean()),
            "max": float(importance[finite].max()),
            "selected_visual_indices": selected_visual_indices.cpu().tolist(),
            "selected_sequence_positions": selected_positions.cpu().tolist(),
        },
        "teacher_hook": teacher_report,
        "compaction": compactor.report.as_dict(),
        "unpruned": {
            "text": full_text,
            "generation_s": full_generation_s,
            "metrics": full_metrics,
        },
        "pruned": {
            "text": pruned_text,
            "generation_s": pruned_generation_s,
            "metrics": pruned_metrics,
        },
        "timing": {
            "online_teacher_s": importance_s,
            "note": "single-run research timing; no warmup or controlled latency claim",
        },
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    atomic_json(args.output, report)
    summary = {
        "output": str(args.output),
        "sample_index": int(args.sample_index),
        "visual_tokens": int(visual_positions.numel()),
        "retained_visual_tokens": int(args.retain_visual_tokens),
        "compact_prompt_tokens": int(keep_indices.numel()),
        "importance_finite_fraction": float(finite.float().mean()),
        "importance_positive_fraction": float((importance > 0).float().mean()),
        "real_compact_sequence": compactor.report.real_compact_sequence,
        "original_position_values_preserved": (
            compactor.report.original_position_values_preserved
        ),
        "unpruned_parse_ok": bool(full_metrics["parse_ok"]),
        "pruned_parse_ok": bool(pruned_metrics["parse_ok"]),
        "unpruned_official_avg_m": full_metrics.get("official_avg_m"),
        "pruned_official_avg_m": pruned_metrics.get("official_avg_m"),
        "online_teacher_s": importance_s,
        "peak_allocated_gib": report["peak_allocated_gib"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
