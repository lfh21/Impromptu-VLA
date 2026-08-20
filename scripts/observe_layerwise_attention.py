#!/usr/bin/env python3
"""Capture complete layer-wise Qwen2.5-VL attention without pruning.

For each selected sample this driver first performs ordinary unpruned
generation, then teacher-forces the generated answer.  One decoder layer at a
time is instrumented so its complete ``[heads, query, key]`` attention matrix
is saved to disk.  Coordinate-token query rows are additionally extracted and
mapped to the 2-D visual-token grid for Top-20% saliency visualizations.

The high-resolution protocol deliberately direct-resizes the original
nuScenes image to 1596x1596 with bicubic interpolation.  No crop, padding, or
token pruning is performed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb,
    repeat_kv,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = Path(
    os.environ.get(
        "IMPROMPTU_RUNTIME_ROOT",
        "/iag_ad_vepfs_volc/iag_ad_vepfs_volc/liangfenghe/Impromptu-VLA-runtime",
    )
)
for path in (REPO_ROOT, RUNTIME_ROOT / "runtime"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from impromptu_cuda import DEFAULT_MODEL_PATH, load_processor  # noqa: E402
from nuscenes_mini_eval import (  # noqa: E402
    DEFAULT_ANNOTATION,
    DEFAULT_MEDIA_ROOT,
    multimodal_message,
    parse_waypoints,
    resolve_media,
)
from pruning import (  # noqa: E402
    action_prediction_positions,
    action_to_visual_attention,
    aggregate_visual_attention,
    direct_interpolation_resize,
    heatmap_rgb,
    minmax_normalize,
    score_grid,
    save_attention_tensor,
    top_fraction_mask,
    visual_token_positions,
)
from pruning.scuds_jvp import coordinate_token_indices, freeze_model_parameters  # noqa: E402


DEFAULT_LAYERS = "2,6,10,14,18,22,26,30,34"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_int_list(value: str) -> list[int]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated integer list")
    try:
        parsed = [int(part) for part in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError("layer/sample list contains duplicates")
    return parsed


def cuda_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.to("cuda") if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def reset_rope_state(model: torch.nn.Module) -> None:
    multimodal_model = getattr(model, "model", None)
    if multimodal_model is None or not hasattr(multimodal_model, "rope_deltas"):
        raise RuntimeError("model does not expose Qwen2.5-VL rope_deltas")
    multimodal_model.rope_deltas = None


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def save_numpy(path: Path, value: torch.Tensor | np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array)
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def full_attention_integrity(attention: torch.Tensor) -> dict[str, Any]:
    """Validate finiteness and probability rows without FP32-expanding the tensor."""

    finite = True
    max_row_sum_error = 0.0
    for head in attention[0]:
        finite = finite and bool(torch.isfinite(head).all())
        row_sums = head.sum(dim=-1, dtype=torch.float32)
        max_row_sum_error = max(
            max_row_sum_error,
            float((row_sums - 1.0).abs().max()),
        )
    return {
        "all_finite": finite,
        "max_attention_row_sum_abs_error": max_row_sum_error,
    }


def generate_unpruned(
    model: torch.nn.Module,
    processor: Any,
    inputs: dict[str, Any],
    *,
    max_new_tokens: int,
) -> tuple[torch.Tensor, str, float]:
    reset_rope_state(model)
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
    target_ids = generated[0, inputs["input_ids"].shape[1] :].detach()
    text = processor.decode(
        target_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return target_ids, text, elapsed


def load_observation_model(model_path: Path) -> torch.nn.Module:
    """Load SDPA kernels globally; raw weights are reconstructed only in hooks.

    Loading the whole model in eager mode would materialize the vision
    encoder's 12,996-by-12,996 patch attention at 1596-square input.  SDPA
    keeps normal inference memory efficient, while the selected LLM layer's
    complete matrix is reconstructed explicitly by :func:`attention_capture`.
    """

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    return model.to("cuda")


def attention_capture(layer: torch.nn.Module):
    """Reconstruct one layer's full softmax matrix without changing its output."""

    state: dict[str, Any] = {"attention": None, "calls": 0}

    def pre_hook(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
        state["calls"] += 1
        hidden_states = kwargs.get("hidden_states")
        position_embeddings = kwargs.get("position_embeddings")
        attention_mask = kwargs.get("attention_mask")
        past_key_value = kwargs.get("past_key_value")
        if hidden_states is None or position_embeddings is None:
            raise RuntimeError("attention hook did not receive hidden/position embeddings")
        if past_key_value is not None:
            raise RuntimeError("full teacher attention capture requires use_cache=False")

        batch_size, query_length, _ = hidden_states.shape
        query_states = layer.q_proj(hidden_states)
        key_states = layer.k_proj(hidden_states)
        query_states = query_states.view(
            batch_size, query_length, -1, layer.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            batch_size, query_length, -1, layer.head_dim
        ).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states,
            key_states,
            cos,
            sin,
            layer.rope_scaling["mrope_section"],
        )
        key_states = repeat_kv(key_states, layer.num_key_value_groups)
        weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(layer.head_dim)
        if attention_mask is not None:
            weights = weights + attention_mask[:, :, :, : key_states.shape[-2]]
        else:
            # SDPA represents an all-valid causal mask through ``is_causal``
            # and passes no materialized 4-D tensor to this module. Rebuild
            # the same lower-triangular policy for the saved matrix.
            future = torch.ones(
                (query_length, key_states.shape[-2]),
                dtype=torch.bool,
                device=weights.device,
            ).triu(diagonal=1)
            weights = weights.masked_fill(
                future.view(1, 1, query_length, key_states.shape[-2]),
                torch.finfo(weights.dtype).min,
            )
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )
        # Copy immediately and retain no GPU reference. The original SDPA
        # forward executes after this hook and remains numerically untouched.
        state["attention"] = weights.detach().to("cpu")

    pre_handle = layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    return state, pre_handle


def teacher_inputs(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    target_ids: torch.Tensor,
) -> tuple[dict[str, Any], int]:
    prompt_length = int(inputs["input_ids"].shape[1])
    combined_ids = torch.cat((inputs["input_ids"], target_ids.unsqueeze(0)), dim=1)
    combined_mask = torch.cat(
        (
            inputs["attention_mask"],
            torch.ones(
                (1, target_ids.numel()),
                dtype=inputs["attention_mask"].dtype,
                device=inputs["attention_mask"].device,
            ),
        ),
        dim=1,
    )
    # Compute the expensive 1596-square visual tower once.  All selected LLM
    # layers then observe the exact same unpruned multimodal embeddings.
    with torch.inference_mode():
        embeddings = model.get_input_embeddings()(combined_ids)
        image_embeds = model.model.get_image_features(
            inputs["pixel_values"], inputs["image_grid_thw"]
        )
        position_ids, _rope_deltas = model.model.get_rope_index(
            combined_ids,
            inputs["image_grid_thw"],
            None,
            None,
            combined_mask,
        )
    image_mask = combined_ids == int(model.config.image_token_id)
    if int(image_mask.sum()) != int(image_embeds.shape[0]):
        raise RuntimeError(
            "image placeholder/feature mismatch while caching visual embeddings"
        )
    embeddings = embeddings.masked_scatter(
        image_mask.unsqueeze(-1).expand_as(embeddings),
        image_embeds.to(device=embeddings.device, dtype=embeddings.dtype),
    )
    result = {
        "inputs_embeds": embeddings,
        "attention_mask": combined_mask,
        "position_ids": position_ids,
        "use_cache": False,
        "return_dict": True,
    }
    return result, prompt_length


def make_overlay(
    base: Image.Image,
    grid: torch.Tensor,
    *,
    alpha: float = 0.52,
) -> Image.Image:
    heat = heatmap_rgb(grid).resize(base.size, resample=Image.Resampling.BICUBIC)
    return Image.blend(base.convert("RGB"), heat, float(alpha))


def make_top_overlay(
    base: Image.Image,
    top_mask: torch.Tensor,
    *,
    grid_h: int,
    grid_w: int,
    alpha: float = 0.60,
) -> Image.Image:
    mask_grid = top_mask.float().reshape(int(grid_h), int(grid_w))
    mask_image = Image.fromarray(
        np.uint8(mask_grid.detach().cpu().numpy() * 255.0), mode="L"
    ).resize(base.size, resample=Image.Resampling.NEAREST)
    red = Image.new("RGB", base.size, (235, 30, 30))
    # Blend only selected cells while retaining the original image elsewhere.
    overlay = Image.composite(red, base.convert("RGB"), mask_image)
    return Image.blend(base.convert("RGB"), overlay, float(alpha))


def save_full_attention_overview(path: Path, attention: torch.Tensor) -> None:
    """Save a 768-square head-mean overview of the complete causal matrix."""

    if attention.ndim != 4 or attention.shape[0] != 1:
        raise ValueError("expected full attention [1,heads,query,key]")
    output_size = min(768, int(attention.shape[-1]))
    overview = torch.zeros((output_size, output_size), dtype=torch.float32)
    for head in attention[0]:
        pooled = F.adaptive_avg_pool2d(
            head.float().unsqueeze(0).unsqueeze(0),
            (output_size, output_size),
        )[0, 0]
        overview.add_(pooled / float(attention.shape[1]))
    # Log scaling reveals low-mass causal structure while preserving zeros.
    overview = torch.log1p(overview * float(attention.shape[-1]))
    heatmap_rgb(overview).save(path)


def process_layer(
    model: torch.nn.Module,
    model_inputs: dict[str, Any],
    *,
    layer_index: int,
    prompt_length: int,
    coordinate_indices: list[int],
    visual_positions: torch.Tensor,
    grid_h: int,
    grid_w: int,
    sample_dir: Path,
    resized_image: Image.Image,
    original_image: Image.Image,
    top_fraction: float,
) -> dict[str, Any]:
    layer = model.model.language_model.layers[int(layer_index)]
    state, pre_handle = attention_capture(layer.self_attn)
    try:
        reset_rope_state(model)
        with torch.inference_mode():
            _ = model.model(
                **model_inputs,
                output_attentions=False,
                output_hidden_states=False,
            )
        if state["calls"] != 1 or state["attention"] is None:
            raise RuntimeError(f"layer {layer_index} attention hook calls={state['calls']}")
        full_attention = state["attention"]
    finally:
        pre_handle.remove()
        reset_rope_state(model)
    if full_attention.ndim != 4 or full_attention.shape[0] != 1:
        raise RuntimeError(f"unexpected full attention shape: {tuple(full_attention.shape)}")

    query_positions = action_prediction_positions(prompt_length, coordinate_indices)
    action_visual = action_to_visual_attention(
        full_attention, query_positions, visual_positions.cpu()
    )
    visual_scores = aggregate_visual_attention(action_visual)
    normalized_scores = minmax_normalize(visual_scores)
    top_mask = top_fraction_mask(visual_scores, top_fraction)
    score_map = score_grid(normalized_scores, grid_h, grid_w)

    layer_label = int(layer_index) + 1
    full_path = sample_dir / f"attention_full_layer{layer_label:02d}.pt"
    action_path = sample_dir / f"attention_action_to_visual_layer{layer_label:02d}.npy"
    score_path = sample_dir / f"attention_visual_scores_layer{layer_label:02d}.npy"
    grid_path = sample_dir / f"attention_visual_score_grid_layer{layer_label:02d}.npy"
    top_path = sample_dir / f"attention_top20_mask_layer{layer_label:02d}.npy"
    save_attention_tensor(full_path, full_attention)
    integrity = full_attention_integrity(full_attention)
    if not integrity["all_finite"]:
        raise RuntimeError(f"layer {layer_label} full attention contains non-finite values")
    if integrity["max_attention_row_sum_abs_error"] > 0.02:
        raise RuntimeError(
            f"layer {layer_label} attention row-sum error is too large: {integrity}"
        )
    save_numpy(action_path, action_visual.to(torch.float16))
    save_numpy(score_path, visual_scores.to(torch.float32))
    save_numpy(grid_path, score_map.to(torch.float32))
    save_numpy(top_path, top_mask.to(torch.uint8))

    # Save both the actual square image seen by the model and an original-size
    # copy for convenient side-by-side inspection.
    heat_square = make_overlay(resized_image, score_map)
    top_square = make_top_overlay(resized_image, top_mask, grid_h=grid_h, grid_w=grid_w)
    heat_original = make_overlay(original_image, score_map)
    top_original = make_top_overlay(original_image, top_mask, grid_h=grid_h, grid_w=grid_w)
    heat_square.save(sample_dir / f"saliency_square_layer{layer_label:02d}.png")
    top_square.save(sample_dir / f"saliency_top20_square_layer{layer_label:02d}.png")
    heat_original.save(sample_dir / f"saliency_original_aspect_layer{layer_label:02d}.png")
    top_original.save(sample_dir / f"saliency_top20_original_aspect_layer{layer_label:02d}.png")
    attention_overview_path = sample_dir / f"attention_full_overview_layer{layer_label:02d}.png"
    save_full_attention_overview(attention_overview_path, full_attention)

    metadata = {
        "layer_index_zero_based": int(layer_index),
        "layer_number_one_based": layer_label,
        "attention_shape_saved": list(full_attention.shape),
        "attention_source_dtype": str(full_attention.dtype),
        "attention_saved_dtype": "exact source dtype in atomic torch .pt tensor",
        "attention_semantics": "full causal decoder self-attention softmax [batch,heads,all_queries,all_keys]; unaggregated",
        "attention_integrity": {
            **integrity,
            "file_size_bytes": full_path.stat().st_size,
            "sha256": sha256_file(full_path),
        },
        "query_positions": query_positions.tolist(),
        "coordinate_target_token_indices": [int(v) for v in coordinate_indices],
        "visual_positions": visual_positions.cpu().tolist(),
        "action_to_visual_shape": list(action_visual.shape),
        "mean_action_attention_mass_on_visual_tokens": float(
            action_visual.float().sum(dim=-1).mean()
        ),
        "visual_score_count": int(visual_scores.numel()),
        "top_fraction": float(top_fraction),
        "top_count": int(top_mask.sum()),
        "grid_hw": [int(grid_h), int(grid_w)],
        "files": {
            "full_attention": full_path.name,
            "full_attention_overview": attention_overview_path.name,
            "action_to_visual_attention": action_path.name,
            "visual_scores": score_path.name,
            "visual_score_grid": grid_path.name,
            "top20_mask": top_path.name,
            "saliency_square": f"saliency_square_layer{layer_label:02d}.png",
            "saliency_top20_square": f"saliency_top20_square_layer{layer_label:02d}.png",
            "saliency_original_aspect": f"saliency_original_aspect_layer{layer_label:02d}.png",
            "saliency_top20_original_aspect": f"saliency_top20_original_aspect_layer{layer_label:02d}.png",
        },
    }
    atomic_json(sample_dir / f"layer{layer_label:02d}.json", metadata)
    del full_attention, action_visual, visual_scores, normalized_scores, score_map, top_mask
    gc.collect()
    torch.cuda.empty_cache()
    return metadata


def build_sample_inputs(
    processor: Any,
    row: dict[str, Any],
    image: Image.Image,
) -> dict[str, Any]:
    prompt = processor.apply_chat_template(
        multimodal_message(row["messages"][0]["content"], image),
        tokenize=False,
        add_generation_prompt=True,
    )
    return cuda_inputs(
        processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--media-root", type=Path, default=DEFAULT_MEDIA_ROOT)
    parser.add_argument("--sample-indices", type=parse_int_list, default=[0])
    parser.add_argument("--layers", type=parse_int_list, default=parse_int_list(DEFAULT_LAYERS))
    parser.add_argument("--resize-size", type=int, default=1596)
    parser.add_argument("--top-fraction", type=float, default=0.20)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--min-free-gib", type=float, default=12.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    free_bytes, _ = torch.cuda.mem_get_info()
    free_gib = free_bytes / 1024**3
    if free_gib < float(args.min_free_gib):
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB GPU memory free; require {args.min_free_gib:.2f} GiB"
        )
    if args.resize_size <= 0 or args.resize_size % 28 != 0:
        raise ValueError("resize-size must be a positive multiple of 28")
    if not 0 < args.top_fraction <= 1:
        raise ValueError("top-fraction must be in (0,1]")
    rows = json.loads(args.annotation.read_text(encoding="utf-8"))
    for sample_index in args.sample_indices:
        if sample_index < 0 or sample_index >= len(rows):
            raise ValueError(f"sample index {sample_index} is outside 0..{len(rows)-1}")
    processor = load_processor(args.model_path)
    processor.tokenizer.padding_side = "left"
    model = load_observation_model(args.model_path)
    freeze_model_parameters(model)
    model.eval()
    layer_count = len(model.model.language_model.layers)
    for layer_number in args.layers:
        if not 1 <= layer_number <= layer_count:
            raise ValueError(f"layer number {layer_number} outside 1..{layer_count}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "created_at": utc_now(),
        "experiment": "layerwise_attention_observation_no_pruning",
        "branch_expected": "exp/layerwise-attention-1596",
        "input_protocol": {
            "source": "nuScenes camera image",
            "direct_resize": [int(args.resize_size), int(args.resize_size)],
            "interpolation": "PIL.Image.Resampling.BICUBIC",
            "aspect_ratio_preserving": False,
            "crop": False,
            "padding": False,
            "effective_stride": 28,
        },
        "layers_one_based": [int(v) for v in args.layers],
        "sample_indices": [int(v) for v in args.sample_indices],
        "top_fraction": float(args.top_fraction),
        "full_attention_saved": True,
        "attention_storage": "per-layer exact atomic torch tensor [batch,heads,query,key]; action-to-visual NumPy float16 sidecar",
        "no_pruning": True,
        "model_path": str(args.model_path),
    }
    atomic_json(args.output_dir / "run_metadata.json", run_metadata)
    summaries: list[dict[str, Any]] = []

    for sample_index in args.sample_indices:
        row = rows[int(sample_index)]
        sample_dir = args.output_dir / f"sample_{int(sample_index):04d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        image_path = resolve_media(args.media_root, row["images"][0])
        with Image.open(image_path) as opened:
            original_image = opened.convert("RGB").copy()
        resized_image = direct_interpolation_resize(original_image, args.resize_size)
        inputs = build_sample_inputs(processor, row, resized_image)
        grid = inputs["image_grid_thw"].detach().cpu().tolist()
        image_token_id = int(model.config.image_token_id)
        visual_positions = visual_token_positions(
            inputs["input_ids"],
            image_token_id=image_token_id,
            attention_mask=inputs.get("attention_mask"),
        )
        expected_grid = [1, args.resize_size // 14, args.resize_size // 14]
        if grid != [expected_grid]:
            raise RuntimeError(f"unexpected image_grid_thw {grid}, expected {[expected_grid]}")
        expected_visual = (args.resize_size // 28) ** 2
        if int(visual_positions.numel()) != expected_visual:
            raise RuntimeError(
                f"expected {expected_visual} visual tokens, got {visual_positions.numel()}"
            )

        target_ids, target_text, generation_s = generate_unpruned(
            model, processor, inputs, max_new_tokens=args.max_new_tokens
        )
        parsed, parse_error = parse_waypoints(target_text)
        if parsed is None:
            raise RuntimeError(f"sample {sample_index} self generation is not parseable: {parse_error}")
        _, coordinate_indices = coordinate_token_indices(processor.tokenizer, target_ids)
        teacher, prompt_length = teacher_inputs(model, inputs, target_ids)
        sample_meta = {
            "sample_index": int(sample_index),
            "sample_id": row.get("id"),
            "image": row["images"][0],
            "image_path": str(image_path),
            "original_size_wh": list(original_image.size),
            "model_input_size_wh": list(resized_image.size),
            "image_grid_thw": grid,
            "visual_token_count": int(visual_positions.numel()),
            "prompt_length": int(prompt_length),
            "target_length": int(target_ids.numel()),
            "teacher_sequence_length": int(teacher["inputs_embeds"].shape[1]),
            "target_text": target_text,
            "target_waypoints": parsed,
            "coordinate_target_token_indices": [int(v) for v in coordinate_indices],
            "generation_s": float(generation_s),
        }
        atomic_json(sample_dir / "sample_metadata.json", sample_meta)
        save_numpy(sample_dir / "prompt_input_ids.npy", inputs["input_ids"].detach().cpu())
        save_numpy(sample_dir / "target_ids.npy", target_ids.detach().cpu())
        save_numpy(sample_dir / "visual_positions.npy", visual_positions.detach().cpu())
        save_numpy(sample_dir / "action_query_positions.npy", action_prediction_positions(prompt_length, coordinate_indices))

        layer_reports = []
        for layer_number in args.layers:
            report = process_layer(
                model,
                teacher,
                layer_index=int(layer_number) - 1,
                prompt_length=prompt_length,
                coordinate_indices=coordinate_indices,
                visual_positions=visual_positions,
                grid_h=args.resize_size // 28,
                grid_w=args.resize_size // 28,
                sample_dir=sample_dir,
                resized_image=resized_image,
                original_image=original_image,
                top_fraction=args.top_fraction,
            )
            layer_reports.append(report)
            print(
                json.dumps(
                    {
                        "sample_index": int(sample_index),
                        "layer": int(layer_number),
                        "attention_shape": report["attention_shape_saved"],
                        "action_to_visual_shape": report["action_to_visual_shape"],
                        "top_count": report["top_count"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        sample_meta["layers"] = layer_reports
        atomic_json(sample_dir / "sample_metadata.json", sample_meta)
        summaries.append(
            {
                "sample_index": int(sample_index),
                "sample_id": row.get("id"),
                "visual_tokens": int(visual_positions.numel()),
                "teacher_sequence_length": int(teacher["inputs_embeds"].shape[1]),
                "layers": [int(v) for v in args.layers],
                "parse_ok": True,
            }
        )
        del teacher, inputs, target_ids
        gc.collect()
        torch.cuda.empty_cache()

    atomic_json(args.output_dir / "summary.json", {"run": run_metadata, "samples": summaries})
    print(json.dumps({"output_dir": str(args.output_dir), "samples": summaries}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
