"""Visual-token pruning utilities for Impromptu-VLA experiments."""

from .qwen2_5_vl_compaction import Qwen25VLTokenCompactor
from .scuds_jvp import (
    SCUDS_JVP_TEACHER_TARGET,
    apply_visual_gates,
    build_compaction_keep_indices,
    coordinate_token_indices,
    freeze_model_parameters,
    gated_decoder_layer,
    hutchinson_gate_importance,
    select_topk_visual_positions,
    teacher_coordinate_log_probs,
)
from .layerwise_attention import (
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

__all__ = [
    "Qwen25VLTokenCompactor",
    "SCUDS_JVP_TEACHER_TARGET",
    "apply_visual_gates",
    "build_compaction_keep_indices",
    "coordinate_token_indices",
    "freeze_model_parameters",
    "gated_decoder_layer",
    "hutchinson_gate_importance",
    "select_topk_visual_positions",
    "teacher_coordinate_log_probs",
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
