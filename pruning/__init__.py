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
]
