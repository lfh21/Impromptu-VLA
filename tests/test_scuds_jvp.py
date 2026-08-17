from __future__ import annotations

import unittest

import torch

from pruning.scuds_jvp import (
    apply_visual_gates,
    build_compaction_keep_indices,
    coordinate_token_indices,
    hutchinson_gate_importance,
    planning_coordinate_spans,
    select_topk_visual_positions,
    teacher_coordinate_log_probs,
)


class CharacterTokenizer:
    def decode(self, ids, **_kwargs):
        return "".join(chr(int(value)) for value in ids)


class ScudsJvpTest(unittest.TestCase):
    def test_visual_gates_leave_nonvisual_tokens_unchanged(self):
        hidden = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
        positions = torch.tensor([1, 4])
        gates = torch.tensor([[0.0, 0.5]], requires_grad=True)
        result = apply_visual_gates(hidden, positions, gates)
        torch.testing.assert_close(result[0, 0], hidden[0, 0])
        torch.testing.assert_close(result[0, 1], torch.zeros(4))
        torch.testing.assert_close(result[0, 4], hidden[0, 4] * 0.5)
        torch.testing.assert_close(result[0, 5], hidden[0, 5])

    def test_hutchinson_recovers_diagonal_jacobian_energy(self):
        gates = torch.ones((1, 3), requires_grad=True)
        weights = torch.tensor([[2.0, -3.0, 4.0]])
        outputs = gates * weights
        importance = hutchinson_gate_importance(
            outputs,
            gates,
            num_probes=4,
            seed=7,
            normalize_by_output_dim=False,
        )
        torch.testing.assert_close(importance, weights.square())

    def test_coordinate_tokens_cover_exactly_twelve_numbers(self):
        text = (
            "answer <PLANNING>[0, 1.], [-2.5, +3e-1], [4,5], "
            "[6,7], [8,9], [10,11]</PLANNING> tail"
        )
        spans = planning_coordinate_spans(text)
        self.assertEqual(len(spans), 12)
        decoded, indices = coordinate_token_indices(
            CharacterTokenizer(), torch.tensor([ord(value) for value in text])
        )
        self.assertEqual(decoded, text)
        selected_text = "".join(decoded[index] for index in indices)
        for expected in ("0", "1", "-2.5", "+3e-1", "10", "11"):
            self.assertIn(expected, selected_text)

    def test_explanatory_time_numbers_are_not_coordinate_targets(self):
        text = (
            "<PLANNING>next 3 seconds sampled at 0.5-second intervals: "
            "[0,0], [1,1], [2,2], [3,3], [4,4], [5,5]</PLANNING>"
        )
        decoded, indices = coordinate_token_indices(
            CharacterTokenizer(), [ord(value) for value in text]
        )
        selected = "".join(decoded[index] for index in indices)
        self.assertEqual(selected, "001122334455")

    def test_teacher_log_probs_use_causal_shift(self):
        logits = torch.zeros((1, 7, 5))
        targets = torch.tensor([[1, 3]])
        logits[0, 4, 1] = 5.0
        logits[0, 5, 3] = 7.0
        values = teacher_coordinate_log_probs(
            logits,
            targets,
            prompt_length=5,
            target_token_indices=[0, 1],
        )
        expected = torch.stack(
            (
                torch.log_softmax(logits[0, 4], dim=-1)[1],
                torch.log_softmax(logits[0, 5], dim=-1)[3],
            )
        ).unsqueeze(0)
        torch.testing.assert_close(values, expected)

    def test_topk_is_exact_deterministic_and_sequence_ordered(self):
        importance = torch.tensor([0.5, 0.9, 0.9, 0.1])
        positions = torch.tensor([3, 4, 5, 6])
        selected_positions, selected_indices = select_topk_visual_positions(
            importance, positions, 2
        )
        self.assertEqual(selected_positions.tolist(), [4, 5])
        self.assertEqual(selected_indices.tolist(), [1, 2])

    def test_keep_indices_preserve_all_nonvisual_tokens(self):
        keep = build_compaction_keep_indices(
            8,
            torch.tensor([2, 3, 4, 5]),
            torch.tensor([3, 5]),
        )
        self.assertEqual(keep.tolist(), [0, 1, 3, 5, 6, 7])


if __name__ == "__main__":
    unittest.main()
