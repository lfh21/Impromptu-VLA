from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from pruning.qwen2_5_vl_compaction import Qwen25VLTokenCompactor


class RecordingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden_states, **kwargs):
        self.calls.append(
            {
                "hidden": hidden_states.detach().clone(),
                "attention_mask": kwargs.get("attention_mask"),
                "position_ids": kwargs.get("position_ids"),
                "cache_position": kwargs.get("cache_position"),
                "position_embeddings": kwargs.get("position_embeddings"),
            }
        )
        return (hidden_states,)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="eager")
        language_model = nn.Module()
        language_model.layers = nn.ModuleList([RecordingLayer() for _ in range(4)])
        self.model = nn.Module()
        self.model.language_model = language_model


def layer_kwargs(length: int):
    return {
        "attention_mask": torch.arange(length * length).reshape(1, 1, length, length),
        "position_ids": torch.stack(
            [torch.arange(length), torch.arange(length) + 100, torch.arange(length) + 200]
        ).unsqueeze(1),
        "cache_position": torch.arange(length),
        "position_embeddings": (
            torch.arange(3 * length * 2).reshape(3, 1, length, 2),
            torch.arange(3 * length * 2).reshape(3, 1, length, 2) + 500,
        ),
    }


class CompactionTest(unittest.TestCase):
    def test_prefill_gathers_all_sequence_aligned_state_once(self):
        model = ToyModel()
        hidden = torch.arange(8 * 2).reshape(1, 8, 2).float()
        compactor = Qwen25VLTokenCompactor(
            model,
            boundary_layer=2,
            original_prompt_length=8,
            visual_positions=torch.tensor([2, 3, 4, 5]),
            selected_visual_positions=torch.tensor([3, 5]),
        )
        with compactor:
            output = hidden
            for layer in model.model.language_model.layers[2:]:
                output = layer(output, **layer_kwargs(8 if output.shape[1] == 8 else 6))[0]

        keep = torch.tensor([0, 1, 3, 5, 6, 7])
        self.assertEqual(output.shape, (1, 6, 2))
        torch.testing.assert_close(output, hidden.index_select(1, keep))
        boundary_call = model.model.language_model.layers[2].calls[0]
        self.assertEqual(boundary_call["attention_mask"].shape, (1, 1, 6, 6))
        self.assertEqual(boundary_call["position_ids"].shape, (3, 1, 6))
        self.assertEqual(boundary_call["cache_position"].tolist(), keep.tolist())
        self.assertEqual(boundary_call["position_embeddings"][0].shape, (3, 1, 6, 2))
        suffix_call = model.model.language_model.layers[3].calls[0]
        self.assertEqual(suffix_call["hidden"].shape, (1, 6, 2))
        self.assertTrue(compactor.report.real_compact_sequence)
        self.assertEqual(compactor.report.pruned_visual_tokens, 2)

    def test_decode_mask_keeps_compact_prompt_and_generated_keys(self):
        model = ToyModel()
        compactor = Qwen25VLTokenCompactor(
            model,
            boundary_layer=2,
            original_prompt_length=8,
            visual_positions=torch.tensor([2, 3, 4, 5]),
            selected_visual_positions=torch.tensor([3, 5]),
        )
        attention_mask = torch.arange(10).reshape(1, 1, 1, 10).float()
        kwargs = {
            "attention_mask": attention_mask,
            "position_ids": torch.tensor([[[9]], [[109]], [[209]]]),
            "cache_position": torch.tensor([9]),
            "position_embeddings": (
                torch.ones((3, 1, 1, 2)),
                torch.zeros((3, 1, 1, 2)),
            ),
        }
        hidden = torch.ones((1, 1, 2))
        with compactor:
            output = hidden
            for layer in model.model.language_model.layers[2:]:
                output = layer(output, **kwargs)[0]
        expected_keys = torch.tensor([0, 1, 3, 5, 6, 7, 8, 9])
        recorded = model.model.language_model.layers[2].calls[0]["attention_mask"]
        self.assertEqual(recorded.shape, (1, 1, 1, 8))
        torch.testing.assert_close(recorded.flatten(), expected_keys.float())
        self.assertEqual(output.shape, (1, 1, 2))
        self.assertEqual(compactor.report.decode_calls, 1)


if __name__ == "__main__":
    unittest.main()
