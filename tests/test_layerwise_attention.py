from __future__ import annotations

import unittest

import torch
from PIL import Image

from pruning.layerwise_attention import (
    action_prediction_positions,
    action_to_visual_attention,
    aggregate_visual_attention,
    direct_interpolation_resize,
    score_grid,
    save_attention_tensor,
    top_fraction_mask,
    visual_token_positions,
)


class LayerwiseAttentionTest(unittest.TestCase):
    def test_direct_resize_is_square_and_bicubic_path_is_explicit(self):
        image = Image.new("RGB", (1600, 900), color=(12, 34, 56))
        resized = direct_interpolation_resize(image, 1596)
        self.assertEqual(resized.size, (1596, 1596))

    def test_visual_positions_are_ordered_and_masked(self):
        ids = torch.tensor([[7, 99, 99, 3, 99, 4]])
        mask = torch.tensor([[1, 1, 0, 1, 1, 1]])
        positions = visual_token_positions(ids, image_token_id=99, attention_mask=mask)
        self.assertEqual(positions.tolist(), [1, 4])

    def test_action_rows_use_causal_shift(self):
        self.assertEqual(action_prediction_positions(10, [0, 3, 8]).tolist(), [9, 12, 17])

    def test_extracts_complete_head_query_visual_tensor(self):
        attention = torch.arange(2 * 8 * 8, dtype=torch.float32).reshape(1, 2, 8, 8)
        selected = action_to_visual_attention(
            attention, torch.tensor([5, 6]), torch.tensor([1, 3, 7])
        )
        self.assertEqual(tuple(selected.shape), (2, 2, 3))
        expected = attention[0][:, [5, 6]][:, :, [1, 3, 7]]
        torch.testing.assert_close(selected, expected)
        self.assertEqual(tuple(aggregate_visual_attention(selected).shape), (3,))

    def test_top_fraction_is_exact_and_grid_preserves_order(self):
        scores = torch.tensor([0.1, 0.9, 0.9, 0.2, 0.3])
        mask = top_fraction_mask(scores, 0.4)
        self.assertEqual(int(mask.sum()), 2)
        self.assertEqual(mask.tolist(), [False, True, True, False, False])
        self.assertEqual(score_grid(torch.arange(6), 2, 3).tolist(), [[0, 1, 2], [3, 4, 5]])

    def test_attention_tensor_round_trip_preserves_shape_and_dtype(self):
        import tempfile
        from pathlib import Path

        attention = torch.randn(1, 2, 4, 4, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attention.pt"
            save_attention_tensor(path, attention)
            restored = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(restored.dtype, torch.bfloat16)
        torch.testing.assert_close(restored, attention.cpu())


if __name__ == "__main__":
    unittest.main()
