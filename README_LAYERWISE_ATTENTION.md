# Layer-wise attention observation at 1596 x 1596

This branch contains a no-pruning observation study for Impromptu-VLA. It
directly interpolates each nuScenes front-camera image to `1596 x 1596`
(bicubic, no crop and no padding), which produces a Qwen2.5-VL image grid of
`[1, 114, 114]` and `3249` post-merger visual tokens.

The driver first performs ordinary unpruned generation. It then teacher-forces
that exact self-generated answer and runs one decoder layer at a time. The
selected layer's complete causal self-attention tensor is saved as an atomic
PyTorch file with shape `[1, 16, L, L]` and the original BF16 dtype. A sidecar
contains the action-coordinate-query to all-visual-token slice, a Top-20%
score map, and heatmaps. No token is removed, masked, or gathered during this
experiment.

The default observation layers are 1-based `2,6,10,14,18,22,26,30,34`.
Coordinates are the twelve numeric tokens in the generated six-waypoint
`<PLANNING>` answer. For a layer `k`, the most important files are:

```text
attention_full_layer{k:02d}.pt
attention_action_to_visual_layer{k:02d}.npy
saliency_square_layer{k:02d}.png
saliency_top20_square_layer{k:02d}.png
layer{k:02d}.json
```

The `.pt` file is the authoritative complete matrix and can be loaded with:

```python
matrix = torch.load(path, map_location="cpu", weights_only=True)
# matrix.shape == (1, 16, sequence_length, sequence_length)
```

Example on dev3-35:

```bash
source /iag_ad_vepfs_volc/iag_ad_vepfs_volc/liangfenghe/Impromptu-VLA-runtime/bin/activate.sh
python -u scripts/observe_layerwise_attention.py \
  --sample-indices 70,115 \
  --layers 2,6,10,14,18,22,26,30,34 \
  --output-dir /iag_ad_vepfs_volc/iag_ad_vepfs_volc/liangfenghe/Impromptu-VLA-runtime/artifacts/layerwise_attention_1596_scene70_115
```

The full matrices are intentionally written one layer at a time. A single
layer at this protocol is roughly 410 MiB, so retaining all layers in GPU
memory would be unsafe. The script validates finite values, attention row
normalization, file SHA-256, token-grid shape, and unpruned six-waypoint parse
success before reporting completion.

This is an observation/diagnostic study. Attention weight is not by itself a
causal proof of token utility, and the heatmaps do not establish pruning
quality or speedup. Any later pruning experiment must use a matched
preprocessing and evaluation contract.
