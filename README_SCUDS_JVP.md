# SCUDS-JVP for Impromptu-VLA

This branch contains an initial GT-free visual-token pruning adaptation for
the official Qwen2.5-VL Impromptu-VLA checkpoint.

The prototype first generates the unpruned `<PLANNING>` answer. It then uses
that answer as a self target, teacher-forces it, selects only waypoint
coordinate token log-probabilities, and estimates their Jacobian column norms
with respect to scalar gates on the 336 visual tokens at decoder layer 3.
Exact Top-K selection feeds a real compact sequence to decoder layers 3 and
later while preserving original multimodal position values.

Run one sample from the isolated runtime environment:

```bash
source /iag_ad_vepfs_volc/iag_ad_vepfs_volc/liangfenghe/Impromptu-VLA-runtime/bin/activate.sh
cd /iag_ad_vepfs_volc/iag_ad_vepfs_volc/liangfenghe/Impromptu-VLA
python -u scripts/run_scuds_jvp_sample.py \
  --sample-index 0 \
  --retain-visual-tokens 256 \
  --hutchinson-probes 8 \
  --output /iag_ad_vepfs_volc/iag_ad_vepfs_volc/liangfenghe/Impromptu-VLA-runtime/artifacts/scuds_jvp/sample0_k256_r8.json
```

Run CPU-only tests with the standard library:

```bash
python -m unittest discover -s tests -p 'test_*scuds*.py' -v
python -m unittest tests.test_qwen2_5_vl_compaction -v
```

This is an online-teacher research prototype. It is not yet a deployable
SCUDS scorer and its teacher time must never be included as inference speedup.
Trajectory ground truth is used only for post-generation evaluation, not for
token selection.
