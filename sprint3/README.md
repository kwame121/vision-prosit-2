# Sprint 3: VLM-assisted failure mining

Mine hard-negative frames from unlabelled video using image–text similarity (CLIP), then build a detection dataset and optionally retrain.

## Dependencies

- `transformers` (for CLIP)
- `torch`, `PIL`, `tqdm` (already used in Sprint 2)

## Workflow

1. **Mine frames** (e.g. Ghana feature dir):
   ```bash
   python sprint3/vlm_mine_failures.py --frame-dir ./data/ghana_detection/feature
   ```
   Use `--limit 500` for a quick run. Output: `data/detection/sprint3_mined/catalogue.jsonl`.

2. **Build dataset** (copy/symlink images + empty annotations):
   ```bash
   python sprint3/build_mined_dataset.py
   ```

3. **Optional – add DINO pseudo-labels** (so mined set has boxes for retraining):
   ```bash
   python transform/ghana_detection_annotations.py --feature-dir ./data/detection/sprint3_mined/images --annotations-dir ./data/detection/sprint3_mined/annotations
   ```

4. **Retrain** detection; the loader includes the mined set automatically:
   ```bash
   python train/train_sprint2.py --resume checkpoints_sprint2/sprint2_detection_latest.pth
   ```

5. Compare mAP and visualisations before/after for the Failure Analysis Report.

## Config

Edit `config/sprint3_config.py` to change prompts, score threshold, max frames per prompt, or paths.
