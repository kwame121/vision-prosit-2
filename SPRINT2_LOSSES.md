# Sprint 2: Detection loss formulation

Losses are implemented in `detection_losses.py` and combined in `DetectionLoss`.

## Per-term definitions

### Objectness loss (L_obj)

Binary cross-entropy on the objectness logits vs. target (0 or 1 per cell):

- **Prediction:** `pred_obj` shape `(B, 1, H, W)` (logits).
- **Target:** `target_obj` shape `(B, 1, H, W)`, values in `{0, 1}`.
- **Formula:**  
  `L_obj = mean over all cells of BCE_with_logits(pred_obj, target_obj)`  
  with `BCE_with_logits(p, t) = -[t*log(sigmoid(p)) + (1-t)*log(1-sigmoid(p))]`.

Cells that contain the center of a GT box have `target_obj = 1`; all others have `0`.

---

### Classification loss (L_cls)

Cross-entropy over the 8 classes, only at cells that have a positive object (`mask = 1`):

- **Prediction:** `pred_cls` shape `(B, C, H, W)` with `C = 8`.
- **Target:** `target_cls` shape `(B, H, W)`, integer class index in `[0, C-1]` where `mask = 1`.
- **Formula:**  
  `L_cls = mean over positive cells of CE(pred_cls[i,j], target_cls[i,j])`.  
  Cells with `mask = 0` are ignored.

---

### Localization loss (L_loc)

Smooth L1 between predicted and target box parameters, only at positive cells:

- **Prediction:** `pred_box` shape `(B, 4, H, W)` in `[0, 1]` (cx, cy, w, h normalized).
- **Target:** `target_box` shape `(B, 4, H, W)` in `[0, 1]` (same format).
- **Mask:** `mask` shape `(B, 1, H, W)`; only cells with `mask = 1` contribute.
- **Formula:**  
  `L_loc = sum over positive cells of smooth_l1(pred_box, target_box)) / (number of positive cells)`,  
  where `smooth_l1(x, y) = 0.5*(x-y)^2` if `|x-y| < 1`, else `|x-y| - 0.5`.

---

## Combined loss

`L = lambda_obj * L_obj + lambda_cls * L_cls + lambda_loc * L_loc`

Default weights (from `sprint2_config.py`):  
`lambda_obj = 1.0`, `lambda_cls = 1.0`, `lambda_loc = 2.0`.

---

## Target construction

Grid targets are built in `dataset_detection.py`: for each GT box (x1, y1, x2, y2) and class id, the cell containing the box center is assigned:

- `target_obj[i,j] = 1`
- `target_cls[i,j] = class_id`
- `target_box[:,i,j] = (cx_norm, cy_norm, w_norm, h_norm)` in [0, 1]
- `mask[i,j] = 1`

If multiple GTs fall in the same cell, the last one overwrites (one object per cell).
