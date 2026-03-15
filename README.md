# PROSIT 2: Driver-Assistance Vision Module

A low-cost, high-reliability perception pipeline for the **Department of Urban Roads (DUR), Ghana**, designed for deployment on mid-range Android smartphones. The project addresses **visual domain shift**: models trained on European or American road data are adapted and evaluated for Ghanaian conditions (informal speed bumps, faded markings, trotros/okadas, dust, vibration).

**Course:** ICS555: Computer Vision | **Institution:** Ashesi University  
**Author:** Kwame Adaboh | **Group 6**

---

## Overview

The pipeline has three main components:

- **Sprint 1 – Road segmentation:** U-Net binary road vs non-road segmentation with domain-inspired augmentations; baseline vs domain-augmented training; evaluation on clean (CamVid) and Ghana footage.
- **Sprint 2 – Object detection:** Custom grid-based detection head (YOLO-style) with manual objectness, classification, and localisation losses and from-scratch NMS; 8 domain-relevant classes; trained on human-labelled Udacity data; evaluation and visualisation on Udacity and Ghana.
- **Sprint 3 – Failure mining:** CLIP-based VLM to mine hard-negative frames from unlabelled video; build a mined dataset; retrain detection and compare before/after mAP and visualisations.

---

## Repository structure

| Path | Description |
|------|--------------|
| `config/` | Sprint 2/3 config: paths, class names, hyperparameters, NMS and VLM settings |
| `train/` | Sprint 2 detection training (`train_sprint2.py`) with resume and mid-training eval/vis |
| `eval/` | Detection evaluation (mAP@0.5) |
| `visualize/` | Detection visualisation scripts |
| `load/` | PyTorch detection dataset and data loaders (Udacity + optional Sprint 3 mined set) |
| `transform/` | Data prep: Udacity COCO→detection splits, Ghana DINO annotations, SAM mask pipeline, etc. |
| `extract/` | Frame extraction from video, purge unlabeled features |
| `sprint3/` | VLM failure mining (`vlm_mine_failures.py`) and mined dataset builder |
| `report/` | LaTeX report (`prosit2_report.tex`), figures, and architecture diagrams |

Root-level modules: `unet.py` (Sprint 1 segmentation), `detection_head.py`, `detection_losses.py`, `nms.py`.

---

## Setup

- **Python 3.8+**, **PyTorch**, and common ML libs (see imports in `train/train_sprint2.py`, `unet.py`, `sprint3/vlm_mine_failures.py`).
- Sprint 3 mining uses `transformers` (CLIP).
- Paths and data dirs are set in `config/sprint2_config.py` and `config/sprint3_config.py`. Create the expected dirs or point config to your data.

---

## Quick start

**Sprint 1 – Segmentation (baseline + domain-augmented, IoU comparison):**

```bash
python unet.py --phase sprint1 --save_results sprint1_results.json
```

**Sprint 2 – Detection data (Udacity 10k, 70/20/10 split):**

```bash
python transform/create_detection_from_udacity_coco.py
```

**Sprint 2 – Train detection (optional: load Sprint 1 seg checkpoint, resume, eval every 2 epochs):**

```bash
python train/train_sprint2.py --ckpt-seg checkpoints/sprint1_best_segmentation.pth --epochs 40 --eval-every 2
python train/train_sprint2.py --resume checkpoints_sprint2/sprint2_detection_latest.pth --epochs 40
```

**Sprint 2 – Evaluate and visualise:**

```bash
python eval/eval_detection.py --ckpt checkpoints_sprint2/sprint2_detection_latest.pth
python eval/eval_detection.py --ckpt ... --image-dir ./data/ghana_detection/feature --annotations-dir ./data/ghana_detection/annotations
python visualize/visualise_detections.py --ckpt ... --out-dir outputs/compare_ghana --image-dir ... --annotations-dir ...
```

**Sprint 3 – Mine failures, build mined set, retrain:**

```bash
python sprint3/vlm_mine_failures.py --frame-dir ./data/ghana_detection/feature
python sprint3/build_mined_dataset.py
python train/train_sprint2.py --resume checkpoints_sprint2/sprint2_detection_latest.pth
```

See `sprint3/README.md` for the full Sprint 3 workflow and optional DINO pseudo-labelling.

---

## Report

The LaTeX report is in `report/`. Build the PDF:

```bash
cd report && pdflatex prosit2_report.tex && pdflatex prosit2_report.tex
```

Figures, title-page logo, and architecture diagrams are documented in `report/README.md`.

---

## License and reference

- **Repository:** [https://github.com/kwame121/vision-prosit-2](https://github.com/kwame121/vision-prosit-2)
- Project brief: PROSIT 2, Department of Urban Roads (DUR), Ghana; autonomous driving perception, road safety, embedded vision, African visual domain shift.
