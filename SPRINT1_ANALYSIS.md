# Sprint 1: Visual domain shift – brief analysis

## 1. Visual conditions that caused failure on Ghanaian footage

- **Shadows and uneven lighting**: Model trained on clean developed-road imagery learns brightness/contrast statistics that do not match Ghanaian conditions; shadows are misclassified as road edges or non-road.
- **Dust and haze**: Dusty or hazy atmosphere changes color and contrast; the model confuses dusty asphalt with non-road or fails to segment the drivable surface.
- **Motion blur and vibration**: Dashboard footage introduces blur and camera shake; the model has not seen these during training and segmentation degrades.
- **Informal road structure and texture**: Uneven surfaces, lack of clear lane markings, and different surface textures lead to superficial cues (e.g. lane lines) failing; the model does not generalize to “road” as a semantic class.

## 2. Domain-inspired augmentations added

- **RandomBrightnessContrast / RandomGamma**: Simulate shadows and uneven lighting.
- **GaussianBlur / MotionBlur**: Simulate vibration and motion blur.
- **GaussNoise**: Simulate sensor noise and dust-induced grain.
- **RandomFog**: Simulate haze and dust in the atmosphere.

These are applied on top of the standard geometric augmentations (resize, rotate, flips) so that the model sees Ghana-like conditions during training.

## 3. How robustness was recovered

- **Baseline**: Train on clean data only; evaluate on clean val/test and on Ghana. Record IoU on each domain to quantify degradation on Ghana.
- **Domain-augmented training**: Retrain (from scratch) on the same clean data but with the domain-inspired augmentation pipeline above. Evaluate again on clean val/test and Ghana.
- **Result**: The comparison table (baseline vs domain-augmented) shows Clean Val IoU, Clean Test IoU, and Ghana IoU. Robustness is recovered when Ghana IoU increases after domain-augmented training while clean performance remains acceptable; the brief analysis above explains which conditions caused failure and how the chosen augmentations address them.

## 4. Running the experiments

- **Full Sprint 1 deliverables (one run)**:  
  `python unet.py --phase sprint1 --save_results sprint1_results.json`  
  Trains baseline then domain-augmented, prints IoU comparison table, saves segmentation samples for both, and writes combined metrics to JSON.

- **Individual phases**:  
  - **Baseline**: `python unet.py --phase baseline`  
  - **Domain-augmented**: `python unet.py --phase domain`  
  - **Eval only** (e.g. after training): `python unet.py --phase eval_only --ckpt ./checkpoints/unet-baseline-best.pth`
- **Save metrics**: Add `--save_results results.json` to dump IoU/loss to JSON.
- Segmentation samples are written to `./outputs/sprint1_segmentation/`.
