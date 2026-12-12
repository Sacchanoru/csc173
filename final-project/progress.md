# CSC173 Deep Computer Vision Project Progress Report

**Student:** Zjann Henry Cuajotor, [ID]  
**Date:** [Progress Submission Date]  
**Repository:** [https://github.com/Sacchanoru/csc173](https://github.com/Sacchanoru/csc173) (project folder: `final-project/`)  
**Project:** Explainable Video Game Screenshot Classification: Is the Model Recognizing the Game or Just Its HUD?

## 📊 Current Status

| Milestone                                             | Status         | Notes                                                        |
| ----------------------------------------------------- | -------------- | ------------------------------------------------------------ |
| Environment setup                                     | ✅ Completed   | PyTorch with CUDA on an RTX 4050 Laptop GPU (6 GB)           |
| Dataset preparation                                   | ✅ Completed   | 10,000 images downloaded and preprocessed (10 games × 1,000) |
| Near-duplicate detection                              | ✅ Completed   | Perceptual hashing + grouping of near-identical frames       |
| Leakage-safe split                                    | ✅ Completed   | Near-duplicate groups kept within a single split             |
| Baseline training (ResNet-18)                         | ⏳ Next        |                                                              |
| Leakage experiment (naive vs. safe split)             | ⏳ Not started |                                                              |
| Explainability (HUD detection, Grad-CAM, HUD masking) | ⏳ Not started |                                                              |

## 1. Dataset Progress

- **Dataset:** Gameplay Images (Kaggle / Hugging Face `Bingsu/Gameplay_Images`, CC-BY-4.0), frames saved every few seconds from YouTube gameplay videos at 640×360
- **Total images:** 10,000 (1,000 per class)
- **Classes implemented:** 10 games: Among Us, Apex Legends, Fortnite, Forza Horizon, Free Fire, Genshin Impact, God of War, Minecraft, Roblox, Terraria
- **Train/Val/Test split (leakage-safe):** target 70% / 10% / 20%; actual 7,000 / 1,000 / 2,000 images
- **Preprocessing applied:** RGBA → RGB conversion; resize to 224×384 (keeps the 16:9 aspect ratio so HUD corners are not distorted); ImageNet normalization; color jitter (brightness/contrast/saturation) for training only. Flips, rotations and random crops are deliberately **not** used, because they would move or cut off HUD elements that later experiments depend on.

### Near-duplicate analysis

Because frames were captured seconds apart from the same videos, many images are near-identical. Each image was given a 64-bit perceptual hash, and images within a Hamming distance of 6 bits (out of 64) were grouped together (union-find).

| Game           | Groups    | Largest group | Images with a near-duplicate |
| -------------- | --------- | ------------- | ---------------------------- |
| Among Us       | 448       | 202           | 629 (62.9%)                  |
| Apex Legends   | 910       | 16            | 118 (11.8%)                  |
| Fortnite       | 792       | 101           | 231 (23.1%)                  |
| Forza Horizon  | 913       | 11            | 130 (13.0%)                  |
| Free Fire      | 822       | 30            | 257 (25.7%)                  |
| Genshin Impact | 846       | 16            | 214 (21.4%)                  |
| God of War     | 966       | 9             | 53 (5.3%)                    |
| Minecraft      | 885       | 83            | 133 (13.3%)                  |
| Roblox         | 919       | 14            | 111 (11.1%)                  |
| Terraria       | 389       | 146           | 708 (70.8%)                  |
| **All games**  | **7,890** | —             | **2,584 (25.8%)**            |

**Observations:**

- About a quarter of the dataset (25.8%) has at least one near-duplicate, but this is very uneven across games.
- **Terraria (70.8%)** and **Among Us (62.9%)** are the most duplicated. Among Us has many static screens (victory/defeat screens, voting and chat menus) that are pixel-identical across frames (hash distance 0), and Terraria's 2D scenes change slowly between captures.
- **God of War (5.3%)**, **Roblox (11.1%)** and **Apex Legends (11.8%)** are the least duplicated, since their camera and scenes change constantly.
- Among Us has the largest single group (202 images). The example pairs confirm these are genuinely identical static screens rather than unrelated frames chained together, so the threshold of 6 bits was kept.

**Example near-duplicate pairs:**
![Duplicate Examples](images/duplicate_examples.png)

### Effect on train/test overlap

| Split                   | Train | Val   | Test  | Test images with a near-duplicate in train |
| ----------------------- | ----- | ----- | ----- | ------------------------------------------ |
| Naive (random by frame) | 7,000 | 1,000 | 2,000 | 463 (23.2%)                                |
| Leakage-safe (by group) | 7,000 | 1,000 | 2,000 | **0 (0.0%)**                               |

The naive split, which is how existing public models on this dataset were evaluated, places **23.2%** of test images (463 of 2,000) next to a near-identical twin in the training set. The leakage-safe split reduces this to **0**.

## 2. Training Progress

Training has not started yet; it is the next step.

**Planned setup:**
| Parameter | Value |
|-----------|-------|
| Model | ResNet-18, ImageNet-pretrained, new 10-class head |
| Input size | 224 × 384 |
| Batch size | 32 |
| Epochs | 5 |
| Optimizer | AdamW (lr 3e-4, weight decay 1e-4) |
| LR schedule | Cosine annealing |
| Precision | Mixed precision (AMP) |

**Metrics to report:** accuracy, macro F1, per-game precision/recall/F1, and a confusion matrix. (mAP is not used because this is classification, not object detection.)

| Metric   | Train | Val |
| -------- | ----- | --- |
| Loss     | —     | —   |
| Accuracy | —     | —   |
| Macro F1 | —     | —   |

## 3. Challenges Encountered & Solutions

| Issue                                                                                                        | Status              | Resolution                                                                                                                                      |
| ------------------------------------------------------------------------------------------------------------ | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Near-duplicate frames leak between train and test, inflating accuracy                                        | ✅ Fixed            | Perceptual-hash grouping with a group-level split, verified by counting leftover twins                                                          |
| Images are RGBA, but pretrained models expect RGB                                                            | ✅ Fixed            | Convert every image to RGB when loading                                                                                                         |
| Standard square resizing and augmentation would distort or move HUD elements                                 | ✅ Fixed            | 16:9 input size (224×384); no flips, rotations or crops                                                                                         |
| A plain `pip install torch` can install a CPU-only build                                                     | ✅ Handled          | Installed the CUDA build of PyTorch; verified the RTX 4050 is detected                                                                          |
| DataLoader worker processes can hang in Jupyter on Windows                                                   | ✅ Prevented        | `num_workers = 0` on Windows                                                                                                                    |
| Among Us formed one large duplicate group (202 images), slightly above the expected size                     | ✅ Checked          | Inspected example pairs: they are identical static screens (victory screens, menus), so the grouping is correct and the threshold was kept at 6 |
| pHash only links frames that look alike; different-looking frames from the same video can still cross splits | ⏳ Known limitation | Will be noted in the final report                                                                                                               |

## 4. Next Steps (Before Final Submission)

- [ ] Train the ResNet-18 baseline on the leakage-safe split and evaluate it
- [ ] Leakage experiment: train the same model on the naive split and compare accuracies
- [ ] Detect each game's HUD automatically (static-pixel analysis)
- [ ] Grad-CAM heatmaps and HUD attention share per game
- [ ] HUD-masking tests: normal vs. HUD masked vs. random-mask control
- [ ] Optional: model trained with HUDs masked; EfficientNet-B0 comparison
- [ ] Record 5-min demo video
- [ ] Write complete README.md with results
