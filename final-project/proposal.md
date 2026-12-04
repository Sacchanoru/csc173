# CSC173 Deep Computer Vision Project Proposal

**Student:** Zjann Henry T. Cuajotor, 2023-1949  
**Date:** December 4, 2026

## 1. Project Title

Explainable Video Game Screenshot Classification: Is the Model Recognizing the Game or Just Its HUD?

## 2. Problem Statement

Automatically identifying which game appears in a screenshot or stream frame is useful for tagging gameplay clips, organizing content on streaming platforms, and building game databases. Public models trained on gameplay screenshot datasets report near-perfect accuracy (e.g., 99.93% on the Gameplay Images dataset), but these results are evaluated on random frame-level splits of frames captured seconds apart from the same videos, so near-identical images can appear in both training and test sets and inflate accuracy. These models also give no evidence of _what_ they rely on: they may be recognizing the game's actual visuals, or only its HUD (health bars, minimaps, hotbars), which is a form of shortcut learning that would fail when the HUD changes or is hidden. This project re-evaluates game screenshot classification with a leakage-safe split and uses explainability methods to test whether the model's decisions are based on game content or interface shortcuts.

## 3. Objectives

- Develop and train a deep CNN classifier that identifies 10 games from single gameplay screenshots, targeting at least 90% test accuracy on a leakage-safe split.
- Implement a complete training pipeline including near-duplicate detection (perceptual hashing), a group-based train/val/test split, model training, validation, and evaluation (accuracy, per-class precision/recall/F1, confusion matrix).
- Quantify how much near-duplicate leakage inflates accuracy by comparing a naive random split against the leakage-safe split.
- Visualize model decisions with Grad-CAM heatmaps for each game.
- Measure reliance on the HUD by masking HUD regions on test images and reporting the per-game accuracy drop.

## 4. Dataset Plan

- Source: Gameplay Images (Kaggle, mirrored on Hugging Face as `Bingsu/Gameplay_Images`), CC-BY-4.0. 10,000 PNG images at 640×360, 1,000 per class, extracted from gameplay videos on YouTube.
- Classes: Among Us, Apex Legends, Fortnite, Forza Horizon, Free Fire, Genshin Impact, God of War, Minecraft, Roblox, Terraria.
- Acquisition: Direct download with the Hugging Face `datasets` library. No manual collection or labeling is needed. The dataset ships as a single split, so train/val/test splits (70/10/20) are created by the project, with near-duplicate groups kept within one split.

## 5. Technical Approach

- Architecture sketch:
  1. Preprocessing: convert RGBA→RGB, resize to 224×384 (keeps the 16:9 aspect ratio so HUD corners are not distorted), ImageNet normalization, light color jitter. No flips or random crops, since they would move or cut off HUD elements.
  2. Leakage control: 64-bit perceptual hash per image; images within a small Hamming distance are grouped (union-find), and whole groups are assigned to a single split.
  3. Classifier: ImageNet-pretrained backbone with a new 10-class head, fine-tuned end-to-end.
  4. Explainability: Grad-CAM on the final convolutional layer; occlusion test that blacks out HUD regions on the test set and re-measures accuracy per game.
- Model: ResNet-18 fine-tuned (baseline); EfficientNet-B0 as a comparison model if time allows.
- Framework: PyTorch, torchvision, Hugging Face `datasets`, `imagehash`, scikit-learn.
- Hardware: Local PC with an NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM).

## 6. Expected Challenges & Mitigations

- Challenge: Accuracy may be close to 100% even on the safe split, leaving little to compare.
- Solution: The main findings come from the explainability experiments (Grad-CAM and the HUD-masking accuracy drop), which are informative regardless of overall accuracy.
- Challenge: HUD positions differ between games, so a single mask does not fit all.
- Solution: Define HUD regions per game from sample frames (corners, minimap, bottom bar), and also run a generic edge-and-corner mask for comparison.
- Challenge: Grad-CAM is coarse and can be hard to interpret on 640×360 images.
- Solution: Average Grad-CAM maps per game to show where the model looks overall, and confirm visual findings quantitatively with the HUD-masking test.
- Challenge: Limited GPU memory (6 GB VRAM on a laptop GPU).
- Solution: Use a small backbone (ResNet-18), a moderate batch size (reduced if out-of-memory errors occur), and mixed-precision training; save checkpoints after each epoch.
