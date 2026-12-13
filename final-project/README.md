# Explainable Video Game Screenshot Classification: Is the Model Recognizing the Game or Just Its HUD?

**CSC173 Intelligent Systems Final Project**  
_Mindanao State University - Iligan Institute of Technology_  
**Student:** Zjann Henry Cuajotor, 2023-1949
**Semester:** AY 2026-2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange)](https://pytorch.org)

## Abstract

Public models that identify video games from screenshots report near-perfect accuracy, but they are evaluated on random splits of frames captured seconds apart from the same videos, and they give no evidence of _what_ they rely on. This project re-examines game screenshot classification on the Gameplay Images dataset (10 games, 10,000 frames) with two questions: is the accuracy inflated by near-duplicate leakage, and is the model recognizing the game or just its heads-up display (HUD)? Near-duplicate frames were grouped with perceptual hashing to build a leakage-safe split, and ImageNet-pretrained ResNet-18 and EfficientNet-B0 models were fine-tuned on it. Each game's HUD was detected automatically by averaging signed edges across frames, then the models were analyzed with Grad-CAM and HUD-masking tests against a random-mask control. ResNet-18 reaches 99.40% on the leakage-safe split versus 99.95% on a random split, so leakage inflates accuracy only slightly. Hiding the HUD costs 3.95 points versus 0.35 for an equal-sized random patch, driven almost entirely by Apex Legends (−34 points). A model trained with HUDs masked still reaches 99.15% with half the screen hidden, showing the HUD is a shortcut the model chooses rather than something the task requires. The same pattern appears in EfficientNet-B0, and Grad-CAM attention proved a poor predictor of actual dependence.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [AI Tools Used](#ai-tools-used)
- [References](#references)

## Introduction

### Problem Statement

Automatically identifying which game appears in a screenshot or stream frame is useful for tagging gameplay clips, organizing content on streaming platforms, and building game databases. Models trained on public gameplay datasets report accuracies above 99.9% [15], but two problems make such numbers hard to trust. First, these datasets are built by saving frames every few seconds from the same videos, so a random split places near-identical frames in both the training and test sets, and the model can succeed by memory rather than understanding [8, 9]. Second, accuracy alone says nothing about _what_ the model uses. Games have HUDs (health bars, minimaps, hotbars) that sit at fixed positions on screen; a model could identify a game from its interface alone, a form of shortcut learning that would fail when the HUD changes or is hidden [6, 7].

### Objectives

- Train a game screenshot classifier on a **leakage-safe split** and measure how much near-duplicate leakage inflates accuracy.
- Locate each game's HUD automatically and measure how much of the model's attention (Grad-CAM) falls on it.
- Measure the model's actual **dependence** on the HUD with masking tests against a random-mask control.
- Test whether the games can be recognized **without** their HUDs, and whether the findings hold for a second architecture.

## Related Work

- **Game identification from screenshots:** Breve [1] identified 8,796 games from 170,881 screenshots with CNNs (up to 77.67% accuracy). Most earlier work classified genre instead, e.g. from icons and screenshots [2]. Trivedi et al. [3] note that models trained on game pixels often capture visual style rather than game content. None of these analyze what the model relies on.
- **Explainability:** Grad-CAM [4] produces class-specific heatmaps from the last convolutional layer and can expose dataset bias. Occlusion sensitivity [5] measures how predictions change when parts of the input are hidden. The masking tests here are a targeted version of occlusion.
- **Shortcut learning:** Deep networks often learn decision rules that work on benchmarks but fail under changed conditions [6], and explainability can expose such "Clever Hans" strategies [7].
- **Data leakage:** Barz and Denzler [8] found near-duplicates of 3.3% (CIFAR-10) and 10% (CIFAR-100) of test images in the training sets. Kapoor and Narayanan [9] document leakage as a widespread cause of irreproducible results.
- **HUD detection:** Averaging image gradients across many images recovers a watermark that appears in all of them [10]; the same idea is used here to find fixed-position HUD elements.
- **Gap:** A public model on the same dataset reports 99.93% accuracy using a random frame-level split, with no leakage check and no explainability analysis [15]. This project tests whether that accuracy survives a leakage-safe split, and whether it comes from game content or from HUD shortcuts.

## Methodology

### Pipeline

```mermaid
flowchart LR
    A[Gameplay Images<br/>10 games x 1,000 frames] --> B[Perceptual hashing<br/>+ near-duplicate groups]
    B --> C[Leakage-safe split<br/>70 / 10 / 20]
    C --> D[Fine-tune ResNet-18<br/>and EfficientNet-B0]
    C --> E[HUD detection<br/>averaged signed edges]
    D --> F[Grad-CAM<br/>HUD attention share]
    E --> F
    D --> G[Masking tests<br/>HUD vs random patch]
    E --> G
    E --> H[Training with<br/>HUDs masked]
```

### Dataset

- **Source:** Gameplay Images (Kaggle; mirrored on Hugging Face as `Bingsu/Gameplay_Images`), CC BY 4.0 [14]. 10,000 RGBA PNGs at 640×360, 1,000 per game, saved every few seconds from YouTube gameplay videos.
- **Classes:** Among Us, Apex Legends, Fortnite, Forza Horizon, Free Fire, Genshin Impact, God of War, Minecraft, Roblox, Terraria.
- **Leakage-safe split (70/10/20 → 7,000 / 1,000 / 2,000):** each image gets a 64-bit perceptual hash; images within a Hamming distance of 6 bits are linked and merged into groups with union-find, and whole groups are assigned to a single split. 25.8% of images have at least one near-duplicate (up to 70.8% for Terraria). A naive random split leaves 463 test images (23.2%) with a near-identical twin in training; the leakage-safe split leaves none.
- **Preprocessing:** RGBA → RGB; resize to 224×384 to keep the 16:9 aspect ratio (so HUD corners are not distorted); ImageNet normalization; color jitter for training only. Flips, rotations and crops are deliberately not used because they would move or cut off HUD elements.

![Dataset Sample](images/dataset_sample.png)

### Architecture

- **Backbones:** ResNet-18 [11] (main model) and EfficientNet-B0 [12] (comparison), both ImageNet-pretrained [13], with a new 10-class linear head, fine-tuned end-to-end.
- **Checkpoint selection:** the epoch with the best validation accuracy is kept.

| Parameter     | Value                     |
| ------------- | ------------------------- |
| Batch Size    | 32                        |
| Learning Rate | 3e-4 (cosine annealing)   |
| Epochs        | 5                         |
| Optimizer     | AdamW (weight decay 1e-4) |
| Input size    | 224 × 384                 |
| Precision     | Mixed precision (AMP)     |

### Explainability methods

- **HUD detection:** for each game, 300 training frames are converted to edge maps and the **signed** edges are averaged. HUD edges sit in the same place and point the same way in every frame, so they add up; moving world edges cancel out, and static dark regions have no edges. Pixels above 8× the game's background level are marked, and each element's outline is closed and filled. Fixed-position game content (Forza Horizon's chase-camera car, Terraria's centered player) is excluded, and Among Us's gameplay HUD, which its menu-heavy frames hide from the detector, is added by hand.
- **Grad-CAM:** heatmaps from ResNet-18's last convolutional block for all 2,000 test images; the **HUD attention ratio** is the share of the heatmap on the HUD divided by the HUD's share of the screen.
- **Masking tests:** the same test images are evaluated (A) unchanged, (B) with that game's HUD masked, (C) with the same mask shape moved to a non-HUD area (control), and (D) with the union of all games' HUD masks. Masked pixels are set to the dataset mean color. The **HUD effect** is the drop in B minus the drop in C.
- **Training without HUDs:** a second ResNet-18 is trained and tested with the union mask on every image. The mask is identical for all games, so its shape gives no hint about the label.

### Training Code Snippet

`notebooks/game_classifier.ipynb` (excerpt from `train_model`)

```python
for x, y in train_loader:
    x, y = x.to(DEVICE), y.to(DEVICE)
    if batch_fn is not None:          # optional masking, e.g. the union HUD mask
        x = batch_fn(x, y)
    with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_AMP):
        loss = F.cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt); scaler.update(); sched.step()
```

## Experiments & Results

### Metrics

| Model                               | Train/test split                       | Accuracy   | Macro F1   | HUD masked (B) | Random control (C) |
| ----------------------------------- | -------------------------------------- | ---------- | ---------- | -------------- | ------------------ |
| ResNet-18                           | Naive (random frames)                  | 99.95%     | 0.9995     | —              | —                  |
| **ResNet-18**                       | **Leakage-safe**                       | **99.40%** | **0.9940** | **95.45%**     | **99.05%**         |
| EfficientNet-B0                     | Leakage-safe                           | 99.65%     | 0.9965     | 97.40%         | 99.60%             |
| ResNet-18, trained with HUDs masked | Leakage-safe, union mask on all images | 99.15%     | 0.9915     | —              | —                  |

(mAP is not used because this is a classification task, not object detection.)

![Training Curve](images/loss_curve.png)

![Confusion Matrix](images/confusion_matrix.png)

### 1. Leakage

The naive split reproduces the published 99.93% almost exactly (99.95%). On the leakage-safe split accuracy drops by only 0.55 points, but the error count rises from 1 to 12. Seven of those 12 errors are the same Apex Legends loading screen, predicted as Genshin Impact: its frames form one near-duplicate group, so the leakage-safe split kept all of them in the test set and the model never saw an Apex loading screen in training.

### 2. HUD detection and Grad-CAM

![HUD Masks](images/hud_masks.png)

![Average Grad-CAM](images/gradcam_average.png)

Detected HUDs cover 0.5% (God of War) to 13.1% (Apex Legends) of the screen; Among Us reaches 27.3% after adding its gameplay HUD by hand. Grad-CAM puts more attention on the HUD than its size explains in 8 of 10 games (ratios from 1.03 to 1.88), but at most about 21% of any heatmap falls on the HUD (Among Us aside). God of War (0.77) and Forza Horizon (0.90) are recognized from their content: Kratos and the scene, and the player's car.

### 3. HUD-masking tests

![HUD Masking Examples](images/masking_examples.png)

| Test (ResNet-18)                | Accuracy | Drop   |
| ------------------------------- | -------- | ------ |
| A: normal                       | 99.40%   | —      |
| B: HUD masked                   | 95.45%   | −3.95  |
| C: random control               | 99.05%   | −0.35  |
| D: union mask (50.7% of screen) | 67.70%   | −31.70 |

![HUD Masking Results](images/hud_masking.png)

**HUD effect per game** (drop with the HUD hidden minus drop with a random patch hidden):

| Game                         | ResNet-18 | EfficientNet-B0 |
| ---------------------------- | --------- | --------------- |
| Apex Legends                 | **+30.5** | **+15.0**       |
| Minecraft                    | +3.5      | +5.0            |
| Free Fire                    | +1.5      | +1.5            |
| Genshin Impact               | +1.0      | 0.0             |
| Fortnite                     | +0.5      | +0.5            |
| God of War, Roblox, Terraria | 0.0       | 0.0             |
| Among Us, Forza Horizon      | −0.5      | 0.0             |

### 4. Training without HUDs

![Loss Curve Masked](images/loss_curve_masked.png)

| Game         | Baseline on union-masked images | Trained with HUDs masked |
| ------------ | ------------------------------- | ------------------------ |
| Apex Legends | 42.5%                           | **100.0%**               |
| Fortnite     | 8.0%                            | **99.0%**                |
| Free Fire    | 4.0%                            | **96.0%**                |
| Minecraft    | 64.5%                           | **100.0%**               |
| All 10 games | 67.70%                          | **99.15%**               |

### Demo

`demo/demo.html` is an interactive page that runs the trained models directly in the web browser (ONNX Runtime Web). Drop, paste or pick any screenshot to see:

- the top-3 predicted games and the Grad-CAM heatmap of the prediction,
- a step-by-step replay of what the model computes, from the input through each layer to the final heatmap,
- the predicted game's HUD outline and how much of the heatmap falls on it,
- what happens to the prediction when the HUD is hidden,
- the model trained with HUDs hidden and EfficientNet-B0, selectable from a menu.

Both architectures end with global average pooling followed by one linear layer, so Grad-CAM is mathematically identical to CAM [16]. The exported models output one map per class, and the browser needs no gradients; the notebook checks that the browser maps match its Grad-CAM. In the video the page is also tried on new Genshin Impact and Minecraft screenshots captured by the student, which come from outside the dataset.

[![Demo video](https://img.youtube.com/vi/3V65-_oO5U8/hqdefault.jpg)](https://youtu.be/3V65-_oO5U8)  
Video: [CSC173_Cuajotor_Final on YouTube](https://youtu.be/3V65-_oO5U8)

## Discussion

- **Strengths:**
  - Leakage is measured, not assumed: the near-duplicate analysis, a leak count on each split, and a direct naive-vs-safe comparison.
  - Every masking result is compared against a same-area random-mask control, separating "lost the HUD" from "lost some pixels".
  - Findings are checked from four angles (Grad-CAM, masking, training without HUDs, a second architecture) and agree on the main conclusion.
- **Limitations:**
  - Perceptual hashing only links frames that look alike; different-looking frames from the same video can still cross splits, so some video-level leakage may remain.
  - HUD masks are approximate: Among Us needed manual boxes, and fixed-position game content had to be excluded by hand.
  - Grad-CAM heatmaps are coarse (7×12 for ResNet-18 at this input size).
  - Test D and the masked-training experiment hide 50.7% of the screen, so they mix "no HUD" with "less game content".
  - The two splits use different test images, so part of the leakage gap may come from test-set composition.
  - Only 10 visually distinct games; harder settings (similar games, unseen games) were not tested.
- **Insights:**
  - **Leakage inflates this dataset's accuracy only slightly** (0.55 points), but it hides real failures: the leakage-safe split revealed that unseen screen types (loading screens) cause most errors.
  - **The HUD is a shortcut, but only for some games.** Apex Legends depends on it heavily in both architectures; most other games are recognized from their visual content.
  - **The shortcut is chosen, not needed.** Forced to learn without HUDs, the model reaches 99.15% with half the screen hidden and 100% on Apex Legends.
  - **Where a model looks is not what it needs.** Grad-CAM suggested HUD reliance in 8 of 10 games; masking confirmed it in one or two. Fortnite had the highest Grad-CAM ratio (1.88) yet lost only 0.5 points without its HUD. Attention maps should be confirmed with interventions such as masking.

## Ethical Considerations

- **Data and intellectual property:** the dataset is released under CC BY 4.0, but the frames come from YouTube videos of commercial games whose art and interfaces belong to their publishers. They are used here only for non-commercial research. The dataset itself is not redistributed in this repository; only figures generated from a small number of frames are included.
- **Privacy:** some frames show player usernames, chat messages or streamer overlays. This project collected no additional data beyond the public dataset, and the models only identify the game, not players.
- **Bias and scope:** the dataset covers 10 popular games captured from a limited set of videos, mostly with English interfaces. The conclusions apply to this setting and may not hold for other games, languages, HUD settings or capture conditions.
- **Misuse:** game recognition is low-risk, but similar screen-recognition models could be used to monitor what people do on their devices without consent. Any deployment should be transparent to the people being observed.
- **Responsible reporting:** the project reports leakage-safe numbers alongside the inflated ones and states its limitations, so the results are not overstated.

## Conclusion

A ResNet-18 identifies 10 games from single screenshots with 99.40% accuracy even on a leakage-safe split, only 0.55 points below a leaky random split. Most of that accuracy comes from the games' visual content rather than their HUDs: hiding the HUD costs 3.95 points versus 0.35 for a random patch, and the dependence is concentrated in Apex Legends. When the HUD is unavailable during training, the model learns other cues and reaches 99.15% with half the screen hidden, so the HUD is a shortcut the model chooses rather than one the task requires. EfficientNet-B0 shows the same pattern with weaker dependence. Grad-CAM over-suggested HUD reliance, which shows that attention maps need to be confirmed with interventions.

**Future directions:**

1. Split by source video instead of by visual similarity to remove any remaining video-level leakage.
2. Train with randomly masked or HUD-randomized images to reduce shortcut learning while keeping full-image accuracy.
3. Test on harder settings: visually similar games, unseen games, or frames with HUDs disabled.

## Installation

1. Clone the repository: `git clone https://github.com/Sacchanoru/csc173.git` and open the `final-project/` folder.
2. Create and activate a virtual environment:
   ```
   cd final-project
   python -m venv venv
   venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
   ```
3. Install PyTorch. With an NVIDIA GPU, use the CUDA command for your system from https://pytorch.org/get-started/locally/ (this project used `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`). Without one, `pip install torch torchvision` installs the CPU version: the notebook detects this and runs on the CPU, but training the four models will take several hours instead of minutes. The browser demo needs no GPU.
4. Install the remaining dependencies: `pip install -r requirements.txt`
5. Open `notebooks/game_classifier.ipynb`, select the `venv` kernel, and run all cells. The dataset (~2.7 GB) downloads automatically from Hugging Face on the first run.
6. To run the demo: run section 10 of the notebook (exports the models to `demo/models/`), then `cd demo`, `python -m http.server 8000`, and open http://localhost:8000/demo.html. The page must be served this way; opening `demo.html` directly from the folder will not load the models.
7. PyTorch checkpoints are not included in the repository (they are excluded by `.gitignore`); the exported demo models in `demo/models/` are. The notebook trains all four models from scratch on the first run and saves them to `checkpoints/`; later runs reload them. All figures are written to `images/` and all numbers to `results/summary.json`.

**requirements.txt** (summary): `torch`, `torchvision`, `datasets`, `huggingface-hub`, `imagehash`, `Pillow`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `jupyter`, `ipykernel`, `onnx`, `onnxscript`

## AI Tools Used

Claude, Gemini Pro

## References

[1] F. Breve, "From Pixels to Titles: Video Game Identification by Screenshots using Convolutional Neural Networks," arXiv:2311.15963, 2023.  
[2] "Development of Convolutional Neural Networks for Analyzing Game Icon and Screenshot Images," _International Journal of Pattern Recognition and Artificial Intelligence_, 2022, doi:10.1142/S0218001422540234.  
[3] C. Trivedi, A. Liapis, and G. N. Yannakakis, "Contrastive Learning of Generalized Game Representations," in _Proc. IEEE Conference on Games (CoG)_, 2021.  
[4] R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," in _Proc. ICCV_, 2017.  
[5] M. D. Zeiler and R. Fergus, "Visualizing and Understanding Convolutional Networks," in _Proc. ECCV_, 2014.  
[6] R. Geirhos et al., "Shortcut Learning in Deep Neural Networks," _Nature Machine Intelligence_, vol. 2, pp. 665–673, 2020.  
[7] S. Lapuschkin et al., "Unmasking Clever Hans Predictors and Assessing What Machines Really Learn," _Nature Communications_, vol. 10, 1096, 2019.  
[8] B. Barz and J. Denzler, "Do We Train on Test Data? Purging CIFAR of Near-Duplicates," _Journal of Imaging_, vol. 6, no. 6, 41, 2020.  
[9] S. Kapoor and A. Narayanan, "Leakage and the Reproducibility Crisis in Machine-Learning-Based Science," _Patterns_, vol. 4, no. 9, 2023.  
[10] T. Dekel, M. Rubinstein, C. Liu, and W. T. Freeman, "On the Effectiveness of Visible Watermarks," in _Proc. CVPR_, 2017.  
[11] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in _Proc. CVPR_, 2016.  
[12] M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in _Proc. ICML_, 2019.  
[13] J. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," in _Proc. CVPR_, 2009.  
[14] Gameplay Images dataset, Kaggle; Hugging Face mirror: https://huggingface.co/datasets/Bingsu/Gameplay_Images (CC BY 4.0).  
[15] nihal4, "Game*Detection" model card, Hugging Face: https://huggingface.co/nihal4/Game_Detection  
[16] B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba, "Learning Deep Features for Discriminative Localization," in \_Proc. CVPR*, 2016.

## GitHub Pages

View this project site: [https://jjmmontemayor.github.io/csc173-1s-2026/final-project/](https://jjmmontemayor.github.io/csc173-1s-2026/final-project/)
