# CSC173 Deep Computer Vision Project Progress Report

**Student:** Zjann Henry Cuajotor, [ID]  
**Date:** [Progress Submission Date]  
**Repository:** [https://github.com/Sacchanoru/csc173](https://github.com/Sacchanoru/csc173) (project folder: `final-project/`)  
**Project:** Explainable Video Game Screenshot Classification: Is the Model Recognizing the Game or Just Its HUD?

## 📊 Current Status

| Milestone                                 | Status       | Notes                                                           |
| ----------------------------------------- | ------------ | --------------------------------------------------------------- |
| Environment setup                         | ✅ Completed | PyTorch with CUDA on an RTX 4050 Laptop GPU (6 GB)              |
| Dataset preparation                       | ✅ Completed | 10,000 images downloaded and preprocessed (10 games × 1,000)    |
| Near-duplicate detection                  | ✅ Completed | Perceptual hashing + grouping of near-identical frames          |
| Leakage-safe split                        | ✅ Completed | Near-duplicate groups kept within a single split                |
| Baseline training (ResNet-18)             | ✅ Completed | 5 epochs; 99.4% test accuracy on the leakage-safe split         |
| Leakage experiment (naive vs. safe split) | ✅ Completed | Naive 99.95% vs. safe 99.40%                                    |
| HUD detection                             | ✅ Completed | Automatic, per game, from consistent edges across frames        |
| Grad-CAM                                  | ✅ Completed | HUD gets above-average attention in 8 of 10 games               |
| HUD-masking tests                         | ✅ Completed | HUD hidden: −3.95 points; random patch: −0.35 points            |
| Training without HUDs (union-masked)      | ✅ Completed | 99.15% with half the screen hidden (baseline: 67.7%)            |
| EfficientNet-B0 comparison                | ✅ Completed | 99.65% accuracy; also relies on the Apex HUD (+15.0 HUD effect) |
| Final summary, README and demo video      | ⏳ Next      |                                                                 |

## 1. Dataset Progress

- **Dataset:** Gameplay Images (Kaggle / Hugging Face `Bingsu/Gameplay_Images`, CC-BY-4.0), frames saved every few seconds from YouTube gameplay videos at 640×360
- **Total images:** 10,000 (1,000 per class)
- **Classes implemented:** 10 games: Among Us, Apex Legends, Fortnite, Forza Horizon, Free Fire, Genshin Impact, God of War, Minecraft, Roblox, Terraria
- **Train/Val/Test split (leakage-safe):** target 70% / 10% / 20%; actual 7,000 / 1,000 / 2,000 images
- **Preprocessing applied:** RGBA → RGB conversion; resize to 224×384 (keeps the 16:9 aspect ratio so HUD corners are not distorted); ImageNet normalization; color jitter (brightness/contrast/saturation) for training only. Flips, rotations and random crops are deliberately **not** used, because they would move or cut off HUD elements that later experiments depend on.

**Sample data preview:**

![Dataset Sample](images/dataset_sample.png)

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

The ResNet-18 baseline was trained on the leakage-safe split for 5 epochs. The checkpoint with the best validation accuracy (epoch 2) was kept and evaluated on the test set.

**Training setup:**

| Parameter   | Value                                             |
| ----------- | ------------------------------------------------- |
| Model       | ResNet-18, ImageNet-pretrained, new 10-class head |
| Input size  | 224 × 384                                         |
| Batch size  | 32                                                |
| Epochs      | 5 (best checkpoint: epoch 2)                      |
| Optimizer   | AdamW (lr 3e-4, weight decay 1e-4)                |
| LR schedule | Cosine annealing                                  |
| Precision   | Mixed precision (AMP)                             |

**Training curves:**

![Loss Curve](images/loss_curve.png)

**Per-epoch results:**

| Epoch | Train loss | Train acc | Val loss  | Val acc   |
| ----- | ---------- | --------- | --------- | --------- |
| 1     | 0.108      | 97.3%     | 0.035     | 98.3%     |
| 2     | 0.013      | 99.7%     | **0.007** | **99.8%** |
| 3     | 0.003      | 100.0%    | 0.018     | 99.2%     |
| 4     | 0.002      | 100.0%    | 0.011     | 99.3%     |
| 5     | 0.001      | 100.0%    | 0.013     | 99.3%     |

**Test results (leakage-safe split, 2,000 images, epoch 2 checkpoint):**

| Metric   | Value       |
| -------- | ----------- |
| Accuracy | 99.4%       |
| Macro F1 | 0.994       |
| Errors   | 12 of 2,000 |

(mAP is not used because this is classification, not object detection.)

| Game           | Precision | Recall | F1    |
| -------------- | --------- | ------ | ----- |
| Among Us       | 1.000     | 1.000  | 1.000 |
| Apex Legends   | 0.985     | 0.965  | 0.975 |
| Fortnite       | 1.000     | 1.000  | 1.000 |
| Forza Horizon  | 1.000     | 0.995  | 0.997 |
| Free Fire      | 1.000     | 0.990  | 0.995 |
| Genshin Impact | 0.962     | 1.000  | 0.980 |
| God of War     | 1.000     | 1.000  | 1.000 |
| Minecraft      | 1.000     | 1.000  | 1.000 |
| Roblox         | 1.000     | 1.000  | 1.000 |
| Terraria       | 0.995     | 0.990  | 0.992 |

**Confusion matrix:**

![Confusion Matrix](images/confusion_matrix.png)

**Observations:**

- **No harmful overfitting:** training accuracy reaches 100%, but validation (99.3%) and test (99.4%) accuracy stay within 1% of it. Validation loss is lowest at epoch 2 and rises slightly afterwards, a sign of mild memorization, which is why the epoch 2 checkpoint was kept.
- **The most common mistake is Apex Legends → Genshin Impact** (7 of the 12 errors). The remaining errors are scattered: Terraria → Apex Legends (2), Forza Horizon → Terraria (1), Free Fire → Apex Legends (1), Free Fire → Genshin Impact (1).
- **Accuracy stays very high even after removing near-duplicate leakage** (99.4% vs. the 99.93% reported by a public model using a random split). Either the 10 games are visually easy to separate, or the model relies on shortcuts that survive the leakage fix, such as HUD elements or channel overlays. The explainability experiments (HUD detection, Grad-CAM, HUD masking) are designed to tell these apart.

### Leakage experiment

The same model and settings were trained and tested on the naive random split, which is how existing public models on this dataset were evaluated.

| Split                   | Test accuracy | Macro F1 | Errors (of 2,000) | Best val accuracy |
| ----------------------- | ------------- | -------- | ----------------- | ----------------- |
| Naive (random by frame) | 99.95%        | 0.9995   | 1                 | 100.0%            |
| Leakage-safe (by group) | 99.40%        | 0.9940   | 12                | 99.8%             |

**Observations:**

- **The naive split reproduces the published result:** 99.95%, nearly identical to the 99.93% reported by a public model trained with a random split on the same dataset.
- **Removing near-duplicate leakage lowers accuracy by only 0.55 percentage points, but the error rate rises 12×** (from 1 to 12 errors out of 2,000).
- **Validation is contaminated too on the naive split:** validation accuracy reaches 100% from epoch 3, so selecting the best epoch on a leaky validation set is also unreliable.
- **Leakage explains only a small part of the high accuracy.** The model still reaches 99.4% without near-duplicate twins, so something else makes the task this easy. The explainability experiments test whether that is the games' visual content or shortcuts such as HUD elements.
- _Caveat:_ the two splits use different test images, so part of the gap may come from which images landed in each test set, not only from leakage.

### HUD detection

Each game's HUD was located automatically from 300 training frames per game. Edges were computed in every frame and averaged with their direction kept: HUD edges sit in the same place and point the same way in every frame, so they add up, while moving game-world edges and textures cancel out (the idea used to recover watermarks from many images in Dekel et al., CVPR 2017). Pixels whose averaged edge is more than 8× the game's background level were marked, and each element's outline was joined and filled in.

| Game                   | HUD area (fraction of screen) | What was found                                                                     |
| ---------------------- | ----------------------------- | ---------------------------------------------------------------------------------- |
| Among Us               | 27.3%                         | Settings buttons (automatic); task bar, task list and action buttons added by hand |
| Apex Legends           | 13.1%                         | Minimap, health and abilities, ammo, squad info                                    |
| Fortnite               | 8.1%                          | Right-side HUD, bottom bar, part of a recurring title screen                       |
| Forza Horizon          | 7.3%                          | Top bar, bottom gauges                                                             |
| Free Fire              | 10.1%                         | Minimap, side buttons, left bar                                                    |
| Genshin Impact         | 3.7%                          | Minimap, top-right icons, party list                                               |
| God of War             | 0.5%                          | A few health icons (minimal HUD by design)                                         |
| Minecraft              | 8.6%                          | Hotbar, coordinates text, crosshair                                                |
| Roblox                 | 11.3%                         | Top bar, side buttons, bottom hotbar                                               |
| Terraria               | 7.0%                          | Inventory grid, hearts, right-side column                                          |
| **Union of all games** | **50.7%**                     |                                                                                    |

![HUD Masks](images/hud_masks.png)

**Observations:**

- HUD size varies a lot by game: from almost none (God of War) to over 10% of the screen (Apex Legends, Roblox, Free Fire).
- **Static is not always HUD:** the detector also found fixed-position game content, namely the player's car in Forza Horizon (chase camera) and the centered player character in Terraria. These regions were excluded so the HUD experiments separate interface from game content.
- **Among Us needed manual help:** many of its frames are menus and chat screens, so its gameplay HUD did not appear consistently enough to be detected (0.9%). Its task bar, task list and action buttons were added by hand with `HUD_EXTRA_BOXES`.
- Because each game places its HUD differently, the union of all masks covers half of the screen. This matters for experiments that apply the same mask to every game.

### Grad-CAM

Grad-CAM heatmaps were computed for all 2,000 test images (from the leakage-safe baseline), using the gradients flowing into ResNet-18's last convolutional block. The **HUD attention share** is the fraction of each heatmap that falls on the detected HUD, compared with how much of the screen the HUD covers. A ratio above 1 means the model looks at the HUD more than its size alone would explain.

![Average Grad-CAM](images/gradcam_average.png)

| Game           | HUD area | Grad-CAM on HUD | Ratio |
| -------------- | -------- | --------------- | ----- |
| Fortnite       | 8.1%     | 15.2%           | 1.88  |
| Genshin Impact | 3.7%     | 6.3%            | 1.70  |
| Apex Legends   | 13.1%    | 20.8%           | 1.58  |
| Minecraft      | 8.6%     | 13.2%           | 1.54  |
| Free Fire      | 10.1%    | 14.3%           | 1.41  |
| Roblox         | 11.3%    | 13.6%           | 1.21  |
| Terraria       | 7.0%     | 8.1%            | 1.16  |
| Among Us       | 27.3%    | 28.0%           | 1.03  |
| Forza Horizon  | 7.3%     | 6.6%            | 0.90  |
| God of War     | 0.5%     | 0.4%            | 0.77  |

![Grad-CAM HUD Share](images/gradcam_hud_share.png)

**Observations:**

- **In 8 of 10 games the model attends to the HUD more than its size explains** (ratio above 1). The average heatmaps concentrate on HUD areas such as Apex Legends' health and abilities panel, Fortnite's bottom bar, Genshin Impact's skill buttons and Free Fire's corners.
- **Most attention is still outside the HUD:** apart from Among Us (whose HUD covers over a quarter of the screen), no game has more than about 21% of its heatmap on the HUD. The HUD attracts extra attention, but the model does not rely on it alone.
- **Two games are recognized by their content:** the model looks at Kratos and the scene in God of War (which has almost no HUD) and at the player's car in Forza Horizon (ratio below 1 after excluding the car from the HUD mask).
- _Limitation:_ ResNet-18's last block is only 7×12 at this input size, so heatmaps are coarse. The HUD-masking tests measure the dependence directly.

**What the model looked at when it was wrong:**

![Grad-CAM Mistakes](images/gradcam_mistakes.png)

- **All 7 Apex Legends → Genshin Impact errors are the same loading screen** (the illustrated "Olympus" map screen), whose painted art style resembles Genshin Impact. These frames are near-duplicates of each other, so the leakage-safe split kept them together in the test set: the model never saw an Apex loading screen during training. In the naive split, some of these frames would be in training, which likely explains much of the 1 vs. 12 error gap in the leakage experiment.
- The Forza Horizon → Terraria error is also a non-gameplay frame (a dark menu screen with text).

### HUD-masking tests

The baseline model (trained on normal images) was tested on the same 2,000 test images four ways. Masked pixels were set to the dataset's mean color.

| Test              | What is hidden                               | Accuracy | Drop   |
| ----------------- | -------------------------------------------- | -------- | ------ |
| A: normal         | nothing                                      | 99.40%   | —      |
| B: HUD masked     | that game's HUD                              | 95.45%   | −3.95  |
| C: random control | same mask shape, moved to a non-HUD area     | 99.05%   | −0.35  |
| D: union mask     | all games' HUD regions (50.7% of the screen) | 67.70%   | −31.70 |

![HUD Masking Examples](images/masking_examples.png)

**Per game** (HUD effect = drop with the HUD hidden minus drop with an equal-sized random patch hidden):

| Game           | HUD area | Normal | HUD masked | Random control | HUD effect |
| -------------- | -------- | ------ | ---------- | -------------- | ---------- |
| Apex Legends   | 13.1%    | 96.5%  | 62.5%      | 93.0%          | **+30.5**  |
| Minecraft      | 8.6%     | 100.0% | 96.5%      | 100.0%         | +3.5       |
| Free Fire      | 10.1%    | 99.0%  | 97.0%      | 98.5%          | +1.5       |
| Genshin Impact | 3.7%     | 100.0% | 99.0%      | 100.0%         | +1.0       |
| Fortnite       | 8.1%     | 100.0% | 99.5%      | 100.0%         | +0.5       |
| God of War     | 0.5%     | 100.0% | 100.0%     | 100.0%         | 0.0        |
| Roblox         | 11.3%    | 100.0% | 100.0%     | 100.0%         | 0.0        |
| Terraria       | 7.0%     | 99.0%  | 100.0%     | 100.0%         | 0.0        |
| Among Us       | 27.3%    | 100.0% | 100.0%     | 99.5%          | −0.5       |
| Forza Horizon  | 7.3%     | 99.5%  | 100.0%     | 99.5%          | −0.5       |

![HUD Masking Results](images/hud_masking.png)

**Observations:**

- **The HUD matters, but the model mostly recognizes the games themselves.** Hiding the HUD costs 3.95 points overall, about 11× more than hiding an equal-sized random patch (0.35), yet accuracy stays at 95.5% without it.
- **Apex Legends is the one clear shortcut:** hiding its HUD (13.1% of the screen) drops accuracy from 96.5% to 62.5%, while hiding the same amount elsewhere costs only 3.5 points. Minecraft depends slightly on its hotbar (+3.5).
- **The other eight games are recognized from their content.** Even Among Us, with 27.3% of the screen hidden, stays at 100%.
- **Where the model looks is not what it needs.** Grad-CAM showed above-average attention on the HUD in 8 of 10 games, but masking shows a real dependence in only one or two. Fortnite is the clearest example: the highest Grad-CAM ratio (1.88), yet hiding its HUD costs only 0.5 points, because the model can use other cues just as well.
- _Caveat:_ test D hides half the screen for every game, much of it game content, so its large drop cannot be attributed to the HUD alone. B vs. C is the main comparison.

### Training without HUDs

To test whether the games can be recognized without their HUDs at all, a second ResNet-18 was trained with the **union mask** applied to every training, validation and test image. The union mask is identical for every game, so its shape gives no hint about the label (a per-game mask could be learned as a "hole shape = game" shortcut). It hides 50.7% of the screen, so this is a harsh test.

**Training curves (masked model):**

![Loss Curve Masked](images/loss_curve_masked.png)

| Game           | Baseline (trained on normal images) | Trained with HUDs masked |
| -------------- | ----------------------------------- | ------------------------ |
| Apex Legends   | 42.5%                               | **100.0%**               |
| Fortnite       | 8.0%                                | **99.0%**                |
| Free Fire      | 4.0%                                | **96.0%**                |
| Minecraft      | 64.5%                               | **100.0%**               |
| Roblox         | 80.0%                               | **100.0%**               |
| Genshin Impact | 89.0%                               | **99.5%**                |
| Forza Horizon  | 91.0%                               | **100.0%**               |
| God of War     | 98.5%                               | **99.5%**                |
| Among Us       | 99.5%                               | **99.5%**                |
| Terraria       | 100.0%                              | 98.0%                    |
| **Overall**    | **67.70%**                          | **99.15%**               |

(Both columns are measured on the same union-masked test images.)

**Observations:**

- **The games are fully recognizable without their HUDs:** forced to learn from the remaining half of the screen, the model reaches 99.15%, almost the same as the baseline on full images (99.4%).
- **Apex Legends reaches 100%**, even though the baseline's accuracy on it collapsed to 62.5% when its HUD was hidden. The baseline's dependence on the Apex HUD was a **shortcut it chose because it was available**, not something the task requires (shortcut learning, Geirhos et al., 2020).
- Fortnite and Free Fire show the same pattern most strongly: under 10% for the baseline, 96–99% for the masked model.
- Training was stable: validation accuracy reached 99.4% (epoch 4) with no sign of overfitting.

### EfficientNet-B0 comparison

To check whether these findings are a property of the data or a quirk of ResNet-18, a different architecture (EfficientNet-B0, ImageNet-pretrained) was trained on the same leakage-safe split with the same settings and given the same masking tests. Its best checkpoint was epoch 5 (validation accuracy 100%).

![Loss Curve EfficientNet](images/loss_curve_effnet.png)

| Test                             | ResNet-18 | EfficientNet-B0 |
| -------------------------------- | --------- | --------------- |
| A: normal                        | 99.40%    | **99.65%**      |
| B: HUD masked                    | 95.45%    | 97.40%          |
| C: random control                | 99.05%    | 99.60%          |
| D: union mask                    | 67.70%    | 78.25%          |
| Drop from hiding the HUD (A − B) | −3.95     | −2.25           |
| Drop from a random patch (A − C) | −0.35     | −0.05           |

**HUD effect per game** (drop with the HUD hidden minus drop with an equal-sized random patch hidden):

| Game           | ResNet-18 | EfficientNet-B0 |
| -------------- | --------- | --------------- |
| Apex Legends   | **+30.5** | **+15.0**       |
| Minecraft      | +3.5      | +5.0            |
| Free Fire      | +1.5      | +1.5            |
| Genshin Impact | +1.0      | 0.0             |
| Fortnite       | +0.5      | +0.5            |
| God of War     | 0.0       | 0.0             |
| Roblox         | 0.0       | 0.0             |
| Terraria       | 0.0       | 0.0             |
| Among Us       | −0.5      | 0.0             |
| Forza Horizon  | −0.5      | 0.0             |

**Observations:**

- **The same games depend on their HUD in both architectures:** Apex Legends clearly, Minecraft slightly, and essentially none of the others. The Apex HUD shortcut comes from the data (a distinctive, easy cue), not from a quirk of ResNet-18.
- **EfficientNet-B0 relies on it less:** hiding the Apex HUD costs 15.0 points instead of 34.0 (Apex accuracy 99.5% → 84.5%), and accuracy with half the screen hidden (test D) is higher (78.25% vs. 67.70%).
- **EfficientNet-B0 is slightly more accurate overall** (99.65% vs. 99.40%) and gets Apex Legends right 99.5% of the time (ResNet-18: 96.5%), so at least 6 of the 7 Apex loading-screen frames that ResNet-18 confused with Genshin Impact are classified correctly.

## 3. Challenges Encountered & Solutions

| Issue                                                                                                                                  | Status              | Resolution                                                                                                                                            |
| -------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Near-duplicate frames leak between train and test, inflating accuracy                                                                  | ✅ Fixed            | Perceptual-hash grouping with a group-level split, verified by counting leftover twins                                                                |
| Images are RGBA, but pretrained models expect RGB                                                                                      | ✅ Fixed            | Convert every image to RGB when loading                                                                                                               |
| Standard square resizing and augmentation would distort or move HUD elements                                                           | ✅ Fixed            | 16:9 input size (224×384); no flips, rotations or crops                                                                                               |
| A plain `pip install torch` can install a CPU-only build                                                                               | ✅ Handled          | Installed the CUDA build of PyTorch; verified the RTX 4050 is detected                                                                                |
| DataLoader worker processes can hang in Jupyter on Windows                                                                             | ✅ Prevented        | `num_workers = 0` on Windows                                                                                                                          |
| Training accuracy reached 100% (possible overfitting)                                                                                  | ✅ Checked          | Validation and test accuracy stay within 1% (99.3–99.4%); the best checkpoint by validation accuracy (epoch 2) is used                                |
| Among Us formed one large duplicate group (202 images), slightly above the expected size                                               | ✅ Checked          | Inspected example pairs: they are identical static screens (victory screens, menus), so the grouping is correct and the threshold was kept at 6       |
| A fixed pixel-change threshold found no HUD in any game (frames come from many videos; HUDs contain changing numbers)                  | ✅ Fixed            | Switched to averaging signed edges across frames, with a threshold relative to each game's background                                                 |
| The HUD detector also flagged fixed-position game content (Forza's chase-camera car, Terraria's centered player)                       | ✅ Fixed            | Excluded those regions with `HUD_EXCLUDE_BOXES`; Forza's Grad-CAM ratio dropped from 0.99 to 0.90, confirming the model looks at the car, not the HUD |
| Among Us's HUD was barely detected (0.9%) because many of its frames are menus, so the first masking test hid only its settings button | ✅ Fixed            | Added its task bar, task list and action buttons by hand (27.3% of the screen); accuracy stayed at 100%, confirming it is recognized from its content |
| Grad-CAM heatmaps are coarse (7×12 resolution)                                                                                         | ⏳ Known limitation | Findings are confirmed numerically with the HUD-masking tests                                                                                         |
| The union mask covers 50.7% of the screen, so test D mixes "lost HUD" with "lost game content"                                         | ⏳ Known limitation | The HUD-masked vs. random-control comparison (B vs. C) is used as the main result                                                                     |
| pHash only links frames that look alike; different-looking frames from the same video can still cross splits                           | ⏳ Known limitation | Will be noted in the final report                                                                                                                     |

## 4. Next Steps (Before Final Submission)

- [x] Train the ResNet-18 baseline on the leakage-safe split and evaluate it
- [x] Leakage experiment: train the same model on the naive split and compare accuracies
- [x] Detect each game's HUD automatically (consistent-edge analysis)
- [x] Grad-CAM heatmaps and HUD attention share per game
- [x] HUD-masking tests: normal vs. HUD masked vs. random-mask control
- [x] Optional: model trained with HUDs masked
- [x] Optional: EfficientNet-B0 comparison
- [x] Record 5-min demo video
- [x] Write complete README.md with results
