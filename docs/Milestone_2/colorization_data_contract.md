# Milestone 2 — Colorization Data & Evaluation Contract

Owner: Mariam Ibrahim · Code: `src/colorization/dataset.py`, `src/colorization/evaluate.py`
Tests: `tests/test_colorization_dataset.py`, `tests/test_colorization_evaluate.py`

This document describes what the colorization data pipeline produces and how to use it. It follows `interface_contracts.md` section 3.

---

## 1. Quick start (for the model / training code)

Run from the repository root.

```python
from src.colorization import create_colorization_loaders, evaluate_colorization

train_loader, val_loader, test_loader = create_colorization_loaders(
    batch_size=32,
    num_workers=0,        # raise on Colab/Linux; keep 0 on Windows if workers hang
    pin_memory=False,     # True on a CUDA machine
)

for batch in train_loader:
    grayscale = batch["grayscale"]   # [B, 1, 224, 224] model input
    target    = batch["rgb"]         # [B, 3, 224, 224] ground truth
    ...

metrics = evaluate_colorization(model, val_loader, device="cuda")
# {"psnr": <mean dB>, "mae": <mean>, "num_images": 1198}
```

`include_test=False` skips loading (and downloading) `CUB_test` while developing.

The dataset does **not** import or load `VisualEncoder`. The model owns the encoder and receives these batches.

---

## 2. Batch contract

| Key | Shape | dtype | Range | Role |
|---|---|---|---|---|
| `grayscale` | `[B, 1, H, W]` | `float32` | `[0, 1]` | Model input |
| `rgb` | `[B, 3, H, W]` | `float32` | `[0, 1]` | Target |

- `H = W = encoder.input_size` from `configs/milestone_2.yaml` (currently 224). Passing `image_size=` overrides it.
- No ImageNet normalization anywhere: `VisualEncoder` normalizes its input internally, and the target must stay in `[0, 1]`.
- The batch is a plain dict built by PyTorch's default collate; there are no other keys.

---

## 3. Splits

| Split | Source | Images | Augmentation | Shuffle |
|---|---|---:|---|---|
| Train | `Multimodal-Fatima/CUB_train`, `train_indices` | 4,795 | Random horizontal flip | Yes (seeded, `seed=42`) |
| Validation | `Multimodal-Fatima/CUB_train`, `val_indices` | 1,198 | None | No |
| Test | `Multimodal-Fatima/CUB_test` (all records) | 5,794 | None | No |

Train/validation reuse the Phase 1 file `outputs/eda/split_indices.json`, so they match classification and captioning. 4,795 + 1,198 = 5,993 of 5,994 records: one exact duplicate was excluded in Phase 1, and that decision is kept.

Use validation for model selection. Use the test split only for the final reported numbers.

---

## 4. Preprocessing decisions

### 4.1 Pairing: grayscale is computed from the transformed RGB

```text
PIL image → convert("RGB") → [train: RandomHorizontalFlip] → Resize(H, W) → ToTensor  =  rgb
grayscale = 0.299·R + 0.587·G + 0.114·B   (computed from that rgb tensor)
```

The random transform runs once, on the RGB image, so the grayscale input and RGB target can never disagree on a flip or resize. No RNG synchronization is needed.

The weights are ITU-R BT.601 luma and sum to 1, so values stay in `[0, 1]`. This is the same formula `PIL.Image.convert("L")` uses, but it is not bit-identical, because PIL rounds to 8-bit integers and this is computed in float32. The tests check against the formula above (`rgb_to_grayscale`).

### 4.2 Augmentation

| Transform | Used | Reason |
|---|---|---|
| Horizontal flip | Train only | Safe; does not change colours |
| Rotation (used in Phase 1) | No | Black fill corners would become part of the colour target |
| Colour jitter | No | Would change the ground-truth colours |
| Resize to square | Yes | Fixed encoder input; may distort aspect ratio (same as Phase 1) |

### 4.3 Images that are already grayscale

`find_grayscale_records()` scans records for images with no colour. In the train/validation records, **4** are grayscale: `[726, 1868, 1950, 2764]`. Three are in train and one is in validation. Their target is colourless (R = G = B).

They are **kept**. Removing them would change the shared split. Their effect is small (4 of 5,993 images). If the team later decides to drop them, filter the indices passed to `ColorizationDataset` rather than editing the split file.

---

## 5. Evaluation

`src/colorization/evaluate.py`:

| Function | Returns | Notes |
|---|---|---|
| `mae(pred, target)` | `[B]` per-image MAE | lower is better |
| `psnr(pred, target, max_val=1.0)` | `[B]` per-image PSNR (dB) | higher is better |
| `evaluate_colorization(model, loader, device)` | `{"psnr", "mae", "num_images"}` | calls `model(batch["grayscale"])`; restores train mode after |
| `save_comparison_grid(gray, pred, rgb, path)` | path | rows of grayscale / predicted / original, each labelled with PSNR and MAE |

Conventions:

- **Per-image, then averaged.** Each image gets its own MSE/MAE. The split score is the mean over images.
- **Predictions are clamped to `[0, 1]`** before scoring, so a model without a final sigmoid is scored on the image it would display.
- **`PSNR = 10·log10(1 / max(MSE, 1e-10))`**. A perfect prediction scores 100 dB instead of infinity, so one exact match cannot break the average.

### Reference point

Copying the grayscale input into all three channels (no colour at all) scores:

| Baseline | Split | Images | PSNR (dB) | MAE |
|---|---|---:|---:|---:|
| Grayscale copied to RGB | Validation | 1,198 | 23.19 | 0.0582 |
| Grayscale copied to RGB | Test | 5,794 | 23.12 | 0.0580 |

A trained colorization model should beat this. The trained model's results, which do beat it on both splits, are in `colorization_model.md` §5.

---

## 6. Final results — independent verification

The final model (`outputs/colorization/finetune/best_model.pth`, fine-tuned encoder, best epoch 12; see `colorization_model.md`) was re-scored independently with `evaluate_colorization` on the full splits.

### 6.1 Metrics

| Model | Split | Images | PSNR (dB) | MAE |
|---|---|---:|---:|---:|
| Grayscale copied to RGB (baseline) | Validation | 1,198 | 23.19 | 0.0582 |
| **Fine-tuned model** | Validation | 1,198 | **24.57** | **0.0463** |
| Grayscale copied to RGB (baseline) | Test | 5,794 | 23.12 | 0.0580 |
| **Fine-tuned model** | Test | 5,794 | **24.40** | **0.0469** |

These match the numbers reported in `colorization_model.md` §5 to the printed precision, on both splits. Against the baseline, the model gains **+1.28 dB PSNR** and lowers **MAE by 19%** on test.

### 6.2 Per-image analysis (test)

| | All 5,794 images | Without the 4 grayscale originals |
|---|---:|---:|
| Images where the model beats the baseline | 71.2% | 71.2% |
| Median PSNR gain over baseline | +1.63 dB | +1.64 dB |
| Largest gain | +17.2 dB | +17.2 dB |
| Largest loss | −77.5 dB | −25.3 dB |

The −77.5 dB "loss" comes from the 4 test photos that are already grayscale. For them, copying the grayscale reproduces the target exactly, so the baseline scores the 100 dB cap. The model still scores 22.5–35.5 dB on them. Leaving them out changes the mean PSNR by less than 0.01 dB.

### 6.3 Qualitative findings

| Figure | What it shows |
|---|---|
| ![Random test images](figures/colorization/test_random.png) | **Random test images.** Backgrounds get plausible colours: blue sky, green or brown foliage, wood. Bright, species-specific plumage is mostly lost and comes out muted or sepia, for example the red/blue/green bunting and the yellow belly. |
| ![Largest gains](figures/colorization/test_best.png) | **Largest gains over grayscale.** Birds against open sky. The large, smooth background is predictable, so most of the image gets the right colour. |
| ![Smallest gains](figures/colorization/test_worst.png) | **Smallest gains.** Photos that are grey or nearly grey in the original. The model adds believable colour (green grass, blue sky) that the target does not have, and PSNR penalizes it. These are metric artifacts more than model failures. |

**Interpretation.** The L1 loss rewards the colour that minimizes average error. When a region could be several colours (a bird's plumage), the best average is a desaturated mix. When context fixes the colour (sky, vegetation), the model is confident. This is the expected behaviour of a per-pixel regression loss on this task. It explains why the PSNR gain is moderate (+1.3 dB) even though the outputs look clearly colourized. Possible improvements, out of scope for this milestone: predicting chroma in Lab space, classification over colour bins, or a perceptual/adversarial loss.

### 6.4 Comparison with published models

The model is benchmarked against the published open-source colorizers of Zhang et al. (ECCV16 and SIGGRAPH17), with the same test images and the same metric code. Results and analysis are in `colorization_benchmark.md`. In short: ours 24.46 dB, SIGGRAPH17 24.13 dB, ECCV16 22.13 dB on 1,000 test images.

### 6.5 Reproducing

Put the trained checkpoint at `outputs/colorization/finetune/best_model.pth`, then run from the repository root:

```python
from src.colorization import load_colorization_model, create_colorization_loaders, evaluate_colorization

model, ckpt = load_colorization_model("outputs/colorization/finetune/best_model.pth")
_, val_loader, test_loader = create_colorization_loaders(batch_size=32)
print(evaluate_colorization(model, val_loader))    # psnr ≈ 24.57, mae ≈ 0.0463
print(evaluate_colorization(model, test_loader))   # psnr ≈ 24.40, mae ≈ 0.0469
```

---

## 7. Decisions (closed)

- **Image resolution: 224 × 224**, from `encoder.input_size` in `configs/milestone_2.yaml`. The final models were trained and evaluated at this size.
- **Naturally grayscale images: kept.** Train/validation contain 4 (`[726, 1868, 1950, 2764]`), and the test set contains 4 more (`CUB_test` records `[193, 1764, 2472, 3082]`). They are under 0.1% of each split, so they do not noticeably change the reported means. The final models were trained and scored with them included.
