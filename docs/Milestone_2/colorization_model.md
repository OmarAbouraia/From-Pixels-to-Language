# Milestone 2 — Colorization Model & Training

Owner: Hossam · Code: `src/colorization/model.py`, `src/colorization/train.py`, `configs/colorization.yaml`
Tests: `tests/test_colorization_model.py` · Colab: `Notebooks/Experiments/phase2_colorization_training.ipynb`

Builds on the data and evaluation contract in `colorization_data_contract.md`.

---

## 1. Quick start

```bash
python -m src.colorization.train --mode frozen      # Experiment A
python -m src.colorization.train --mode finetune    # Experiment B
python -m src.colorization.train --mode frozen --test-only   # final test score of a run
```

```python
from src.colorization import ColorizationModel, load_colorization_model

model = ColorizationModel()                   # loads checkpoints/finetuning_best_model.pth, frozen encoder
rgb = model(batch["grayscale"])               # [B, 1, H, W] -> [B, 3, H, W] in [0, 1]

model, ckpt = load_colorization_model("outputs/colorization/frozen/best_model.pth", device="cuda")
```

## 2. Architecture

U-Net-style encoder–decoder on the shared `VisualEncoder` (not reimplemented).

| Stage | Operation | Output (224 input) |
|---|---|---|
| Encoder | `VisualEncoder(grayscale)` | stem 64@112, layer1 64@56, layer2 128@28, layer3 256@14, layer4 512@7 |
| up3 | upsample layer4 ×2, concat layer3, 2×(conv3×3-BN-ReLU) | 256@14 |
| up2 | upsample, concat layer2, 2×conv | 128@28 |
| up1 | upsample, concat layer1, 2×conv | 64@56 |
| up0 | upsample, concat stem, 2×conv | 64@112 |
| Final | upsample to 224, concat grayscale input, 2×conv → 32 ch | 32@224 |
| Head | 1×1 conv → 3 ch, sigmoid | 3@224 in [0, 1] |

Choices:

- **Bilinear upsampling + conv** instead of transposed convolution, to avoid checkerboard artifacts.
- **Grayscale input as a final skip** (`input_skip: true`). The input already holds the exact luminance and the fine edges that the stride-2 stem loses, so the decoder mainly has to add colour. `--no-input-skip` gives the plain "upsample → 1×1 conv → sigmoid" head for comparison.
- **Sigmoid output**, matching the `[0, 1]` target. No normalization of the target.
- A frozen encoder runs under `torch.no_grad()` (no autograd graph through it), which saves GPU memory.

## 3. Training

| Setting | Value | Why |
|---|---|---|
| Loss | L1 | Same quantity as the MAE metric; less washed-out colours than MSE |
| Optimizer | Adam, decoder LR 1e-3 | |
| Encoder LR (finetune) | 1e-4 | 10× lower, same as the M1 fine-tuning LR, so pretrained features are not destroyed early |
| Scheduler | Cosine over all epochs | |
| Epochs / batch | 15 / 32 | |
| Mixed precision | On (CUDA) | Loss computed in float32 |
| Selection | Best val PSNR, validated every epoch | |

Freezing uses `encoder.freeze()` / `encoder.unfreeze()` only (through `model.freeze_encoder()` / `unfreeze_encoder()`), which also keeps the encoder's BatchNorm statistics fixed when frozen. In frozen mode the encoder is not in the optimizer at all.

## 4. Outputs (`outputs/colorization/<mode>/`)

`best_model.pth` (full model state + config, enough for inference), `last_checkpoint.pth` (+ optimizer/scheduler, for `--resume`), `history.csv/json`, `grids/epoch_XX.png` (fixed validation batch), `curves.png`, `results.json`, and after `--test-only`, `test_examples.png` with test metrics added to `results.json`.

## 5. Results

| Model | Val PSNR (dB) | Val MAE | Test PSNR (dB) | Test MAE |
|---|---:|---:|---:|---:|
| Grayscale copied to RGB (baseline) | 23.19 | 0.0582 | 23.12 | 0.0580 |
| Frozen encoder (best epoch 14) | 24.44 | 0.0469 | – | – |
| **Fine-tuned encoder (best epoch 12)** | **24.57** | **0.0463** | **24.40** | **0.0469** |

- Both models beat the no-colour baseline; fine-tuning is slightly better (+0.13 dB val PSNR).
- The fine-tuned model was chosen by validation PSNR; the test split was scored once, only for the final model.
- Fine-tuning shows mild overfitting: train loss kept falling (0.038 at epoch 15) while val PSNR peaked at epoch 12.
- Test scores are close to validation, so the model generalizes to unseen images.
