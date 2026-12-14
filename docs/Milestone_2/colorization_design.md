# Milestone 2 — Image Colorization Design

## 1. Purpose

This document defines the technical design and implementation guidelines for Task 2.1: Image Colorization.

It establishes the required functionality, proposed architecture, dataset pipeline, shared encoder integration, training strategy, evaluation methods, and expected deliverables.

The goal is to provide a consistent technical direction for the Colorization team while allowing implementation-specific decisions to be finalized by the responsible developers.

### Responsible Team Members

| Member | Responsibility |
|---|---|
| Hossam | Colorization Model, Decoder, Training |
| Mariam Ibrahim | Dataset Preparation, DataLoaders, Evaluation |
| Omar | Shared Encoder and Integration |

---

# 2. Official Assignment Requirements

According to the project description, Task 2.1 requires:

> Colorize grayscale images using your trained encoder as the backbone of an image-to-image model (for example, an encoder–decoder or U-Net).

The assignment also specifies that grayscale/color pairs do not need to be provided separately.

They can be generated from the original dataset:

- Convert every original image to grayscale.
- Keep the original RGB image.
- Use the grayscale image as the model input.
- Use the original RGB image as the ground-truth target.

### Mandatory Requirements

1. Use the trained visual encoder from Milestone 1.
2. Accept grayscale images as input.
3. Generate colorized RGB images.
4. Implement an image-to-image architecture.
5. Train and evaluate the Colorization model.

The assignment does not mandate a specific decoder architecture, loss function, optimizer, or encoder fine-tuning strategy.

These remain implementation decisions.

---

# 3. Proposed Architecture

## 3.1 High-Level Architecture

The proposed architecture follows an Encoder–Decoder design inspired by U-Net.

It consists of:

1. Shared ResNet18 Visual Encoder.
2. Multi-scale visual feature extraction.
3. Trainable Colorization Decoder.
4. RGB reconstruction output.

### Architecture Overview

```text
                 Grayscale Image
                   [B, 1, H, W]
                         |
                         v
              Shared Visual Encoder
                  ResNet18
                         |
          Multi-scale Feature Extraction
                         |
       +-----------------+-----------------+
       |                 |                 |
       v                 v                 v
     Layer 1           Layer 2           Layer 3
       |                 |                 |
       +-----------------+-----------------+
                         |
                         v
                       Layer 4
                         |
                         v
                 Decoder / Upsampling
                         |
                 Skip Connections
                         |
                         v
                  RGB Reconstruction
                         |
                         v
                  Colorized Image
                   [B, 3, H, W]
```

This is a conceptual architecture. The exact decoder blocks, number of channels, and fusion operations are implementation decisions owned by Hossam.

## 3.2 Shared Visual Encoder

Implementation:

`src/models/visual_encoder.py`

Checkpoint:

`checkpoints/finetuning_best_model.pth`

Architecture:

Fine-tuned ResNet18 from Milestone 1, with its original classification head removed.

The encoder is shared between Colorization and Captioning.

### Input

The encoder accepts:

```text
[B, 1, H, W]
```

The grayscale input is automatically repeated across three channels.

ImageNet normalization is applied internally by the encoder.

Therefore, the Colorization Dataset must provide grayscale images in `[0, 1]` without external ImageNet normalization.

### Extracted Features

For a 224×224 input:

| Feature | Shape | Description |
|---|---|---|
| `stem` | `[B, 64, 112, 112]` | Initial convolution features |
| `layer1` | `[B, 64, 56, 56]` | Early visual features |
| `layer2` | `[B, 128, 28, 28]` | Intermediate features |
| `layer3` | `[B, 256, 14, 14]` | High-level features |
| `layer4` | `[B, 512, 7, 7]` | Deep semantic features |
| `pooled` | `[B, 512]` | Global representation |

These dimensions are based on 224×224 inputs. They change with image resolution.

### Feature Usage

The proposed decoder can use multi-scale features:

- `layer4` provides deep semantic information.
- `layer3` and `layer2` provide intermediate spatial information.
- `layer1` and `stem` preserve finer spatial details.

This allows the decoder to combine semantic information with spatial details during reconstruction.

The exact feature-fusion strategy should be selected by Hossam.

---

# 4. Colorization Dataset Design

## 4.1 Dataset Responsibilities

Owner: Mariam Ibrahim

The dataset pipeline is responsible for creating paired grayscale and RGB samples from the original images.

Each original image generates:

- One grayscale input.
- One corresponding RGB target.

The original RGB image must be preserved as the ground-truth target.

## 4.2 Sample Contract

Each dataset sample must provide:

```python
{
    "grayscale": grayscale_tensor,
    "rgb": rgb_tensor
}
```

Expected specifications:

| Field | Shape | Data Type | Value Range |
|---|---|---|---|
| `grayscale` | `[1, H, W]` | `float32` | `[0, 1]` |
| `rgb` | `[3, H, W]` | `float32` | `[0, 1]` |

The spatial dimensions of both tensors must match.

## 4.3 Dataset Preparation Workflow

```text
Original RGB Images
        |
        v
Dataset Inspection
        |
        v
Train / Validation / Test Splits
        |
        v
Generate Grayscale Versions
        |
        v
Apply Paired Transformations
        |
        v
Create Dataset Samples
        |
        v
DataLoaders
```

The dataset splitting strategy should follow the project dataset instructions and avoid leakage between splits.

## 4.4 Transformations

Geometric transformations must be synchronized between the grayscale input and RGB target.

Examples:

- Random horizontal flipping.
- Random cropping.
- Resizing.

If a transformation changes the spatial arrangement of the RGB image, the same transformation must be applied to its grayscale counterpart.

Color-related transformations should not unintentionally change the ground-truth relationship.

## 4.5 Normalization

Important:

- Convert image tensors to `float32`.
- Keep grayscale and RGB pixel values in `[0, 1]`.
- Do not apply ImageNet normalization in the Dataset.
- Do not normalize the RGB target using ImageNet statistics.
- The shared encoder handles normalization internally.

---

# 5. Colorization Model Design

## 5.1 Model Input

The Colorization model receives a grayscale batch:

```text
[B, 1, H, W]
```

## 5.2 Encoder Processing

The grayscale input is passed to the shared Visual Encoder.

The encoder returns multi-scale features that can be consumed by the decoder.

The encoder should not be reimplemented inside the Colorization model.

## 5.3 Decoder Processing

The decoder is responsible for reconstructing an RGB image from the encoder features.

The proposed approach is a U-Net-like decoder with:

- Upsampling operations.
- Feature fusion.
- Skip connections.
- Convolutional refinement blocks.
- RGB output projection.

The decoder should progressively recover spatial resolution while combining information from the encoder.

The precise number of decoder stages, channels, and operations remains an implementation decision.

## 5.4 Model Output

Expected output:

```text
[B, 3, H, W]
```

The output must:

- Represent an RGB image.
- Match the spatial dimensions of the target.
- Be compatible with the target value range `[0, 1]`.

A sigmoid output activation is one possible approach to constrain predictions to `[0, 1]`. Its use should be evaluated alongside the selected loss function and output design.

---

# 6. Encoder Training Strategy

Two experiments are proposed.

## Experiment A — Frozen Encoder

The shared ResNet18 encoder remains frozen.

Only the Colorization decoder is trained.

Advantages:

- Preserves the Milestone 1 representation.
- Reduces trainable parameters.
- Reduces training cost.
- Provides a useful baseline.

## Experiment B — Fine-Tuned Encoder

The encoder is allowed to update during Colorization training.

Advantages:

- Allows visual features to adapt to the Colorization task.
- May improve reconstruction quality.
- Allows the encoder to learn task-specific representations.

Potential disadvantages:

- Higher computational cost.
- Greater risk of overfitting.
- Requires careful learning-rate selection.

The existing shared encoder provides:

```python
encoder.freeze()
encoder.unfreeze()
```

These methods should be used instead of manually modifying the backbone's training behavior.

### Experiment Comparison

The experiments should use comparable:

- Dataset splits.
- Input resolutions.
- Evaluation procedures.
- Training configurations where practical.

The team should compare validation performance and visual quality before deciding which strategy to retain.

**Note:** Comparing frozen and fine-tuned configurations is a proposed experiment, not an explicit assignment requirement.

---

# 7. Training Strategy

Owner: Hossam

The training pipeline should include:

1. Dataset and DataLoader initialization.
2. Shared encoder initialization.
3. Colorization decoder initialization.
4. Model configuration.
5. Loss function selection.
6. Optimizer initialization.
7. Training loop.
8. Validation loop.
9. Best-checkpoint selection.
10. Training history and result logging.

## 7.1 Loss Function

The project description does not specify a mandatory Colorization loss.

Possible approaches include:

- Mean Absolute Error (MAE / L1).
- Mean Squared Error (MSE / L2).
- Combined reconstruction losses.

The selected loss should be justified based on the reconstruction objective and experimental results.

The final decision belongs to Hossam.

## 7.2 Optimizer and Hyperparameters

The optimizer, learning rate, batch size, number of epochs, and scheduler should be selected experimentally.

The team should document:

- Optimizer.
- Learning rate.
- Batch size.
- Number of epochs.
- Learning-rate scheduler, if used.
- Encoder training configuration.
- Best validation checkpoint.

These values should not be treated as fixed project requirements.

## 7.3 Checkpointing

The training pipeline should save the best model based on a clearly documented validation criterion.

The checkpoint should contain enough information to reproduce inference, including the model state and relevant configuration.

---

# 8. Evaluation Strategy

Owner: Mariam Ibrahim

The evaluation pipeline should compare predicted RGB images against their original RGB targets.

## 8.1 Quantitative Metrics

### PSNR

Peak Signal-to-Noise Ratio measures reconstruction quality.

Higher PSNR generally indicates lower pixel-level reconstruction error.

### MAE

Mean Absolute Error measures the average absolute difference between predicted and target pixel values.

Lower MAE indicates smaller average reconstruction error.

Both metrics should be calculated using compatible image ranges and consistent evaluation procedures.

## 8.2 Qualitative Evaluation

The team should generate visual comparisons containing:

1. Original RGB image.
2. Grayscale input.
3. Predicted colorized image.

These comparisons help identify visual artifacts and color reconstruction problems that may not be obvious from numerical metrics alone.

## 8.3 Evaluation Requirements

- Evaluate on the validation and test splits.
- Do not select the final model based on test-set performance.
- Use consistent image ranges for metric calculations.
- Save representative predictions.
- Document the final results.

---

# 9. Proposed Module Organization

The following structure is a proposed organization for the Colorization implementation:

```text
src/
└── colorization/
    ├── __init__.py
    ├── dataset.py
    ├── model.py
    ├── train.py
    ├── evaluate.py
    └── inference.py
```

Potential responsibilities:

| File | Responsibility |
|---|---|
| `dataset.py` | Dataset and DataLoader preparation |
| `model.py` | Colorization architecture |
| `train.py` | Training and validation |
| `evaluate.py` | Metrics and evaluation |
| `inference.py` | Colorization predictions |

This structure is a proposal, not a requirement. Existing repository conventions should be considered before creating or moving modules.

---

# 10. Expected Deliverables

## Mariam Ibrahim — Dataset and Evaluation

- Grayscale/RGB pair generation.
- Dataset implementation.
- Synchronized transformations.
- Train/validation/test DataLoaders.
- PSNR and MAE implementation.
- Visual comparison utilities.
- Dataset documentation.

## Hossam — Model and Training

- Colorization architecture.
- Decoder implementation.
- Shared encoder integration.
- Training and validation pipeline.
- Encoder freezing/fine-tuning experiments.
- Best model checkpoint.
- Evaluation results.
- Sample predictions.
- Model documentation.

## Omar — Integration

- Verify shared encoder compatibility.
- Review feature usage.
- Integrate dataset and model components.
- Verify inference.
- Add integration tests.
- Preserve Milestone 1 functionality.

---

# 11. Definition of Done

The Colorization task is considered complete when:

- Grayscale/RGB pairs are prepared correctly.
- Dataset outputs follow the agreed contract.
- The shared Milestone 1 encoder is used.
- The image-to-image model is implemented.
- Training and validation work.
- The model generates RGB images with the expected dimensions.
- Evaluation metrics are available.
- A final checkpoint is saved.
- Representative predictions are documented.
- Integration tests pass.

---

# 12. Decisions and Status

| Item | Status |
|---|---|
| Use trained M1 visual encoder | Required |
| Grayscale input and original RGB target | Required |
| Image-to-image architecture | Required |
| Shared ResNet18 encoder | Agreed |
| U-Net-like decoder | Proposed |
| Multi-scale feature usage | Proposed |
| Frozen vs fine-tuned comparison | Proposed experiment |
| Loss function | Open decision |
| Optimizer and hyperparameters | Open decision |
| Final decoder implementation | Hossam |
| Dataset implementation | Mariam Ibrahim |

---

# 13. Related Documentation

- `shared_encoder.md`
- `architecture_design.md`
- `interface_contracts.md`
- `implementation_plan.md`
- `captioning_design.md`

**Document Status:** Initial Colorization Technical Design

Any changes affecting shared interfaces must be communicated to Omar and the relevant team members before integration.