# Milestone 2 — Shared Visual Encoder

## 1. Overview

The Shared Visual Encoder is a reusable ResNet18-based feature extraction component used by both Milestone 2 tasks:

- Image Colorization.
- Image-to-Text Generation (Image Captioning).

It is initialized using the best Fine-Tuned ResNet18 checkpoint from Milestone 1.

The encoder removes the original 200-class classification head and exposes intermediate feature maps through a unified interface.

**Implementation:** `src/models/visual_encoder.py`

**Main Class:** `VisualEncoder`

## 2. Architecture and Initialization

- Backbone: ResNet18.
- Initial weights: Milestone 1 Fine-Tuned ResNet18 checkpoint.
- Original classification head: Removed and replaced with `nn.Identity()`.
- Output: Multi-scale visual representations.
- The encoder does not produce classification predictions.

Checkpoint location:

`checkpoints/finetuning_best_model.pth`

The checkpoint is not committed to GitHub. Each environment must provide the checkpoint separately.

## 3. Input Contract

The encoder accepts RGB and grayscale image tensors.

| Property | Requirement |
|---|---|
| Data type | `torch.float32` |
| Value range | `[0, 1]` |
| Tensor format | `[B, C, H, W]` |
| RGB channels | `3` |
| Grayscale channels | `1` |
| Recommended image size | `224 × 224` |

### Grayscale Handling

For grayscale inputs, the encoder internally repeats the single channel three times to create a three-channel tensor.

Task-specific datasets do not need to replicate grayscale channels themselves.

### Normalization

ImageNet normalization is applied internally using:

- Mean: `[0.485, 0.456, 0.406]`
- Standard deviation: `[0.229, 0.224, 0.225]`

**Important:** Do not apply ImageNet normalization before passing images to the encoder. This normalization must happen exactly once.

For Colorization, the RGB target images must remain in `[0, 1]` and must not be normalized using the encoder's normalization parameters.

## 4. Output Contract

The encoder returns a dictionary containing six feature representations.

For a batch of images with dimensions `224 × 224`:

| Feature Key | Tensor Shape | Description |
|---|---|---|
| `stem` | `[B, 64, 112, 112]` | Initial convolution features |
| `layer1` | `[B, 64, 56, 56]` | First residual block |
| `layer2` | `[B, 128, 28, 28]` | Second residual block |
| `layer3` | `[B, 256, 14, 14]` | Third residual block |
| `layer4` | `[B, 512, 7, 7]` | Deep semantic features |
| `pooled` | `[B, 512]` | Global average pooled representation |

All outputs are PyTorch tensors.

## 5. Usage by Downstream Models

### 5.1 Image Colorization

The Colorization model can use intermediate feature maps as skip connections in an encoder-decoder architecture.

Example:

```python
features = encoder(grayscale_images)

stem = features["stem"]
layer1 = features["layer1"]
layer2 = features["layer2"]
layer3 = features["layer3"]
layer4 = features["layer4"]
```

The decoder is responsible for reconstructing the RGB image.

Expected target format:

`[B, 3, 224, 224]`

The target RGB tensor must remain in `[0, 1]`.

### 5.2 Image Captioning

The Captioning model can use the spatial and global representations.

Example:

```python
features = encoder(rgb_images)

spatial_features = features["layer4"]
global_features = features["pooled"]
```

The spatial feature map can be transformed into a sequence of visual tokens:

```python
visual_tokens = spatial_features.flatten(2).transpose(1, 2)
```

For a `224 × 224` input, the resulting shape is:

`[B, 49, 512]`

These visual tokens can be passed to the Captioning Decoder.

## 6. Freezing and Fine-Tuning

The encoder provides two methods:

### Freeze

```python
encoder.freeze()
```

- Disables gradient computation for backbone parameters.
- Sets the backbone to evaluation mode.
- Prevents BatchNorm running statistics from changing.

This is required for the Captioning task.

### Unfreeze

```python
encoder.unfreeze()
```

- Enables gradients for backbone parameters.
- Restores the backbone's training mode according to the encoder's current mode.

Colorization may use either frozen feature extraction or fine-tuning, depending on the selected experiment.

## 7. Device Compatibility

The encoder supports CPU and CUDA execution.

Example:

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

encoder = VisualEncoder(
    checkpoint_path="checkpoints/finetuning_best_model.pth"
)

encoder = encoder.to(device)
```

Input tensors must be moved to the same device as the encoder.

## 8. API Reference

| Method | Purpose |
|---|---|
| `VisualEncoder(checkpoint_path)` | Initialize the encoder |
| `forward(images)` | Return all feature maps |
| `forward_features(images)` | Extract multi-scale features |
| `forward_global(images)` | Return global representation |
| `load_m1_checkpoint(path)` | Load Milestone 1 weights |
| `freeze()` | Freeze backbone and BatchNorm statistics |
| `unfreeze()` | Enable backbone training |

## 9. Testing and Verification

The implementation has passed:

- RGB input tests.
- Grayscale input tests.
- Invalid input tests.
- Multi-scale output shape tests.
- Global feature extraction tests.
- Checkpoint loading tests.
- Freeze and unfreeze tests.
- BatchNorm behavior tests.

Actual Milestone 1 checkpoint verification:

| Verification | Result |
|---|---|
| Checkpoint loading | Passed |
| Conv1 weight comparison | Passed |
| Layer1 weight comparison | Passed |
| Classification head removal | Passed |

Test results:

- Visual Encoder tests: **12 passed**
- Full project regression tests: **61 passed**

## 10. Integration Rules

All downstream models must follow these rules:

1. Import and reuse `VisualEncoder` instead of implementing another ResNet18 backbone.
2. Use the agreed input format and normalization contract.
3. Access features through the returned dictionary.
4. Do not modify the shared encoder implementation to accommodate task-specific decoder requirements without coordination.
5. Keep task-specific model components separate from the shared encoder.
6. Ensure input tensors and encoder parameters are on the same device.
7. Captioning must use a frozen encoder.
8. Colorization can independently configure freezing or fine-tuning.

---

**Owner:** Omar — Shared Encoder & Integration

**Milestone:** Deep Learning — Milestone 2