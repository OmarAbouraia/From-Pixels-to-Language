# Milestone 2 — Interface Contracts

## 1. Purpose

This document defines the shared interfaces and data contracts for Milestone 2.

Its purpose is to ensure that independently developed components can be integrated without inconsistencies in:

- Input and output formats.
- Tensor dimensions and data types.
- Pixel value ranges and normalization.
- Feature extraction and encoder usage.
- Dataset and DataLoader outputs.
- Model and training responsibilities.

These contracts define what each component must provide, while leaving implementation details to the responsible team member.

---

# 2. Shared Visual Encoder

## 2.1 Encoder Reference

Implementation:

`src/models/visual_encoder.py`

Selected checkpoint:

`checkpoints/finetuning_best_model.pth`

Architecture: Fine-tuned ResNet18 with its classification head removed.

## 2.2 Input Contract

The encoder accepts:

| Property | Specification |
|---|---|
| Input type | PyTorch Tensor |
| Dimensions | `[B, 3, H, W]` or `[B, 1, H, W]` |
| Data type | `torch.float32` |
| Value range | `[0, 1]` |
| Color format | RGB for 3-channel input |
| Grayscale support | Yes |

Where:

- `B`: Batch size.
- `H`: Image height.
- `W`: Image width.

Grayscale images are automatically converted into three channels inside the encoder.

**Important:** The encoder performs ImageNet normalization internally. No external ImageNet normalization should be applied before passing images to it.

## 2.3 Output Contract

The encoder returns a dictionary containing:

| Feature | Shape at 224×224 | Description |
|---|---|---|
| `stem` | `[B, 64, 112, 112]` | Initial convolution features |
| `layer1` | `[B, 64, 56, 56]` | First ResNet block |
| `layer2` | `[B, 128, 28, 28]` | Second ResNet block |
| `layer3` | `[B, 256, 14, 14]` | Third ResNet block |
| `layer4` | `[B, 512, 7, 7]` | Deep spatial features |
| `pooled` | `[B, 512]` | Global average-pooled features |

The dimensions above assume 224×224 input images. Feature-map dimensions change according to the input resolution.

## 2.4 Encoder Responsibilities

The shared encoder is responsible for:

1. Loading the selected Milestone 1 checkpoint.
2. Removing the original classification head.
3. Processing RGB or grayscale input.
4. Applying ImageNet normalization internally.
5. Extracting multi-scale feature maps.
6. Providing global pooled features.
7. Supporting freezing and unfreezing when required.

The encoder must not contain task-specific decoder logic.

---

# 3. Image Colorization Contracts

## 3.1 Dataset Output

Owner: Mariam Ibrahim

Each dataset sample must provide:

| Field | Shape | Data Type | Range |
|---|---|---|---|
| `grayscale` | `[1, H, W]` | `float32` | `[0, 1]` |
| `rgb` | `[3, H, W]` | `float32` | `[0, 1]` |

Conceptual sample:

```python
{
    "grayscale": grayscale_tensor,
    "rgb": rgb_tensor
}
```

The grayscale image is the model input, while the original RGB image is the ground-truth target.

### Dataset Requirements

- Grayscale images must be generated from their corresponding original RGB images.
- Both images must have matching spatial dimensions.
- Geometric transformations must be synchronized between the grayscale image and its RGB target.
- Pixel values must remain in `[0, 1]`.
- The RGB target must not receive ImageNet normalization.

## 3.2 Colorization Model Input

Owner: Hossam

The colorization model receives the grayscale tensor:

`[B, 1, H, W]`

The grayscale input is passed to the shared Visual Encoder.

The encoder handles grayscale-to-three-channel conversion and ImageNet normalization internally.

## 3.3 Encoder Feature Usage

The colorization decoder may use multi-scale encoder features:

| Feature | Shape at 224×224 | Potential Usage |
|---|---|---|
| `stem` | `[B, 64, 112, 112]` | High-resolution spatial information |
| `layer1` | `[B, 64, 56, 56]` | Early visual details |
| `layer2` | `[B, 128, 28, 28]` | Intermediate features |
| `layer3` | `[B, 256, 14, 14]` | High-level visual features |
| `layer4` | `[B, 512, 7, 7]` | Deep semantic features |

These features can be used through skip connections in a U-Net-like decoder.

The exact decoder architecture and feature-fusion strategy remain the responsibility of the colorization developer.

## 3.4 Colorization Model Output

The model must produce:

| Property | Specification |
|---|---|
| Output shape | `[B, 3, H, W]` |
| Data type | `torch.float32` |
| Output representation | RGB |
| Target representation | RGB |
| Target range | `[0, 1]` |

The predicted image and ground-truth RGB target must have matching dimensions.

The final output must represent a valid RGB image.

## 3.5 Colorization Evaluation

Owner: Mariam Ibrahim

The evaluation pipeline should support:

- PSNR.
- MAE.
- Visual comparison between original and colorized images.

The evaluation must compare predictions against the corresponding original RGB targets.

## 3.6 Encoder Training Strategy

Two experiments are proposed:

1. Frozen encoder: Keep the pretrained ResNet18 parameters fixed and train the decoder.
2. Fine-tuned encoder: Allow the encoder parameters to update during colorization training.

The existing encoder provides `freeze()` and `unfreeze()` functionality.

The experiment configuration and final training strategy are owned by Hossam.

---

# 4. Image Captioning Contracts

## 4.1 Dataset Output

Owner: Mariam Tarek

Each sample must provide:

- An RGB image.
- Its associated caption or captions.

Conceptual sample:

```python
{
    "image": image_tensor,
    "captions": caption_data
}
```

The exact representation of captions will be defined by the captioning dataset implementation.

### Dataset Responsibilities

- Load images and their associated captions.
- Preprocess caption text.
- Build the vocabulary or tokenizer.
- Define special tokens.
- Handle padding and sequence lengths.
- Provide the required attention masks.
- Implement the appropriate collate functionality.

The exact batch representation must be documented by the captioning dataset owner before integration.

## 4.2 Visual Encoder Input

The captioning pipeline uses RGB images.

Input shape:

`[B, 3, H, W]`

The shared encoder handles ImageNet normalization internally.

## 4.3 Encoder Feature Usage

The captioning model must have access to two feature representations:

### A. Spatial Features

Source: `layer4`

Shape at 224×224:

`[B, 512, 7, 7]`

These features can be flattened across their spatial dimensions:

`[B, 49, 512]`

This representation preserves spatial information and can be used by a Transformer decoder or another suitable architecture.

### B. Global Features

Source: `pooled`

Shape:

`[B, 512]`

These features provide a global representation of the image.

They can be used as global context or to initialize a recurrent decoder, depending on the selected architecture.

**Important:** The decoder architecture determines how these representations are consumed. The interface should preserve access to both features.

## 4.4 Captioning Encoder Constraints

The assignment explicitly requires freezing the visual encoder for captioning.

Therefore:

- The Visual Encoder must remain frozen.
- Its parameters must not receive gradient updates.
- Its BatchNorm layers must remain in evaluation mode.
- Trainable projection layers and decoder components are allowed.

The existing `freeze()` functionality should be used.

## 4.5 Caption Decoder

Owner: Logy

The decoder architecture can be selected from the assignment's supported options:

- Transformer.
- RNN.
- LSTM.
- GRU.

The selected decoder must receive the required visual representation and generate caption tokens.

The decoder must support autoregressive generation.

The exact decoder input format, hidden-state representation, and output dimensions depend on the selected architecture and must be documented before integration.

## 4.6 Captioning Output

The decoder must produce token predictions that can be converted into a generated caption.

The generation pipeline must:

1. Start with the appropriate start token.
2. Predict the next token.
3. Feed the generated token back into the decoder.
4. Continue until the end token or the configured maximum sequence length.

Training and inference may use different decoding procedures, but inference must support autoregressive generation.

## 4.7 Captioning Evaluation

Owner: Mariam Tarek

The evaluation pipeline should support:

- BLEU.
- ROUGE-L.

Generated captions must be compared against their corresponding reference captions.

---

# 5. Normalization and Data Handling Rules

The following rules apply across both tasks.

| Component | Expected Input Range | Normalization Responsibility |
|---|---|---|
| Colorization Dataset | `[0, 1]` | No ImageNet normalization |
| Captioning Dataset | `[0, 1]` | No ImageNet normalization |
| Shared Visual Encoder | `[0, 1]` | Applies ImageNet normalization internally |
| Colorization Decoder | Encoder features | Task-specific processing |
| Colorization Target | `[0, 1]` | No ImageNet normalization |

### Important Rules

1. Dataset implementations must not apply ImageNet normalization.
2. The shared encoder must be the only component responsible for ImageNet normalization.
3. Colorization RGB targets must remain in their original `[0, 1]` representation.
4. The same image resolution must be maintained between model predictions and their corresponding targets.
5. Any changes to these conventions must be communicated before integration.

---

# 6. Component Ownership and Integration

| Component | Owner | Main Responsibility |
|---|---|---|
| Shared Visual Encoder | Omar | Feature extraction and integration |
| Colorization Dataset | Mariam Ibrahim | Paired images, preprocessing, DataLoaders, evaluation |
| Colorization Model | Hossam | Decoder architecture, training, checkpoints, predictions |
| Captioning Dataset | Mariam Tarek | Captions, vocabulary, preprocessing, DataLoaders, evaluation |
| Captioning Decoder | Logy | Decoder architecture, training, autoregressive generation |

## 6.1 Integration Responsibilities

### Omar — Shared Integration

- Maintain the shared encoder interface.
- Ensure both tasks use the same selected M1 checkpoint.
- Verify feature dimensions and compatibility.
- Integrate the two task pipelines.
- Preserve existing Milestone 1 functionality.
- Coordinate integration tests.

### Task Developers

Each developer is responsible for:

- Following the agreed input/output contracts.
- Documenting their implementation.
- Providing a clear model or pipeline interface.
- Providing training and inference instructions.
- Communicating any changes that affect other components.

---

# 7. Decisions Still Open

The following implementation decisions have not yet been finalized:

| Decision | Responsible Person |
|---|---|
| Colorization decoder architecture | Hossam |
| Colorization loss function | Hossam |
| Colorization training configuration | Hossam |
| Frozen vs fine-tuned encoder experiments | Hossam |
| Captioning decoder architecture | Logy |
| Captioning projection architecture | Logy |
| Captioning training configuration | Logy |
| Captioning batch and token representation | Mariam Tarek |
| Final image resolution | Team |
| Final CLI integration design | Omar + Team |

These decisions must be finalized by the responsible developers and communicated before integration.

---

# 8. Integration Principles

1. Do not modify the shared encoder interface without coordinating with Omar.
2. Do not duplicate the ResNet18 implementation inside individual task modules.
3. Do not modify the existing Milestone 1 classification pipeline to accommodate Milestone 2.
4. Keep dataset preprocessing separate from model-specific processing.
5. Keep task-specific training and inference logic independent.
6. Ensure all model outputs follow the agreed tensor contracts.
7. Document any deviation from this specification.
8. Test individual components before merging them into the main integration pipeline.

---

# 9. Related Documentation

- `docs/Milestone_1/interface_contracts.md`
- `docs/Milestone_1/project_architecture.md`
- `docs/Milestone_1/transfer_learning_handoff.md`
- `docs/Milestone_2/shared_encoder.md`
- `docs/Milestone_2/architecture_design.md`

---

# 10. Document Status

**Status:** Initial Interface Contract

This document establishes the initial integration agreement for Milestone 2.

It may be updated as the team finalizes implementation-specific decisions, but changes to shared interfaces must be communicated to all affected team members.