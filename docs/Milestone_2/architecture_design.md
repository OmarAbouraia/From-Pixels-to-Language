# Milestone 2 — Architecture Design

## 1. Overview

Milestone 2 extends the trained visual encoder from Milestone 1 to support two downstream computer vision tasks:

1. **Image Colorization:** Convert grayscale images into colored RGB images using an image-to-image architecture.
2. **Image Captioning:** Generate natural-language descriptions of images using a frozen visual encoder connected to a language decoder.

Both tasks will reuse the same ResNet18 visual encoder implementation developed in Milestone 2.

The purpose of this document is to establish the proposed architecture, define the main design decisions, and provide a common technical reference for all team members before implementation begins.

---

## 2. Project Requirements

According to the official project description:

### 2.1 Image Colorization

- Use the trained Milestone 1 encoder as the backbone of an image-to-image model.
- Build an encoder-decoder architecture or a U-Net-like architecture.
- Convert original images into grayscale inputs.
- Preserve the original colored images as RGB targets.
- Train the model to reconstruct the original colors.

### 2.2 Image Captioning

- Freeze the visual encoder.
- Map its latent representation into a language decoder.
- The decoder may use one of the following architectures:
  - Transformer
  - RNN
  - LSTM
  - GRU
- Generate captions autoregressively.

These requirements define the mandatory behavior. Specific decoder designs and additional architectural decisions are implementation choices.

---

## 3. Shared Visual Encoder

### 3.1 Backbone

The shared encoder uses the fine-tuned ResNet18 model from Milestone 1.

Checkpoint:

`checkpoints/finetuning_best_model.pth`

The original 200-class classification head is removed.

The encoder is implemented in:

`src/models/visual_encoder.py`

### 3.2 Input Interface

The encoder accepts:

- RGB images: `[B, 3, H, W]`
- Grayscale images: `[B, 1, H, W]`

Input requirements:

- Float tensors.
- Pixel values in `[0, 1]`.
- Images represented in RGB or grayscale format.
- ImageNet normalization is applied internally by the encoder.

Grayscale images are repeated across three channels before being passed through ResNet18.

**Important:** Downstream datasets and models must not apply ImageNet normalization a second time.

### 3.3 Multi-scale Feature Extraction

The encoder exposes intermediate feature maps and a global representation.

For an input resolution of `224 × 224`:

| Feature | Tensor Shape | Description |
|---|---|---|
| stem | `[B, 64, 112, 112]` | Initial convolution features |
| layer1 | `[B, 64, 56, 56]` | Early residual features |
| layer2 | `[B, 128, 28, 28]` | Intermediate features |
| layer3 | `[B, 256, 14, 14]` | Higher-level features |
| layer4 | `[B, 512, 7, 7]` | Deep semantic features |
| pooled | `[B, 512]` | Global average-pooled representation |

These outputs provide flexibility for both downstream tasks.

The spatial dimensions depend on the input resolution. The shapes above describe the initial `224 × 224` configuration.

### 3.4 Encoder Trainability

The encoder supports two modes:

- `freeze()`: Disable parameter gradients and keep BatchNorm statistics fixed.
- `unfreeze()`: Allow encoder parameters to be updated during training.

The two downstream tasks will use these modes differently.

---

## 4. Task 2.1 — Image Colorization

### 4.1 Proposed Architecture

The proposed architecture is a ResNet18-based encoder-decoder with U-Net-like skip connections.

The encoder extracts multi-scale visual features from grayscale images. A trainable decoder progressively upsamples these features to reconstruct an RGB image.

### 4.2 Data Flow

Each original RGB image produces two corresponding samples:

- Grayscale input.
- Original RGB target.

Architecture:

```text
             Original RGB Image
                      |
             +--------+--------+
             |                 |
             v                 v
      Grayscale Conversion   RGB Target
             |                 |
             v                 |
      Grayscale Input          |
       [B, 1, 224, 224]        |
             |                 |
             v                 |
       Shared ResNet18         |
          Encoder              |
             |                 |
       Multi-scale Features    |
             |                 |
             v                 |
       U-Net-like Decoder      |
       + Skip Connections     |
             |                 |
             v                 |
       Predicted RGB Image     |
        [B, 3, 224, 224]       |
             |                 |
             +--------+--------+
                      |
                      v
                Loss Calculation
```

### 4.3 Feature Usage

The decoder can use the encoder's intermediate feature maps as skip connections.

| Encoder Feature | Spatial Resolution | Proposed Usage |
|---|---|---|
| stem | 112 × 112 | Fine spatial details |
| layer1 | 56 × 56 | Early visual information |
| layer2 | 28 × 28 | Intermediate representations |
| layer3 | 14 × 14 | Higher-level representations |
| layer4 | 7 × 7 | Deep semantic information |

The decoder progressively upsamples the deepest representation and combines it with corresponding encoder features.

The final output must have three RGB channels and match the target image dimensions.

### 4.4 Training Strategy

Two experiments are proposed:

**Experiment A — Frozen Encoder**

- Freeze the ResNet18 encoder.
- Train the decoder.
- Keep BatchNorm running statistics fixed.
- Evaluate the reconstruction quality.

**Experiment B — Fine-tuned Encoder**

- Unfreeze the encoder.
- Train the encoder and decoder together.
- Use an appropriate learning rate for the pretrained backbone.
- Compare the results against the frozen configuration.

The purpose is to investigate whether fine-tuning the visual representation improves colorization performance.

### 4.5 Output and Evaluation

The model produces:

`Predicted RGB Image: [B, 3, H, W]`

The predicted RGB image will be compared against the original RGB target.

The required evaluation metrics are:

- PSNR
- MAE

Additional visualization of grayscale inputs, predicted colorized images, and original RGB targets should be provided.

---

## 5. Task 2.2 — Image Captioning

### 5.1 Proposed Architecture

The captioning model consists of:

1. A frozen ResNet18 visual encoder.
2. A trainable visual feature projection layer.
3. A trainable language decoder.

The official project description permits Transformer, RNN, LSTM, or GRU decoders.

The final decoder architecture will be selected during the captioning implementation stage.

### 5.2 Data Flow

```text
              RGB Image
                  |
                  v
         Shared ResNet18 Encoder
                Frozen
                  |
           +------+------+
           |             |
           v             v
         layer4        pooled
      [B,512,7,7]     [B,512]
           |
           v
     Flatten Spatial
      [B,49,512]
           |
           v
    Feature Projection
           |
           v
      Language Decoder
           |
           v
   Autoregressive Generation
           |
           v
     Generated Caption
```

### 5.3 Visual Feature Usage

Two encoder representations will be available to the captioning model.

**A. Spatial Features — layer4**

Shape:

`[B, 512, 7, 7]`

The spatial feature map can be flattened into a sequence:

`[B, 49, 512]`

This representation preserves spatial information and can be used for attention-based interaction between the language decoder and image regions.

For example, a Transformer decoder may use these projected spatial features as visual memory through cross-attention.

**B. Global Features — pooled**

Shape:

`[B, 512]`

This representation summarizes the entire image and may be used as global visual context.

Possible uses include:

- Initializing an RNN/LSTM/GRU decoder state.
- Providing global context to the language decoder.
- Combining global and spatial visual representations.

The shared encoder exposes both representations, leaving the captioning implementation flexible.

### 5.4 Encoder Freezing

The visual encoder must remain frozen throughout captioning training.

Requirements:

- Encoder parameters must not receive gradients.
- BatchNorm running statistics must remain unchanged.
- Decoder and projection layers remain trainable.
- The encoder must operate in evaluation mode while frozen.

The existing `VisualEncoder.freeze()` implementation supports these requirements.

### 5.5 Autoregressive Generation

The captioning decoder must generate captions autoregressively.

The general process is:

1. Extract visual features from the image.
2. Project the visual representation into the decoder's feature space.
3. Start generation using the `<BOS>` token.
4. Predict the next token.
5. Feed the generated token into the decoder.
6. Repeat until `<EOS>` is generated or the maximum sequence length is reached.

Teacher forcing may be used during training.

The exact generation strategy, such as greedy decoding, will be determined during implementation.

### 5.6 Output and Evaluation

The model produces a sequence of caption tokens, which is converted into a natural-language caption.

Required evaluation metrics:

- BLEU
- ROUGE-L

Predicted captions should also be compared with reference captions through qualitative examples.

---

## 6. Dataset and Preprocessing Design

### 6.1 Colorization Dataset

The colorization dataset will be constructed from the original RGB images.

Each image produces a corresponding grayscale/RGB pair.

Expected sample structure:

```python
{
    "grayscale": grayscale_tensor,  # [1, H, W]
    "rgb": rgb_tensor               # [3, H, W]
}
```

Requirements:

- Grayscale images are used as model inputs.
- Original RGB images are used as targets.
- Both images must have matching spatial dimensions.
- Geometric transformations must be applied consistently to both images.
- RGB target values remain in `[0, 1]`.
- ImageNet normalization must not be applied to the RGB targets.

### 6.2 Captioning Dataset

The captioning dataset provides RGB images and their associated captions.

Expected conceptual sample structure:

```python
{
    "image": image_tensor,
    "captions": captions
}
```

The captioning data pipeline is responsible for:

- Caption preprocessing.
- Tokenization.
- Vocabulary construction.
- Special tokens.
- Padding.
- Attention masks where required.
- Batch collation.
- DataLoader preparation.

The exact batch representation will be defined in the captioning interface contract.

---

## 7. Initial Implementation Configuration

The following configuration is proposed as the starting point for implementation.

| Component | Initial Decision |
|---|---|
| Shared Backbone | Fine-tuned ResNet18 from Milestone 1 |
| Initial Input Resolution | 224 × 224 |
| Colorization Input | Grayscale |
| Colorization Target | Original RGB |
| Colorization Architecture | ResNet18 Encoder + U-Net-like Decoder |
| Colorization Features | Multi-scale encoder features |
| Colorization Training | Frozen vs Fine-tuned experiments |
| Captioning Encoder | Frozen ResNet18 |
| Captioning Spatial Features | layer4 |
| Captioning Global Features | pooled |
| Captioning Decoder | Transformer / RNN / LSTM / GRU |
| Caption Generation | Autoregressive |
| Colorization Metrics | PSNR and MAE |
| Captioning Metrics | BLEU and ROUGE-L |

The initial resolution is a practical starting configuration, not an additional mandatory requirement from the official project description.

Any change to the initial configuration should be documented and communicated to the team.

---

## 8. Team Responsibilities

| Member | Responsibility | Main Deliverables |
|---|---|---|
| Omar | Shared Encoder and Integration | Shared VisualEncoder, integration contracts, integration tests, CLI integration |
| Hossam | Colorization Model | Encoder-decoder architecture, decoder, training, checkpoints, predictions |
| Mariam Ibrahim | Colorization Data and Evaluation | Grayscale/RGB pairs, transforms, DataLoaders, PSNR, MAE, visualizations |
| Mariam Tarek | Captioning Data | Captions preprocessing, vocabulary, tokenization, padding, masks, collate function |
| Logy | Captioning Model | Decoder, encoder connection, training, autoregressive generation, evaluation, checkpoints |

Each member should implement their assigned components while following the shared interfaces defined in the Milestone 2 documentation.

---

## 9. Integration Principles

To avoid integration problems:

1. The shared encoder implementation must remain the common visual feature extraction interface.
2. The Colorization and Captioning models should use independent encoder instances initialized from the same Milestone 1 checkpoint.
3. The Colorization model may freeze or fine-tune its encoder depending on the experiment.
4. The Captioning model must keep its encoder frozen.
5. Dataset implementations must follow the agreed input and target contracts.
6. ImageNet normalization must be applied exactly once.
7. Task-specific training loops must remain separate because their objectives and outputs differ.
8. Classification functionality from Milestone 1 must remain unchanged.
9. Integration changes must be tested before merging into the main branch.
10. Any changes to shared interfaces must be communicated to the affected team members.

---

## 10. Related Documentation

The following documents provide additional implementation details:

- `shared_encoder.md` — Shared encoder implementation and usage.
- `interface_contracts.md` — Detailed inputs, outputs, tensor shapes, and component interfaces.
- `colorization_handoff.md` — Colorization implementation instructions.
- `captioning_handoff.md` — Captioning implementation instructions.

---

## 11. Status

**Document Status:** Initial Architecture Proposal

This document establishes the common architectural direction for Milestone 2.

Task-specific implementation details may be refined during development, provided that the official project requirements and shared interface contracts are maintained.