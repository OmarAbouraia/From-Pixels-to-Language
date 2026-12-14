# Milestone 2 — Image Captioning Design

## 1. Purpose

This document defines the technical design and implementation guidelines for Task 2.2: Image-to-Text Generation (Image Captioning).

It establishes the assignment requirements, proposed architecture, shared encoder integration, captioning dataset pipeline, decoder design considerations, training strategy, evaluation methods, and expected deliverables.

The goal is to provide a consistent technical direction for the Captioning team while allowing the responsible developers to finalize implementation-specific decisions.

### Responsible Team Members

| Member | Responsibility |
|---|---|
| Logy | Captioning Model, Decoder, Training |
| Mariam Tarek | Captioning Dataset, Text Processing, Evaluation |
| Omar | Shared Encoder and Integration |

---

# 2. Official Assignment Requirements

According to the project description, Task 2.2 requires:

> Freeze the visual encoder, map its latent space into a decoder (Transformer, RNN, LSTM, or GRU), and generate captions autoregressively.

### Mandatory Requirements

1. Use the trained visual encoder from Milestone 1.
2. Freeze the visual encoder.
3. Map the visual representation into a language decoder.
4. Use an allowed decoder architecture:
   - Transformer.
   - RNN.
   - LSTM.
   - GRU.
5. Generate captions autoregressively.

The assignment does not mandate one specific decoder architecture, projection design, or decoding algorithm.

These remain implementation decisions.

---

# 3. Proposed Architecture

## 3.1 High-Level Architecture

The proposed architecture consists of:

1. Shared ResNet18 Visual Encoder.
2. Visual Feature Extraction.
3. Trainable Visual Projection.
4. Language Decoder.
5. Autoregressive Caption Generation.

### Architecture Overview

```text
                  Input RGB Image
                   [B, 3, H, W]
                         |
                         v
              Shared Visual Encoder
                   ResNet18
                    FROZEN
                         |
                         v
                Visual Feature Maps
                         |
                         v
                Feature Projection
                   TRAINABLE
                         |
                         v
                 Language Decoder
                   TRAINABLE
                         |
                         v
                Token Prediction
                         |
                         v
                Autoregressive Loop
                         |
                         v
                 Generated Caption
```

The encoder remains frozen throughout Captioning training.

The projection and decoder are trainable components.

---

# 4. Shared Visual Encoder

## 4.1 Encoder Reference

Implementation:

`src/models/visual_encoder.py`

Checkpoint:

`checkpoints/finetuning_best_model.pth`

Architecture:

Fine-tuned ResNet18 from Milestone 1, with its original classification head removed.

The same shared encoder is used by the Colorization task.

## 4.2 Encoder Input

The Captioning pipeline uses RGB images.

Expected input:

```text
[B, 3, H, W]
```

Specifications:

- `torch.float32`.
- Pixel values in `[0, 1]`.
- RGB channel ordering.
- No external ImageNet normalization.

The encoder applies ImageNet normalization internally.

## 4.3 Freezing Requirements

The assignment explicitly requires a frozen visual encoder.

Therefore:

- All encoder parameters must have `requires_grad=False`.
- Encoder parameters must not be updated during training.
- BatchNorm layers must remain in evaluation mode.
- Gradients should not be calculated through the encoder during normal training.

The shared encoder already provides:

```python
encoder.freeze()
```

This method should be used to preserve the intended frozen behavior.

The projection and decoder remain trainable.

---

# 5. Visual Feature Representation

The shared encoder provides multiple feature representations.

For a 224×224 input:

| Feature | Shape | Description |
|---|---|---|
| `stem` | `[B, 64, 112, 112]` | Initial features |
| `layer1` | `[B, 64, 56, 56]` | Early visual features |
| `layer2` | `[B, 128, 28, 28]` | Intermediate features |
| `layer3` | `[B, 256, 14, 14]` | High-level features |
| `layer4` | `[B, 512, 7, 7]` | Deep spatial representation |
| `pooled` | `[B, 512]` | Global image representation |

Two representations are particularly relevant to Captioning.

## 5.1 Spatial Features — layer4

Source:

```python
features["layer4"]
```

Shape:

```text
[B, 512, 7, 7]
```

These features preserve spatial information about the image.

They can be flattened across the spatial dimensions:

```text
[B, 512, 7, 7]
        |
        v
[B, 512, 49]
        |
        v
[B, 49, 512]
```

The resulting representation contains 49 spatial feature vectors, each with 512 dimensions.

Potential usage:

- Transformer visual tokens.
- Cross-attention.
- Spatial visual context.

## 5.2 Global Features — pooled

Source:

```python
features["pooled"]
```

Shape:

```text
[B, 512]
```

This representation summarizes the image into a single global feature vector.

Potential usage:

- Global visual context.
- Initializing recurrent decoder states.
- Conditioning the decoder.
- Providing global image information alongside spatial features.

## 5.3 Feature Selection

The proposed design preserves access to both:

- `layer4`: Spatial representation.
- `pooled`: Global representation.

However, the decoder does not necessarily need to consume both.

The selected decoder architecture determines which representation is most suitable.

The final feature usage must be documented by Logy before integration.

---

# 6. Captioning Dataset Design

## 6.1 Dataset Responsibilities

Owner: Mariam Tarek

The dataset pipeline is responsible for loading images and their associated captions and preparing them for model training.

Each image may have one or multiple associated reference captions, depending on the original dataset.

## 6.2 Sample Contract

Conceptual dataset sample:

```python
{
    "image": image_tensor,
    "captions": caption_data
}
```

Image specifications:

| Property | Specification |
|---|---|
| Shape | `[3, H, W]` |
| Data type | `torch.float32` |
| Value range | `[0, 1]` |
| Channel format | RGB |

Caption representation will depend on the tokenizer and vocabulary implementation.

The exact batch representation must be agreed upon between Mariam Tarek and Logy.

## 6.3 Text Preprocessing

The Captioning dataset should support:

1. Caption loading.
2. Text normalization where appropriate.
3. Tokenization.
4. Vocabulary construction or tokenizer initialization.
5. Special token definitions.
6. Token-to-index conversion.
7. Sequence padding.
8. Sequence-length handling.
9. Attention masks where required.

## 6.4 Special Tokens

The vocabulary-based implementation should define the required special tokens.

Common examples:

| Token | Purpose |
|---|---|
| `<PAD>` | Padding |
| `<START>` | Beginning of a caption |
| `<END>` | End of a caption |
| `<UNK>` | Unknown or out-of-vocabulary token |

The exact token IDs must be consistent throughout:

- Dataset.
- Training.
- Decoder.
- Inference.
- Evaluation.

If a pretrained tokenizer is selected instead, its special-token conventions should be documented.

## 6.5 Padding and Masks

Captions may have different sequence lengths.

The dataset must therefore handle variable-length captions using padding and, where required, attention masks.

The decoder must not treat padding tokens as valid caption content.

The precise padding and masking strategy depends on the selected decoder architecture.

## 6.6 Dataset Splits

The dataset should provide the splits required by the project:

- Training.
- Validation.
- Testing.

The split strategy must avoid image leakage.

All captions associated with the same image must remain within the same split.

---

# 7. Caption Decoder Architecture

Owner: Logy

The project description explicitly allows:

- Transformer.
- RNN.
- LSTM.
- GRU.

The final architecture should be selected based on:

- Implementation complexity.
- Compatibility with the visual feature representation.
- Training requirements.
- Computational resources.
- Autoregressive generation support.

## 7.1 Option A — Transformer Decoder

A Transformer-based approach can consume projected spatial visual features.

Proposed data flow:

```text
layer4 Features
[B, 512, 7, 7]
       |
       v
Flatten Spatial Dimensions
[B, 49, 512]
       |
       v
Visual Projection
[B, 49, D]
       |
       v
Transformer Decoder
       ^
       |
Previous Caption Tokens
       |
       v
Next Token Prediction
```

Potential advantages:

- Natural compatibility with spatial visual tokens.
- Self-attention over caption tokens.
- Cross-attention between text and image features.
- Ability to model long-range relationships.

Potential disadvantages:

- More implementation complexity.
- Requires careful attention-mask handling.
- May require more computational resources.

## 7.2 Option B — LSTM / GRU Decoder

A recurrent decoder can use the global pooled representation or another projected visual representation as image context.

Conceptual data flow:

```text
             Global Visual Features
                  [B, 512]
                      |
                      v
               Visual Projection
                      |
                      v
               Decoder Context
                      |
                      v
Caption Tokens ---> LSTM / GRU
                      |
                      v
                Next Token
```

Potential advantages:

- Simpler sequential generation design.
- Straightforward autoregressive inference.
- Can be suitable for smaller datasets and limited resources.

Potential disadvantages:

- Sequential processing.
- Less direct access to spatial visual information unless additional visual-context mechanisms are introduced.

## 7.3 Architecture Decision

No decoder has been finalized yet.

Logy should evaluate the available options and select one architecture.

The final decision should document:

- Selected decoder.
- Reason for selection.
- Visual feature representation used.
- Projection dimensions.
- Decoder hidden dimensions.
- Attention mechanism, if applicable.
- Output vocabulary size.

The project should implement a coherent architecture rather than combining multiple decoder types without a clear reason.

---

# 8. Visual Projection

The shared encoder outputs 512-dimensional feature representations.

The decoder may require a different embedding dimension.

A trainable projection layer or projection module can map visual features into the decoder's expected dimension.

For example:

```text
Encoder Features
      |
      v
Visual Projection
      |
      v
Decoder-Compatible Features
```

For a Transformer, spatial feature vectors may be projected individually.

For an LSTM or GRU, global features may be projected into the decoder's hidden-state dimension.

The exact projection architecture and dimensions depend on the selected decoder.

This component is trainable even though the visual encoder is frozen.

---

# 9. Training Strategy

Owner: Logy

The training pipeline should include:

1. Dataset and DataLoader initialization.
2. Shared Visual Encoder initialization.
3. Loading the selected M1 checkpoint.
4. Freezing the encoder.
5. Visual feature projection initialization.
6. Decoder initialization.
7. Training configuration.
8. Loss and optimizer initialization.
9. Training loop.
10. Validation loop.
11. Best-checkpoint selection.
12. Training history and result logging.

## 9.1 Teacher Forcing

Teacher forcing is a possible training strategy for autoregressive captioning.

During training, the decoder receives the ground-truth previous token when predicting the next token.

Conceptual example:

```text
Input:
<START> A bird is

Target:
A bird is flying <END>
```

The decoder learns to predict the next token at each sequence position.

Teacher forcing is a proposed training approach, not an explicit requirement of the project description.

Its implementation must match the selected decoder.

## 9.2 Loss Function

A suitable token-level classification loss, commonly Cross Entropy Loss, can be used.

The loss should ignore padded positions so that padding does not contribute to the training objective.

The exact implementation must be consistent with the dataset's token IDs and padding conventions.

## 9.3 Optimizer and Hyperparameters

The optimizer, learning rate, batch size, number of epochs, and scheduler should be selected experimentally.

The training configuration should document:

- Optimizer.
- Learning rate.
- Batch size.
- Number of epochs.
- Learning-rate scheduler, if used.
- Decoder dimensions.
- Projection dimensions.
- Vocabulary size.
- Maximum caption length.

The encoder must remain frozen throughout training.

---

# 10. Autoregressive Generation

## 10.1 Mandatory Requirement

The assignment explicitly requires autoregressive caption generation.

This means the model generates a caption one token at a time.

Each predicted token is used as part of the input for predicting the next token.

## 10.2 Generation Workflow

```text
Input RGB Image
      |
      v
Frozen Visual Encoder
      |
      v
Visual Feature Projection
      |
      v
Initialize Decoder
      |
      v
Start Token
      |
      v
Predict Next Token
      |
      v
Append Predicted Token
      |
      v
Feed Generated Sequence Back
      |
      v
Repeat Until END Token
or Maximum Length
      |
      v
Decode Token Sequence
      |
      v
Generated Caption
```

## 10.3 Greedy Decoding

Greedy decoding is a possible inference strategy.

At each step, the token with the highest predicted probability is selected.

Advantages:

- Simple to implement.
- Computationally efficient.
- Easy to debug.

Other decoding strategies may be considered if justified.

The chosen strategy must be documented.

## 10.4 Generation Requirements

The inference pipeline must:

- Start with the correct start token.
- Generate tokens autoregressively.
- Stop at the end token.
- Respect the maximum sequence length.
- Remove special tokens when converting generated sequences into readable captions.
- Use the same vocabulary/tokenizer configuration used during training.

---

# 11. Evaluation Strategy

Owner: Mariam Tarek

The evaluation pipeline should compare generated captions against the corresponding reference captions.

## 11.1 BLEU

BLEU evaluates the overlap of n-grams between generated captions and reference captions.

It provides a measure of how closely generated text matches reference wording.

## 11.2 ROUGE-L

ROUGE-L evaluates the longest common subsequence between generated and reference text.

It provides another perspective on textual similarity.

## 11.3 Evaluation Requirements

- Use the validation split for model selection.
- Evaluate the final model on the test split.
- Use the correct reference captions for each image.
- Apply consistent text preprocessing.
- Document metric configuration.
- Save representative generated captions.

## 11.4 Qualitative Evaluation

In addition to numerical metrics, provide examples containing:

- Input image.
- Generated caption.
- Reference caption or captions.

Qualitative inspection helps identify:

- Missing visual details.
- Incorrect object identification.
- Repetition.
- Grammatically incorrect sentences.
- Generic captions.
- Hallucinated image content.

---

# 12. Proposed Module Organization

The following structure is a proposed organization for the Captioning implementation:

```text
src/
└── captioning/
    ├── __init__.py
    ├── dataset.py
    ├── vocabulary.py
    ├── model.py
    ├── decoder.py
    ├── train.py
    ├── evaluate.py
    └── inference.py
```

Potential responsibilities:

| File | Responsibility |
|---|---|
| `dataset.py` | Image-caption dataset and DataLoaders |
| `vocabulary.py` | Vocabulary or tokenizer handling |
| `model.py` | Complete Captioning model and encoder connection |
| `decoder.py` | Selected language decoder |
| `train.py` | Training and validation |
| `evaluate.py` | BLEU, ROUGE-L, and evaluation |
| `inference.py` | Autoregressive caption generation |

This structure is a proposal, not a requirement. Existing repository conventions should be considered before creating or moving modules.

---

# 13. Expected Deliverables

## Mariam Tarek — Dataset and Evaluation

- Image-caption dataset implementation.
- Text preprocessing.
- Vocabulary or tokenizer.
- Special-token definitions.
- Padding and masking.
- Collate functionality.
- Training and validation DataLoaders.
- BLEU and ROUGE-L evaluation.
- Generated-caption comparison utilities.
- Dataset documentation.

## Logy — Model and Training

- Selected decoder architecture.
- Visual feature projection.
- Shared encoder integration.
- Frozen encoder configuration.
- Captioning model implementation.
- Training and validation pipeline.
- Autoregressive inference.
- Best model checkpoint.
- Evaluation results.
- Sample generated captions.
- Model documentation.

## Omar — Integration

- Verify shared encoder compatibility.
- Verify frozen encoder behavior.
- Review visual feature usage.
- Integrate the dataset and model.
- Verify inference.
- Add integration tests.
- Preserve Milestone 1 functionality.

---

# 14. Definition of Done

The Captioning task is considered complete when:

- The image-caption dataset is prepared.
- Text preprocessing and tokenization work.
- Dataset batches follow the agreed contract.
- The Milestone 1 visual encoder is used.
- The visual encoder remains frozen.
- The selected decoder is implemented.
- Visual features are mapped into the decoder.
- Training and validation work.
- Autoregressive generation works.
- Generated captions can be decoded into readable text.
- BLEU and ROUGE-L evaluation is available.
- A final checkpoint is saved.
- Representative generated captions are documented.
- Integration tests pass.

---

# 15. Decisions and Status

| Item | Status |
|---|---|
| Use trained M1 visual encoder | Required |
| Freeze visual encoder | Required |
| Map visual representation into decoder | Required |
| Autoregressive generation | Required |
| Shared ResNet18 encoder | Agreed |
| Access to `layer4` spatial features | Agreed |
| Access to `pooled` global features | Agreed |
| Transformer decoder | Available option |
| LSTM / GRU / RNN decoder | Available options |
| Final decoder architecture | Open decision — Logy |
| Visual projection architecture | Open decision — Logy |
| Caption batch representation | Open decision — Logy + Mariam Tarek |
| Teacher forcing | Proposed |
| Greedy decoding | Proposed |
| Loss and training configuration | To be finalized |
| BLEU and ROUGE-L | Agreed evaluation metrics |

---

# 16. Related Documentation

- `shared_encoder.md`
- `architecture_design.md`
- `interface_contracts.md`
- `implementation_plan.md`
- `colorization_design.md`

**Document Status:** Initial Captioning Technical Design

Any changes affecting shared interfaces must be communicated to Omar and the relevant team members before integration.