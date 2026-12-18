# Transformer Image Captioning — Branch Documentation

**Repository:** `OmarAbouraia/From-Pixels-to-Language`  
**Branch:** `feature/transformer-captioning`  
**Milestone:** 2 — Image Captioning  
**Task:** Generate natural-language descriptions for bird images from the CUB-200-2011 dataset.

This branch extends the image-captioning pipeline with a Transformer-based decoder and compares it against two recurrent baselines: Show-and-Tell and Attention-LSTM.

---

## 1. Branch Overview

The branch implements three image-captioning architectures using a shared frozen visual encoder:

| Model | Visual Representation | Decoder |
|---|---|---|
| Show-and-Tell | Global pooled feature vector | LSTM |
| Attention | 49 spatial feature vectors | Attention-based LSTM |
| Transformer | 49 spatial feature vectors | Transformer decoder with cross-attention |

The main objective is to investigate how different decoder architectures affect caption quality, diversity, and visual relevance while keeping the visual encoder and experimental setup consistent.

All models share:

- The same frozen ResNet-18 visual encoder.
- The same dataset and train/validation/test splits.
- The same vocabulary and text preprocessing.
- The same training framework.
- The same evaluation metrics and test images.

The notebook was used as the Colab experimentation environment. The maintained implementation is organized into repository Python modules and does not depend on the notebook at runtime.

---

## 2. Project Structure

Main implementation files:

| File | Responsibility |
|---|---|
| `src/captioning/decoder.py` | Show-and-Tell, Attention-LSTM, Transformer decoder, and generation methods |
| `src/captioning/model.py` | Visual encoder integration and captioning model construction |
| `src/captioning/train.py` | Training loop, loss calculation, validation, checkpointing, and early stopping |
| `src/captioning/dataset.py` | Dataset loading, data splits, and caption batching |
| `src/captioning/vocabulary.py` | Tokenization, vocabulary construction, encoding, and decoding |
| `src/captioning/evaluate.py` | Caption evaluation metrics, diversity, and grounding-gap calculations |
| `src/captioning/inference.py` | Checkpoint loading, image captioning, and split evaluation |
| `src/cli.py` | Unified command-line interface |
| `configs/captioning.yaml` | Dataset and preprocessing configuration |
| `configs/captioning_train.yaml` | Model and training configuration |

---

## 3. Dataset and Preprocessing

### Dataset

The experiments use the CUB caption dataset:

- Training/validation source: `Multimodal-Fatima/CUB_train`
- Test source: `Multimodal-Fatima/CUB_test`

Each image has 10 human-written captions.

| Split | Images | Captions |
|---|---:|---:|
| Train | 4,795 | 47,950 |
| Validation | 1,198 | 11,980 |
| Test | 5,794 | 57,940 |

The validation split reuses the shared Phase 1 split file:

`outputs/eda/split_indices.json`

The split is image-level, ensuring that captions belonging to the same image remain in the same split. The data audit reported no train/test image overlap.

### Image preprocessing

- RGB images.
- Resize to `224 × 224`.
- Pixel values converted to `[0, 1]`.
- Random horizontal flip and small rotation during training.
- The visual encoder performs its own normalization internally.

### Text preprocessing

- Lowercase text and normalize whitespace.
- Normalize curly apostrophes.
- Consistent tokenization of words, contractions, punctuation, and hyphens.
- Vocabulary constructed using training captions only.
- Minimum token frequency: `5`.
- Maximum caption length: `40`, including special tokens.

Special tokens:

| Token | ID |
|---|---:|
| `<PAD>` | 0 |
| `<UNK>` | 1 |
| `<START>` | 2 |
| `<END>` | 3 |

Vocabulary size: **1,148 tokens**, including special tokens.

During training, one caption is randomly sampled for each training image per epoch. Validation and test evaluation use all 10 reference captions per image.

---

## 4. Shared Visual Encoder

All three models use the same pretrained ResNet-18 visual encoder from Milestone 1.

The encoder is:

- Frozen using `requires_grad=False`.
- Kept in evaluation mode.
- Executed under `torch.no_grad()`.
- Shared across all decoder architectures.

The encoder checkpoint SHA-256 recorded for the experiments:

```text
946cec0edfda47a7fa4bcf8df0533d2a4ddb693c26367c279e4f172323948250
```

The inference pipeline verifies the encoder checkpoint hash stored in the captioning checkpoint to ensure that the decoder is evaluated with the same visual encoder used during training.

### Feature representations

The encoder provides:

- Global pooled features: `[B, 512]`
- Spatial layer4 features: `[B, 512, 7, 7]`

For spatial models, the feature map is flattened into 49 visual tokens:

```python
spatial_features = layer4.flatten(2).transpose(1, 2)
# Shape: [B, 49, 512]
```

| Model | Encoder Feature |
|---|---|
| Show-and-Tell | Global pooled features `[B, 512]` |
| Attention-LSTM | Spatial features `[B, 49, 512]` |
| Transformer | Spatial features `[B, 49, 512]` |

---

## 5. Transformer Architecture

### Architecture Overview

```text
                         IMAGE
                           |
                           v
                  Frozen ResNet-18
                           |
                           v
                 Layer4 Feature Map
                    [B, 512, 7, 7]
                           |
                    Flatten Spatial Grid
                           |
                           v
                  49 Visual Feature Tokens
                     [B, 49, 512]
                           |
                  Linear Projection
                           |
                Visual Positional Embedding
                           |
                           v
                   Transformer Memory
                     [B, 49, 512]


 <START> Token Sequence
          |
          v
     Token Embedding
          |
    Text Positional Embedding
          |
          v
    Transformer Decoder
   +--------------------------+
   | Masked Self-Attention    |
   | Visual Cross-Attention   | <--- Visual Memory
   | Feed-Forward Network     |
   +--------------------------+
          |
          v
      Linear Projection
          |
          v
      Vocabulary Logits
          |
          v
    Next Token Prediction
```

### Transformer Configuration

| Component | Value |
|---|---:|
| Model dimension | 512 |
| Attention heads | 8 |
| Decoder layers | 3 |
| Feed-forward dimension | 2,048 |
| Maximum caption length | 40 |
| Dropout | 0.1 |
| Vocabulary size | 1,148 |

### Text Representation

The decoder uses:

1. Learned token embeddings.
2. Learned text positional embeddings.
3. Dropout before the Transformer decoder.

A causal target mask prevents each position from attending to future caption tokens.

### Visual Representation

The 49 spatial visual vectors are projected to the Transformer model dimension.

Learned visual positional embeddings are added to preserve the spatial ordering of the original 7×7 feature grid.

The resulting visual sequence is passed as memory to the Transformer decoder.

### Cross-Attention

Each Transformer decoder layer can attend to the visual memory through cross-attention while generating caption tokens.

This allows the decoder to retrieve spatial visual information throughout the generation process rather than relying only on a single global image representation.

### Output Layer

The final decoder representation is projected into vocabulary logits:

```text
[B, T, 512] -> Linear(512, 1148) -> [B, T, 1148]
```

Caption generation is autoregressive. The model predicts one token at a time until `<END>` is generated or the maximum sequence length is reached.

---

## 6. Training Configuration

The shared training configuration is stored in:

`configs/captioning_train.yaml`

### Training Hyperparameters

| Setting | Value |
|---|---:|
| Optimizer | Adam |
| Initial learning rate | 0.0004 |
| Batch size | 32 |
| Maximum epochs | 30 |
| Gradient clipping | 5.0 |
| Random seed | 42 |
| Mixed precision | Enabled on CUDA |
| Model selection | Validation loss |
| Early stopping patience | 5 |
| Minimum improvement | 0.001 |
| LR scheduler | ReduceLROnPlateau |
| Scheduler monitor | Validation loss |
| Scheduler factor | 0.5 |
| Scheduler patience | 2 |

Only decoder parameters are optimized. The visual encoder remains frozen.

### Training Objective

Teacher forcing is used during training.

```python
captions_in = captions[:, :-1]
targets = captions[:, 1:]
```

The training objective is token-level cross-entropy with `<PAD>` tokens ignored.

The Attention-LSTM additionally uses doubly-stochastic attention regularization. This regularization is not applied to the Transformer or Show-and-Tell decoder.

### Checkpoint Selection

The training pipeline saves:

| File | Description |
|---|---|
| `best.pt` | Best checkpoint according to the configured selection metric |
| `best_cider.pt` | Checkpoint with the highest validation CIDEr-D |
| `last.pt` | Latest training state for resuming |
| `history.json` | Per-epoch training and validation history |
| `summary.json` | Run summary |
| `curves.png` | Training and validation curves |

The reported experiments use validation loss for learning-rate scheduling, early stopping, and primary checkpoint selection.

`best_cider.pt` is retained as a secondary checkpoint for reference.

### Transformer Experiment

| Item | Value |
|---|---|
| Run name | `captioning_transformer_v2` |
| Hardware | Google Colab NVIDIA T4 |
| PyTorch environment recorded | `2.14.1+cu130` |
| CUDA available | Yes |
| Epochs completed | 30 |
| Best checkpoint epoch | 30 |
| Best validation loss | 2.172886 |
| Best CIDEr checkpoint epoch | 26 |
| Best validation CIDEr-D | 0.719294 |
| Learning rate at best checkpoint | 0.0002 |

The saved optimizer learning rate is lower than the initial learning rate because the validation-loss scheduler can reduce it during training.

### Experiment Artifacts

The Transformer run artifacts were saved in Google Drive:

```text
From-Pixels-to-Language (Trained Models)/
└── captioning_runs/
    └── captioning_transformer_v2/
        ├── best.pt
        ├── best_cider.pt
        ├── last.pt
        ├── history.json
        ├── summary.json
        └── curves.png
```

---

## 7. Evaluation Protocol

All three models were evaluated using the same test split and evaluation configuration.

| Setting | Value |
|---|---|
| Dataset split | Test |
| Test images | 5,794 |
| Reference captions per image | 10 |
| Decoding strategy | Greedy |
| Beam size | 1 |
| Length penalty | 0.0 |

The same text normalization and metric configuration were used for all models.

### Evaluation Metrics

| Metric | Description |
|---|---|
| BLEU-1 to BLEU-4 | N-gram precision against reference captions |
| ROUGE-L | Longest common subsequence overlap |
| CIDEr | TF-IDF-weighted n-gram similarity |
| Distinct captions | Number of unique generated captions |
| Distinct-caption ratio | Unique captions divided by total generated captions |
| Distinct-1 / Distinct-2 | Unigram and bigram diversity |
| Vocabulary used | Number of unique vocabulary tokens used in generated captions |
| Novelty | Fraction of generated captions not found verbatim in normalized training captions |
| CIDEr shuffled | CIDEr after references are shuffled across images |
| Grounding gap | Correct-reference CIDEr minus shuffled-reference CIDEr |

The grounding gap is used as a diagnostic for image-specific reference alignment. It should not be considered standalone proof of visual grounding.

---

## 8. Quantitative Results

### Main Caption Quality Metrics

| Metric | Show-and-Tell | Attention-LSTM | Transformer | Best |
|---|---:|---:|---:|---|
| BLEU-1 | **0.9038** | 0.8930 | 0.8863 | Show-and-Tell |
| BLEU-2 | **0.7789** | 0.7555 | 0.7566 | Show-and-Tell |
| BLEU-3 | **0.6460** | 0.6124 | 0.6186 | Show-and-Tell |
| BLEU-4 | **0.5245** | 0.4806 | 0.4899 | Show-and-Tell |
| ROUGE-L | **0.6248** | 0.5980 | 0.6067 | Show-and-Tell |
| CIDEr | **0.5026** | 0.4150 | 0.4330 | Show-and-Tell |
| Grounding gap | **0.2993** | 0.2561 | 0.2841 | Show-and-Tell |

### Diversity and Novelty Metrics

| Metric | Show-and-Tell | Attention-LSTM | Transformer | Best |
|---|---:|---:|---:|---|
| Distinct captions | 401 | 717 | **1,215** | Transformer |
| Distinct-caption ratio | 0.0692 | 0.1237 | **0.2097** | Transformer |
| Distinct-1 | 0.000643 | 0.000767 | **0.001087** | Transformer |
| Distinct-2 | 0.002300 | 0.003103 | **0.005430** | Transformer |
| Vocabulary used | 51 | 62 | **84** | Transformer |
| Novelty | 0.6790 | **0.8279** | 0.6538 | Attention-LSTM |
| Average caption length | 13.68 | 13.96 | 13.33 | — |
| CIDEr shuffled | 0.2033 | 0.1589 | 0.1489 | — |

All models were evaluated on the same 5,794 test images. Values are rounded for readability; the evaluation JSON files retain full precision.

### Results Interpretation

**1. Show-and-Tell achieved the strongest reference-overlap scores.**

It obtained the highest BLEU-1 through BLEU-4, ROUGE-L, and CIDEr scores.

**2. Transformer achieved the highest caption diversity.**

It generated the largest number of unique captions and achieved the highest distinct-caption ratio, Distinct-1, Distinct-2, and vocabulary usage.

**3. Attention-LSTM achieved the highest novelty.**

Its generated captions were least likely to be verbatim copies of normalized training captions.

**4. No architecture dominates every metric.**

The results reveal a trade-off between reference similarity, diversity, and novelty.

**5. Higher diversity does not automatically mean higher caption accuracy.**

Although Transformer generated more varied captions, its BLEU and CIDEr scores were lower than Show-and-Tell in this experiment.

**6. Grounding gap is an additional diagnostic.**

It measures the difference between correct-reference and shuffled-reference CIDEr, but it is not a definitive visual-grounding evaluation.

---

## 9. Qualitative Evaluation

Quantitative metrics do not fully capture caption quality. Generated captions should also be compared directly with the reference captions.

Qualitative inspection should consider:

- Whether the caption describes attributes visible in the image.
- Whether colors, beak shape, body shape, and other bird attributes are correct.
- Whether unsupported visual details are introduced.
- Whether the model repeats generic descriptions across different images.
- Whether increased diversity produces useful visual details or merely different wording.

CUB reference captions are human-written and may contain spelling errors or disagree about image attributes. Therefore, a semantically reasonable generated caption may still receive a lower n-gram score if its wording differs from the references.

Qualitative examples should be interpreted alongside quantitative metrics.

---

## 10. Running the Implementation

Run commands from the repository root with the project's virtual environment activated.

### Train the Transformer

```bash
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder transformer
```

### Generate a Caption

```bash
python -m src.cli predict --task caption --checkpoint outputs/captioning/runs/captioning_transformer_v2/best.pt --image path/to/bird.jpg --beam-size 3
```

### Evaluate on the Test Split

The reported cross-model comparison uses greedy decoding:

```bash
python -m src.cli evaluate --task caption --checkpoint outputs/captioning/runs/captioning_transformer_v2/best.pt --split test --beam-size 1
```

Evaluation saves metric and example JSON files next to the checkpoint unless another output directory is specified.

### Required Resources

Before training or evaluation, ensure that:

- The Hugging Face datasets are accessible.
- The shared split file exists at the configured path.
- The vocabulary file can be created or loaded.
- `configs/milestone_2.yaml` points to the correct Milestone 1 encoder checkpoint.
- The encoder checkpoint is identical to the one used during training.

The Google Drive artifact path belongs to the Colab environment. The repository output path in the commands follows the configured default and may need adjustment on another machine.

---

## 11. Testing and Verification

The branch test suite was executed locally on Windows using the project's virtual environment:

```powershell
python -m pytest tests -q
```

**Latest reported result: 281 tests passed.**

This verifies the tested software components, including model behavior, decoder operations, data handling, evaluation utilities, and CLI integration.

Passing tests do not by themselves guarantee bit-for-bit reproducibility across machines. Reproduction also depends on dataset versions, checkpoint files, configuration, random seeds, and the runtime environment.

---

## 12. Limitations

- Transformer did not outperform Show-and-Tell on the reference-overlap metrics in this experiment.
- Higher diversity does not necessarily imply more accurate visual descriptions.
- CUB reference captions contain noise and may disagree about image attributes.
- The reported comparison uses greedy decoding; beam-search results should not be mixed with these results.
- Grounding gap is a diagnostic rather than a definitive measure of visual grounding.
- Training was performed on a Colab T4 GPU; runtime and numerical results may vary across environments.
- The frozen encoder limits the captioning models to the visual information represented by its pretrained features.

---

## 13. Conclusion

This branch extends the image-captioning pipeline with a Transformer decoder that uses cross-attention over 49 spatial features extracted by a frozen ResNet-18 encoder.

Under the shared greedy test protocol:

- Show-and-Tell achieved the strongest BLEU, ROUGE-L, CIDEr, and grounding-gap results.
- Transformer achieved the highest caption diversity.
- Attention-LSTM achieved the highest novelty.

The experiment demonstrates that captioning architectures should be compared using multiple complementary metrics rather than a single score.

The Transformer implementation is integrated into the repository's Python modules and CLI, and the latest local test run reported **281 passing tests**.