# Report draft — Task 2.2: Image Captioning

**Status:** draft. Round 1 trained and failed (template collapse, §7); round 2 is the method reported in §4.
Values marked **[RESULTS PLACEHOLDER]** are filled in after the round-2 Colab runs.
Every other number comes from the code in `src/captioning/` and the analyses behind
`docs/Milestone_2/captioning_data_contract.md`.

---

## 1. Task

Generate an English description of a bird photograph. As the assignment requires, the Milestone 1 visual
encoder is **frozen**, its features are mapped into a language decoder (LSTM), and captions are generated
**autoregressively**, one token at a time.

## 2. Data and preprocessing

**Source.** Hugging Face `Multimodal-Fatima/CUB_train` and `CUB_test` (CUB-200-2011 with the Reed et al.
captions). Every image has exactly **10 captions**.

| Split | Source | Images | Captions |
|---|---|---|---|
| Train | `CUB_train`, `train_indices` of the shared Phase 1 split | 4,795 | 47,950 |
| Validation | `CUB_train`, `val_indices` | 1,198 | 11,980 |
| Test | `CUB_test`, all records | 5,794 | 57,940 |

- The validation split reuses the Phase 1 split (`outputs/eda/split_indices.json`, seed 42), so all
  captions of an image stay in the same split. A known duplicate image was removed in Phase 1.
- **No image appears in both train and test** (checked).
- Images use the Phase 1 transforms: resize to 224×224, `[0, 1]` RGB, no external normalisation (the
  encoder normalises internally). Training adds a random horizontal flip and ±10° rotation.

**Text pipeline.**
1. Normalise: lowercase, collapse whitespace, `’` → `'`.
2. Tokenise (`candidate_a_v2`): words with their contractions (`bird's`) are one token; hyphens and
   punctuation become separate tokens.
3. Build the vocabulary from the **training captions only**, keeping tokens seen at least `min_freq = 5`
   times. Special tokens are `<PAD>=0`, `<UNK>=1`, `<START>=2`, `<END>=3`.
4. Encode as `<START> w1 … wn <END>`, at most `max_len = 40` tokens. Longer captions are cut and keep `<END>`.

| Item | Value |
|---|---|
| Vocabulary size | **1,148** (including the 4 special tokens) |
| Training tokens covered by the vocabulary | 99.52% |
| Validation tokens mapped to `<UNK>` | **0.54%** (7.2% of validation captions contain at least one) |
| Captions cut at 40 tokens | train 0.67%, validation 0.61%, test 0.63% (≈ **0.6%**) |

Choosing `min_freq` (validation `<UNK>` rate): a lower threshold triples the vocabulary for a small gain.

| `min_freq` | 1 | 2 | 3 | **5** | 10 |
|---|---|---|---|---|---|
| Vocabulary size | 3,702 | 1,994 | 1,504 | **1,148** | 805 |
| Validation `<UNK>` tokens | 0.20% | 0.32% | 0.41% | **0.54%** | 0.82% |

**Training batches.** In each epoch, every training image contributes **one of its 10 captions, drawn at
random**, so the model sees different captions across epochs. Validation and test batches carry all 10
captions as references.

**Horizontal flip.** Flipping changes left and right, which would contradict a caption that mentions a
side. Only **19 of 47,950** training captions (0.04%) contain "left" or "right", so flipping stays on.

**Noisy references.** The captions were written by crowd workers and are noisy. Test image 2253 has
these references:

> "this **board** has a large head for its body, a very long pointed bill, and a combination of white and
> dark gray feathers."
> "this bird has a very long, thick black bill, a brown head, a white throat, and a brown and white body."
> "this is a black bird with white spots, a white throat and a black head."

The first has a typo ("board"), and the three disagree about the colours. The vocabulary also keeps
spelling variants as different tokens (for example "gray" and "grey"). This noise limits any metric that
compares wording.

## 3. Models

Both models share the frozen encoder: the fine-tuned ResNet18 from Milestone 1
(`checkpoints/finetuning_best_model.pth`, 11,176,512 parameters). Its parameters have
`requires_grad=False`, its BatchNorm layers always stay in eval mode, and it runs under
`torch.no_grad()`. Only the decoder is trained. Tests check that the encoder receives no gradients and
that its BatchNorm statistics do not change.

### 3.1 Show and Tell (baseline): `show_tell`

```text
image ─► frozen ResNet18 ─► pooled [B,512] ─► Linear ─► h0, c0
                                                         │
 <START> w1 … wn ─► Embedding(256) ─► LSTM(512) ─► Dropout(0.5) ─► Linear ─► next-word logits [B,T,1148]
```

The image is summarised by one 512-dimensional vector that only sets the LSTM's initial state. After that,
the decoder never looks at the image again. **2,985,084 trainable parameters.**

### 3.2 Show, Attend and Tell: `attention`

```text
image ─► frozen ResNet18 ─► layer4 [B,512,7,7] ─► 49 region vectors [B,49,512]
                                                   │ mean ─► Linear ─► h0, c0
for each step t:
   α_t = softmax( w · tanh(W_f f_i + W_h h_{t-1}) )            additive (Bahdanau) attention over the 49 regions
   z_t = σ(f_β(h_{t-1})) ⊙ Σ_i α_t,i f_i                       gated context vector
   h_t = LSTMCell([Embedding(w_{t-1}); z_t], h_{t-1})          Embedding 256, hidden 512, attention 256
   logits_t = Linear(Dropout(h_t))
```

At every word, the decoder chooses which of the 7×7 image regions to look at. The weights `α_t` can be
shown as heatmaps. **4,559,229 trainable parameters.**

### 3.3 Why two decoders

`captioning_design.md` §7.3 asks for one coherent architecture, not several decoder types combined
without a reason. The two decoders are **not combined**: Show and Tell is the **baseline**, and Show,
Attend and Tell is the **main model**. They differ in one design choice: whether the decoder sees only a
global image vector at the start, or attends to image regions at every word. Comparing them measures what
spatial attention adds on top of the same frozen encoder, vocabulary, training setup and metrics.

### 3.4 Generation

Generation is autoregressive: start from `<START>`, feed each predicted token back, and stop at `<END>` or
after 40 tokens.
- **Greedy decoding** (most likely token at each step) is used during validation, every epoch.
- **Beam search** keeps the `k` best partial captions by summed log-probability and returns the best finished
  one. An optional length penalty ranks the finished captions by `score / length^α` (α = 0: off).
- **Round 2: the decoding is chosen on validation** (§7.2) among greedy, beam 3, and beam 3 with α = 0.7.
  Rule: the best validation CIDEr-D among the settings that keep at least **10% distinct captions**
  (`distinct_captions_ratio ≥ 0.10`); if none does, the setting with the highest ratio. The test split is
  then evaluated **once**, with the chosen setting. (Round 1 used beam 3 for everything.)

## 4. Training setup

| Setting | Value |
|---|---|
| Objective | Teacher forcing: input `captions[:, :-1]`, target `captions[:, 1:]`, cross-entropy ignoring `<PAD>` |
| Attention regularisation | + λ · mean over images and regions of (1 − Σ_t α_t,i)², λ = 1.0 (attention decoder only). Encourages every region to receive attention at some step. Steps whose target is `<PAD>` are excluded. |
| Optimiser | Adam, learning rate 4e-4, decoder parameters only |
| Gradient clipping | global norm 5.0 |
| Batch size / epochs | 32 / at most 30 |
| Learning-rate schedule | ReduceLROnPlateau on the **validation loss** (factor 0.5, patience 2) |
| Model selection | lowest **validation loss** → `best.pt`; the best validation CIDEr-D epoch is kept as `best_cider.pt` for reference only |
| Early stopping | 5 epochs without lowering the validation loss by more than `min_delta` = 0.001 |
| Precision | mixed precision (AMP) on GPU |
| Seed | 42 |
| Hardware | Google Colab GPU (T4) **[RESULTS PLACEHOLDER: GPU, time per epoch, epochs trained]** |
| Tracking | `history.json`, `curves.png`, MLflow (experiment `captioning`) |

These are the **round-2** settings. Round 1 used validation CIDEr-D for the learning-rate schedule, model
selection and early stopping, which failed (§7). Everything else is identical in both rounds.

Config: `configs/captioning_train.yaml` (round-2 runs go to new folders `captioning_<decoder>_v2/`, so round-1
runs are kept). Command:
`python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder attention|show_tell`.

## 5. Metrics

All metrics compare a generated caption with the **10 reference captions** of the same image. Before
scoring, every text is normalised the same way: the same tokenizer, `<PAD>/<START>/<END>` dropped, and
punctuation-only tokens dropped.

| Metric | What it measures |
|---|---|
| BLEU-1…4 | n-gram precision against the references (corpus-level, NLTK). BLEU-1: word choice; BLEU-4: 4-word phrases. Has a brevity penalty, no recall. |
| ROUGE-L | F1 of the longest common subsequence with the best-matching reference (word order, recall-aware). |
| **CIDEr-D** | TF-IDF-weighted n-gram similarity (n = 1…4) with a length penalty. n-grams common in all references ("this bird has") count little; image-specific words count more. The **model-selection metric**. |
| Distinct captions, distinct-2, vocabulary used | Diversity. Detects a model that writes the same template for every image. |
| Novelty | Share of generated captions that are not copied verbatim from the training captions. |
| **Grounding gap** | CIDEr-D with the correct references minus CIDEr-D with references shuffled across images (seeded, no image keeps its own). Measures how much the caption depends on **this** image. |

## 6. Baselines and why BLEU alone is misleading on CUB

Non-learned baselines on validation, each scored against references 2–10 of each image (9 references):

| Baseline | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Distinct captions | Vocab used | Novelty |
|---|---|---|---|---|---|---|---|
| Human: reference 1 of the **same** image | 0.733 | 0.232 | 0.462 | 0.228 | 1,197 | 857 | 98.6% |
| Human: reference 1 of a **random other** image | 0.634 | 0.133 | 0.401 | 0.062 | 1,197 | 857 | 98.6% |
| Fixed "this bird has a white belly and black wings" | 0.773 | 0.434 | 0.566 | 0.147 | 1 | 9 | 100% |
| Most frequent training caption "this bird has wings that are brown and has a white belly" | **0.870** | **0.568** | **0.697** | **0.418** | 1 | 11 | 0% |

**CUB captions are templated.**
- 62.3% of validation images have a reference starting "this bird has wings that are …".
- 89 images (7.4%) have the exact sentence "this bird has wings that are brown and has a white belly" as a
  reference.

As a result, **one sentence repeated for every image beats real human captions on every word-overlap
metric**, including BLEU-4 (0.568 vs 0.232). It also beats them on CIDEr-D (0.418 vs 0.228) and wins on
61.7% of individual images. CIDEr-D does rank humans above the hand-written fixed caption, and it is the
metric that most clearly penalises a caption from the wrong image (0.062). But it is not enough on its own.

So no single score is reported alone. Every result is reported with:
- the **diversity** metrics: a template model has `distinct_captions` near 1;
- the **grounding gap**: a constant caption has a gap of exactly 0, because pairing it with other
  references changes nothing;
- qualitative examples.

A good model should have a high CIDEr-D, thousands of distinct captions and a clearly positive grounding
gap.

## 7. Results

### 7.1 Round 1: template collapse (failure analysis)

Round 1 selected `best.pt` by validation CIDEr-D (greedy), stopped early on it, and evaluated with beam 3.
**Both decoders collapsed to a template caption:**

> "this bird has wings that are black and has a white belly"

Three parts of the method made this worse:

1. **CIDEr-D-based selection was gamed.** §6 shows that one frequent template beats human captions on CIDEr-D
   on CUB. Selection by validation CIDEr-D therefore picked the epochs where the captions were *least*
   diverse:

   | Decoder | Selected epoch | Val CIDEr-D | Distinct val captions (greedy, of 1,198) |
   |---|---|---|---|
   | Show, Attend and Tell | 3 | 0.516 | 37 |
   | Show and Tell | 14 | 0.668 | 57 |

   Both CIDEr-D values are above the human baseline (0.228) and the best single-sentence baseline (0.418):
   the score rewarded the template, not better descriptions.
2. **Early stopping on CIDEr-D stopped the attention run at epoch 8 while the validation loss was still
   decreasing**, so it never trained long enough to leave the template.
3. **Beam search reduced diversity further.** Beam 3 cut the distinct validation captions to **6**
   (attention) and **19** (Show and Tell), from **142–187** with greedy decoding. Beam search finds the most
   likely sentence, and on CUB that is the template.

**[RESULTS PLACEHOLDER]** Round-1 val/test scores (beam 3) from `captioning_<decoder>/<split>_beam3_metrics.json`,
for comparison with round 2.

### 7.2 Round 2: method

- **Select by validation loss.** The validation loss measures how well the model predicts the reference words
  of each image. Unlike CIDEr-D, a template cannot lower it on every image. Early stopping and the
  learning-rate schedule follow the validation loss too. CIDEr-D is still logged every epoch, and its best
  epoch is saved as `best_cider.pt`, but it is not used for selection.
- **Choose the decoding on validation, with a diversity floor.** Greedy, beam 3, and beam 3 with length
  penalty 0.7 are scored on validation. The setting with the best CIDEr-D among those with at least 10%
  distinct captions (≥ 120 of 1,198) is kept; if none qualifies, the most diverse one is. This blocks a
  decoding that wins CIDEr-D by repeating one sentence. Test is evaluated once with the chosen setting.
- Every result is reported with diversity, novelty and the grounding gap, next to the baselines of §6.

**[RESULTS PLACEHOLDER]** Validation table of the decoding selection (from `decoding_selection.json`):

| Decoder | Decoding | Val CIDEr-D | Distinct captions | Ratio | Chosen |
|---|---|---|---|---|---|
| Show and Tell | greedy | [ ] | [ ] | [ ] | [ ] |
| Show and Tell | beam 3 | [ ] | [ ] | [ ] | [ ] |
| Show and Tell | beam 3, α = 0.7 | [ ] | [ ] | [ ] | [ ] |
| Show, Attend and Tell | greedy | [ ] | [ ] | [ ] | [ ] |
| Show, Attend and Tell | beam 3 | [ ] | [ ] | [ ] | [ ] |
| Show, Attend and Tell | beam 3, α = 0.7 | [ ] | [ ] | [ ] | [ ] |

**[RESULTS PLACEHOLDER]** — round 2, chosen decoding (`decoding_selection.json`). The models are scored
against all 10 references, the baselines in §6 against 9, which gives the models a small advantage.

### 7.3 Round 2: validation (1,198 images)

| Model | Decoding | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Grounding gap | Distinct captions | Distinct-2 | Vocab used | Novelty |
|---|---|---|---|---|---|---|---|---|---|---|
| Show and Tell (`show_tell`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Show, Attend and Tell (`attention`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

### 7.4 Round 2: test (5,794 images)

| Model | Decoding | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Grounding gap | Distinct captions | Distinct-2 | Vocab used | Novelty |
|---|---|---|---|---|---|---|---|---|---|---|
| Show and Tell (`show_tell`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Show, Attend and Tell (`attention`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

### 7.5 Round 2: training curves and qualitative examples

**[RESULTS PLACEHOLDER]**
- `curves.png` of both runs: training/validation cross-entropy, validation CIDEr-D and distinct validation
  captions per epoch, with the selected epoch marked. State the selected epoch, the best-CIDEr-D epoch, and
  whether the distinct captions recovered after the early collapse.
- Six test images with both captions, two references each, and the attention heatmaps of the attention
  model (from the training notebook).
- Comment on: generic or template captions, wrong colours, repetition, and whether the attention lands on
  the bird and on the part being named (head, wings, belly).

## 8. Verification

- **Unit tests** (CPU, random weights, tiny fake data), all passing:
  - batch format and padding;
  - output shapes of both decoders, and attention weights that sum to 1;
  - generation starts with `<START>`, stops at `<END>`, and respects the maximum length;
  - beam search with beam size 1 gives exactly the greedy output;
  - the encoder receives no gradients;
  - changing the outputs at `<PAD>` positions does not change the loss;
  - a checkpoint saved and loaded gives identical outputs;
  - resuming continues at the right epoch;
  - selection by validation loss picks the lowest-loss epoch, and `best_cider.pt` keeps the best CIDEr-D epoch;
  - early stopping follows the selection metric and `min_delta`;
  - the decoding-selection rule, including its fallback;
  - round-2 runs never overwrite round-1 runs;
  - the command-line interface.
- **Overfitting check:** a few training steps on 2 samples reproduce both captions exactly. In the Colab
  check notebook, a small LSTM overfit on one real batch reproduced **32/32** captions, which shows that
  batching, shifting, padding, loss masking, decoding and metrics fit together.
- **Metric sanity checks:**
  - identical captions score BLEU = ROUGE-L = 1;
  - a caption copied from a random other image scores CIDEr-D 0.062 against 0.228 for the same image;
  - a constant caption has a grounding gap of exactly 0.
- **Encoder integrity:** the SHA-256 of the M1 checkpoint is recorded in every decoder checkpoint and
  checked when it is loaded.

## 9. Limitations and failure modes

- **Frozen encoder.** The features were trained for 200-way species classification, not for describing
  parts and colours. Fine-tuning the encoder is not allowed for this task.
- **Coarse attention.** The 7×7 `layer4` grid is coarse: small parts (eye ring, bill tip) fall inside one
  32×32-pixel cell.
- **Noisy references and templates.** Typos, disagreeing references and a few dominant sentence patterns
  cap word-overlap scores and reward generic captions (§6).
- **Training signal.** One random caption per image per epoch, and the validation loss uses only the first
  reference of each image, so it is a noisy selection signal.
- **Template attraction.** Maximum-likelihood training on templated captions pulls the model toward the most
  frequent sentence (round 1). Round 2 changes the selection and the decoding, not the training objective, so
  it may reduce the collapse but cannot remove it.
- **CIDEr-D's IDF** comes from the evaluated split's references, so scores are comparable only within the
  same split.
- **Beam search** favours the most likely, most generic sentence (round 1: 6–19 distinct captions). Only
  α ∈ {0, 0.7} and beam ∈ {1, 3} are compared; nothing else is tuned.
- **The 10% diversity floor** in the decoding rule is a judgement call, not a tuned value.
- **Resuming** after a disconnect restores the model, optimiser, scheduler and early-stopping state, but
  is not bit-exact: the random state is re-seeded.
- **Left and right** in captions can be wrong after a horizontal flip (0.04% of captions).
- **[RESULTS PLACEHOLDER]** Add the failure modes seen in the real outputs (e.g. repeated phrases, wrong
  colours, the same caption for many images).
