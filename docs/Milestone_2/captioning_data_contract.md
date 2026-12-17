# Milestone 2 — Captioning Data Contract

**Owner:** Mariam Tarek · **For:** Logy (captioning decoder, training, generation)
**Code:** `src/captioning/` (`vocabulary.py`, `dataset.py`, `evaluate.py`) · **Config:** `configs/captioning.yaml`

Special-token IDs, `min_freq` and `max_len` are **proposed values pending team confirmation**. They are named constants, so changing them is a one-line edit plus a vocabulary rebuild.

---

## 1. Getting the loaders and vocabulary

Run from the repository root:

```python
from src.captioning import create_captioning_loaders, load_captioning_config
from src.utils import set_seed

config = load_captioning_config("configs/captioning.yaml")
set_seed(config["seed"])          # also seeds the random caption choice when num_workers=0
train_loader, val_loader, test_loader, vocab = create_captioning_loaders(config)
```

| Loader | Source | Images | Batches (bs=32) | Shuffle | Mode |
|---|---|---|---|---|---|
| `train_loader` | `CUB_train`, `train_indices` | 4,795 | 150 | yes (generator seeded with `seed`) | train |
| `val_loader` | `CUB_train`, `val_indices` | 1,198 | 38 | no | eval |
| `test_loader` | `CUB_test`, all records | 5,794 | 182 | no | eval |

The vocabulary is loaded from `outputs/captioning/vocab.json`, which is tracked in git. It is only rebuilt, from training captions, if that file is missing. If its `min_freq` or `max_len` differs from the config, loading fails with an error instead of silently using a mismatched vocabulary.

---

## 2. Batch format

Each loader yields a `dict` from `collate_captions`:

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| `image` | `[B, 3, 224, 224]` | `float32` | RGB in `[0, 1]`, **no ImageNet normalization** |
| `captions` | `[B, T]` | `int64` | `<START> w1 … wn <END>` then `<PAD>`; `T` = longest row in the batch, `T ≤ 40` |
| `lengths` | `[B]` | `int64` | Tokens per row **including** `<START>` and `<END>` (= number of non-pad positions) |
| `padding_mask` | `[B, T]` | `bool` | `True` = padding. Same convention as PyTorch `key_padding_mask` |
| `references` | `list[list[str]]` | — | All 10 raw captions per image (whitespace-trimmed), for metrics |
| `image_ids` | `list[int]` | — | Record index within the source split (`CUB_train` or `CUB_test`) |

Guaranteed for every row: `captions[:, 0] == START_ID`; exactly one `END_ID` at position `lengths - 1`; `PAD_ID` everywhere after it; `padding_mask == (captions == PAD_ID)`.

**Caption sampling.**
- **train mode:** each time an image is loaded, one of its 10 captions is drawn at random (`torch.randint`), so each epoch shows one random caption per image.
- **eval mode (val and test):** the **first** caption is encoded, for the validation loss, and `references` always holds all 10.

---

## 3. Vocabulary

| Item | Value |
|---|---|
| File | `outputs/captioning/vocab.json` (`Vocabulary.load(path)`) |
| Size | **1,148** including the 4 special tokens |
| Special tokens | `<PAD>=0`, `<UNK>=1`, `<START>=2`, `<END>=3` (constants `PAD_ID`, `UNK_ID`, `START_ID`, `END_ID`) |
| Built from | Training captions only (47,950 captions from 4,795 images) |
| `min_freq` | 5 (rarer words become `<UNK>`) |
| `max_len` | 40 tokens **including** `<START>`/`<END>`; longer captions are cut and `<END>` is kept |
| Tokenizer | `candidate_a_v2`: lowercase, collapse whitespace, `’`→`'`, contractions kept (`bird's`), hyphens split, punctuation as separate tokens |

```python
from src.captioning import Vocabulary, PAD_ID, START_ID, END_ID
vocab.encode("A small red bird.")   # [2, 4, 18, 36, 6, 8, 3]
vocab.decode(ids)                   # stops at <END>, drops <PAD>/<START>/<END>, keeps <UNK>
len(vocab)                          # 1148 -> output layer size
```

---

## 4. Teacher forcing and loss

The dataset does **not** shift captions; the model does:

```python
captions = batch["captions"]                 # [B, T]
decoder_input = captions[:, :-1]             # <START> w1 ... (ends before the last column)
target = captions[:, 1:]                     # w1 ... <END> <PAD>...
input_pad_mask = batch["padding_mask"][:, :-1]   # for nn.Transformer*(tgt_key_padding_mask=...)
input_lengths = batch["lengths"] - 1             # for pack_padded_sequence with an RNN

logits = model(images, decoder_input)        # [B, T-1, len(vocab)]
loss = nn.CrossEntropyLoss(ignore_index=PAD_ID)(
    logits.reshape(-1, logits.size(-1)), target.reshape(-1)
)
```

In rows shorter than `T`, `<END>` stays in `decoder_input`, but its target is `<PAD>`, so it is ignored by the loss. A Transformer decoder also needs a causal mask, which is not provided.

---

## 5. Images and the shared encoder

Images are already in the encoder's expected format: `float32`, `[0, 1]`, RGB, 224×224, using the Phase 1 transforms. Train adds a random horizontal flip and ±10° rotation; val and test only resize. **Do not normalize**: `VisualEncoder` applies ImageNet normalization internally. The dataset raises an error if an image is not `float32` in `[0, 1]`.

From `shared_encoder.md`:

```python
from src.models import VisualEncoder

encoder = VisualEncoder(checkpoint_path="checkpoints/finetuning_best_model.pth").to(device)
encoder.freeze()                              # required for captioning

with torch.no_grad():                         # freeze() does not disable autograd by itself
    features = encoder(batch["image"].to(device))
spatial_features = features["layer4"]         # [B, 512, 7, 7]
global_features = features["pooled"]          # [B, 512]
visual_tokens = spatial_features.flatten(2).transpose(1, 2)   # [B, 49, 512]
```

Read the checkpoint path from `configs/milestone_2.yaml` (`encoder.checkpoint_path`). Don't copy it into another config.

---

## 6. Evaluation

```python
from src.captioning import evaluate_loader, evaluate_captions, save_examples, METRIC_CONFIG
from src.captioning.vocabulary import split_captions

def generate_fn(images):           # images: [B, 3, 224, 224] on CPU
    images = images.to(device)
    return greedy_decode(model, images, max_len=vocab.max_len)   # B sequences of token IDs

# Raw training captions enable the "novelty" metric (reads only the text column).
descriptions = list(train_loader.dataset.dataset["description"])
train_captions = [c for i in train_loader.dataset.indices for c in split_captions(descriptions[i])]

metrics, records = evaluate_loader(generate_fn, val_loader, vocab, train_captions=train_captions)
# metrics: bleu_1..bleu_4, rouge_l, cider, distinct_captions, distinct_captions_ratio,
#          distinct_1, distinct_2, vocab_used, avg_length, novelty, n_samples
save_examples(records, "outputs/captioning/val_examples.json", n=20, seed=42)

# Or, with already-decoded strings:
evaluate_captions(hypotheses, references, train_captions=None)
```

Evaluate a **whole split in one call**: CIDEr-D's IDF is computed from that split's references, so per-batch CIDEr values cannot be averaged, and a single image always scores 0.

**What `generate_fn` must return:** `B` token-ID sequences, as `list[list[int]]` or a `[B, L]` tensor. Each sequence may start with `<START>` and may be padded. Decoding stops at the first `<END>`.

**Metric configuration** (`METRIC_CONFIG`; report it with the scores):
- **Normalization.** Drop `<PAD>/<START>/<END>`, keep `<UNK>` (it never matches a reference), tokenize with the same `candidate_a_v2` tokenizer, and drop punctuation-only tokens. References are not mapped through the vocabulary.
- **BLEU.** NLTK `corpus_bleu`, corpus level, cumulative BLEU-1..4 with uniform weights, all references per image, no smoothing.
- **ROUGE-L.** `rouge-score` ROUGE-L F1 on the same tokens, no stemming. The best score over each image's references, then the mean over images.
- **CIDEr-D.** `pycocoevalcap` `Cider` (pure Python, no Java), the coco-caption CIDEr-D: n=4, σ=6, clipped TF-IDF n-grams, scaled ×10, on the same tokens. IDF comes from the evaluated split's references.
- **Grounding gap.** `compute_grounding_gap(hypotheses, references, seed=42)` returns `cider_matched`, `cider_shuffled`, and `grounding_gap = cider_matched - cider_shuffled`. The shuffled run pairs each image with another image's references (a seeded derangement: no image keeps its own), with the same IDF. A gap near 0 means the captions do not depend on the image; a constant caption scores exactly 0. Call it separately on a whole split; it is not part of `evaluate_captions`.
- **Diversity.** `distinct_captions` (count and ratio to N); `distinct_1`/`distinct_2` = unique ÷ total unigrams/bigrams; `vocab_used` = distinct generated words excluding `<UNK>`; `avg_length` in tokens; `novelty` = fraction of generated captions **not** found verbatim among the normalized training captions.

**Validation baselines** (1,198 images; every hypothesis scored against references 2–10, so the rows are comparable). Report the model next to these:

| Baseline | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Distinct captions | Distinct-2 | Vocab used | Novelty |
|---|---|---|---|---|---|---|---|---|
| Human: reference 1 of the **same** image | 0.733 | 0.232 | 0.462 | 0.228 | 1,197 (99.9%) | 0.241 | 857 | 98.6% |
| Human: reference 1 of a **random other** image | 0.634 | 0.133 | 0.401 | 0.062 | 1,197 (99.9%) | 0.241 | 857 | 98.6% |
| Fixed "this bird has a white belly and black wings" | 0.773 | 0.434 | 0.566 | 0.147 | 1 (0.08%) | 0.001 | 9 | 100% |
| Most frequent train caption "this bird has wings that are brown and has a white belly" | **0.870** | **0.568** | **0.697** | **0.418** | 1 (0.08%) | 0.001 | 11 | 0% |

### Why BLEU alone is misleading on CUB

- **CUB captions are templated.** 62% of validation images have a reference starting "this bird has wings that are …", and 7.4% contain the exact sentence "this bird has wings that are brown and has a white belly". One sentence repeated for every image gets the **best BLEU, ROUGE-L, and CIDEr-D in the table**, ahead of real human captions. It beats the human caption on 61.7% of individual images by CIDEr-D.
- **CIDEr-D helps but is not enough.** It does rank humans above the hand-picked fixed caption (0.228 vs 0.147), and it is the only metric that clearly punishes captions from the wrong image (0.062). But the most frequent template still wins (0.418), because it matches many references word for word.
- **Diversity separates them immediately.** Humans write 1,197 different captions with 857 distinct words. A constant baseline has 1 caption, distinct-2 ≈ 0.001, and novelty 0% (copied from training) or 100% (invented, yet identical for every image).
- **Report together:** BLEU-1..4, ROUGE-L, CIDEr-D, `distinct_captions`/`distinct_2`/`vocab_used`/`novelty`, the constant-caption rows above, and qualitative examples (`save_examples`). A model that scores like the bottom row with `distinct_captions` near 1 has collapsed to a template, whatever its BLEU.

---

## 7. Real-data checks (cached HF data, offline)

| Check | Result |
|---|---|
| Captions per image | always 10 (train and test); no empty lines |
| `CUB_test` format | same columns and features as `CUB_train` |
| Train ↔ test identical images (pixel MD5) | **0**; within train, only the known pair 1712/1731 (1712 is excluded from the split) |
| Val UNK rate | 0.544% of tokens; 7.21% of captions contain at least one `<UNK>` |
| Captions truncated at `max_len=40` | train 0.665%, val 0.609%, test 0.630% (median length 15 tokens, max 90) |
| Train-token coverage by vocab | 99.52% |
| "left"/"right" in train captions | 19 of 47,950 (0.04%), so horizontal-flip augmentation is safe |
