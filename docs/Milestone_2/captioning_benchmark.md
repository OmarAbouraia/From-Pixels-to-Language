# Milestone 2 — Captioning Benchmark

This document compares our three captioning models with a **published open-source captioner**, BLIP. All models are scored on the same test split, against the same reference captions, with the same metric code and the same decoding.

- Code: `src/captioning/benchmark.py`
- Tests: `tests/test_captioning_benchmark.py`
- GPU notebook (Kaggle/Colab): `Notebooks/Experiments/phase2_benchmarks_gpu.ipynb`
- Raw results with example captions: `figures/captioning/benchmark_results.json`

Our models and their full results are described in `README_TRANSFORMER_BRANCH.md` (§5–§8). The colorization benchmark is in `colorization_benchmark.md`.

---

## 1. Models compared

| Method | Source | Training data | Decoder | Params |
|---|---|---|---|---:|
| **Show-and-Tell** (ours) | This project | CUB train split, 4,795 images × 10 captions | LSTM on the pooled feature | ResNet18 encoder (frozen) + decoder |
| **Attention-LSTM / Show, Attend and Tell** (ours) | This project | Same | LSTM with attention over the 7 × 7 feature map | Same encoder + decoder |
| **Transformer** (ours) | This project | Same | Transformer decoder with cross-attention | Same encoder + decoder |
| **BLIP base**, Li et al., ICML 2022 | [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base), BSD-3 | 129 M image–text pairs, fine-tuned for captioning on COCO. **Never trained on CUB.** | ViT-B/16 image encoder + BERT-style text decoder | 224 M |

We run BLIP in two ways:
- **BLIP (unconditional):** its default use. It describes the image freely.
- **BLIP (prompted):** BLIP's documented *conditional captioning*. It starts the caption with the text `"this bird has"` and continues it. This is the most common opening phrase of CUB captions. It asks BLIP to describe the bird rather than the scene, without any training.

## 2. Protocol: why the comparison is fair

| Aspect | Same for every model |
|---|---|
| Split | All **5,794** images of the CUB-200-2011 official test split, `Multimodal-Fatima/CUB_test`. |
| References | All captions of each image (10 per image), raw, from `split_captions`, exactly as in our evaluation. |
| Metric code | Our `evaluate_captions` and `compute_grounding_gap`: the same normalization, corpus BLEU-1..4, ROUGE-L, CIDEr-D, diversity and novelty. |
| Decoding | **Greedy** (beam size 1, no sampling), the decoding used for our reported test numbers. BLIP is limited to 30 new tokens. |
| Images | Each model uses its own native preprocessing on the same images. Ours: 224 × 224 into ResNet18. BLIP: its processor, 384 × 384. |

**Why the full split.** CIDEr-D computes its IDF weights from the evaluated set. A CIDEr score on a subset therefore cannot be compared with a full-split CIDEr, so BLIP was run on all 5,794 images.

**Where our numbers come from.** Our numbers are the team's reported test results, from `README_TRANSFORMER_BRANCH.md` §8, produced with the same `evaluate_captions` code. The trained captioning checkpoints were not on the machine that ran BLIP, so they were not re-generated here. The notebook can do this on a GPU.

## 3. Results

Full test split (5,794 images), greedy decoding. Higher is better for every metric in the main table.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr-D | Grounding gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Show-and-Tell (ours)** | **0.904** | **0.779** | **0.646** | **0.525** | **0.625** | **0.503** | **0.299** |
| Attention-LSTM (ours) | 0.893 | 0.756 | 0.612 | 0.481 | 0.598 | 0.415 | 0.256 |
| Transformer (ours) | 0.886 | 0.757 | 0.619 | 0.490 | 0.607 | 0.433 | 0.284 |
| BLIP base, prompted "this bird has" | 0.471 | 0.421 | 0.370 | 0.301 | 0.526 | 0.185 | 0.132 |
| BLIP base, unconditional | 0.366 | 0.189 | 0.098 | 0.046 | 0.320 | 0.022 | 0.017 |

Diversity and style:

| Model | Distinct-caption ratio | Vocabulary used | Novelty | Avg. length (tokens) |
|---|---:|---:|---:|---:|
| Show-and-Tell (ours) | 0.069 | 51 | 0.679 | 13.7 |
| Attention-LSTM (ours) | 0.124 | 62 | 0.828 | 14.0 |
| Transformer (ours) | 0.210 | 84 | 0.654 | 13.3 |
| BLIP base, prompted | 0.092 | 279 | 0.985 | 6.6 |
| BLIP base, unconditional | 0.241 | 334 | 1.000 | 7.1 |
| *CUB reference captions* | – | – | – | *15.3* |

**Summary.**
- On every reference-overlap metric, all three of our models clearly beat BLIP. The best, Show-and-Tell, has 2.7× BLIP-prompted's CIDEr-D and 1.7× its BLEU-4.
- BLIP writes more varied text: 279–334 distinct words vs. our 51–84. It almost never copies a training caption, since it has never seen any.

**Example captions** (test image 1500; the reference is a bright blue bird with a black eye-ring):

| Source | Caption |
|---|---|
| Reference | "a bright blue bird with a black eyering, pale blue lower beak, darker upper beak, a bright blue back, …" |
| BLIP, unconditional | "a blue bird perched on a branch of a tree" |
| BLIP, prompted | "this bird has a blue color" |

The most frequent BLIP captions:
- Unconditional: "a bird sitting on a branch" (724 times) and "a small bird perched on a branch" (325).
- Prompted: "this bird has a yellow breast" (537) and "this bird has a very long beak" (381).

## 4. Why the scores differ

1. **Style and domain mismatch, not blindness.**
   - BLIP was trained on COCO, whose captions describe the *scene*: "a bird sitting on a branch".
   - CUB captions describe *plumage attributes*: colours of the crown, wingbars, breast and bill.
   - The unconditional BLIP captions are mostly correct but use the wrong vocabulary for these references. CIDEr-D weights informative, rare n-grams such as "white wingbars", and BLIP never produces them, which is why it scores 0.02.
   - Adding only the prompt "this bird has" multiplies BLIP's CIDEr-D by 8.5 (0.022 → 0.185) and its BLEU-4 by 6.5. Its grounding gap rises from 0.02 to 0.13.
   - So BLIP does see the bird. Its captions match the right image clearly better than a shuffled one. Most of the gap is the caption style it was trained on.

2. **Length (brevity penalty).**
   - BLIP's captions average about 7 tokens. The CUB references average 15 tokens, and our models produce 13–14.
   - Corpus BLEU multiplies every BLEU-n by a brevity penalty: 0.60 for unconditional BLIP and 0.53 for prompted BLIP. Our captions are close to the reference length, so their penalty is small.
   - This alone roughly halves BLIP's BLEU. It is also why BLIP-prompted's ROUGE-L (0.53), which has no length penalty, is much closer to ours than its BLEU is.

3. **In-domain training vs. scale.**
   - BLIP has 224 M parameters and saw 129 M image–text pairs, so it is far larger and more general than our models: a frozen ResNet18 plus a small decoder, trained on about 48 k CUB captions.
   - Our models win because they were trained on exactly this distribution: the same species, the same annotators' phrasing, and a 1,148-word CUB vocabulary.
   - This is the expected result for zero-shot vs. in-domain evaluation with n-gram metrics. It does **not** show that our models understand images better than BLIP.

4. **Our models' weaknesses show up in the diversity table.**
   - Our models use only 51–84 different words and repeat captions often. Show-and-Tell produces only 401 distinct captions for 5,794 images.
   - BLIP uses 3–6× more words.
   - N-gram metrics reward safe, frequent CUB phrases, so they favour our models here. A human judging specificity might rank the models differently.

## 5. Limitations

- BLIP was run zero-shot. Fine-tuning it on CUB captions would very likely beat all three of our models. It was not done, because the benchmark is meant to compare against the released model as published.
- Our numbers are taken from the team's evaluation JSONs, not re-generated in the same process as BLIP. The split, reference captions, metric code and decoding are identical, so the comparison is valid, but it relies on those files.
- N-gram metrics (BLEU, ROUGE-L, CIDEr-D) measure overlap with CUB's annotation style. They do not directly measure whether a caption is correct.
- One prompt was tested, chosen from the dominant CUB phrasing, not tuned on the test set. Other prompts could score differently.

## 6. Reproducing

On a CPU, the full run takes about 80 minutes. On a Kaggle/Colab GPU it takes a few minutes; use `Notebooks/Experiments/phase2_benchmarks_gpu.ipynb`. A GPU changes only the speed: the models are fixed, decoding is greedy and computation is float32, so the results are the same up to floating-point rounding.

```bash
pip install transformers            # BLIP is downloaded from the Hugging Face Hub on first use (~1 GB)
python -m src.captioning.benchmark --device auto              # full test split, both BLIP variants
python -m src.captioning.benchmark --num-images 64            # quick check only (CIDEr not comparable)
```

Outputs are written to `outputs/captioning/benchmark/`: one `.jsonl` of captions per variant and `benchmark_results.json`. An interrupted run resumes from the `.jsonl` files.
