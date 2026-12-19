# From-Pixels-to-Language

Deep Learning project: image classification, colorization, and captioning.

## 1. Project Overview

This project uses the CUB-200-2011 bird dataset for image classification, image colorization, and image captioning.

### Quick start

From the repository root, with Python 3.10 or newer:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.cli --help              # train, predict, evaluate, tune, track, gradcam, demo
python -m src.cli train --help        # options of one command
```

| I want to | Command | Section |
|---|---|---|
| Run everything on a bird photo | `python -m src.cli demo --image bird.jpg` (or the web GUI) | 15 |
| Train | `python -m src.cli train --task classification\|caption\|colorization --config ...` | 12, 13, 14 |
| Run one model on an image | `python -m src.cli predict --task classification\|caption\|colorization --checkpoint ... --image ...` | 12, 13, 14 |
| Evaluate | `python -m src.cli evaluate --task classification\|caption --checkpoint ...` (colorization: `train --test-only`) | 12, 13, 14 |

Trained checkpoints are **not** in Git: download them separately (section 15 lists the files).

Sections 2 to 11 document **Workstream A: Exploratory Data Analysis (EDA) and the shared data pipeline**.

## 2. Workstream A Scope

The EDA notebook inspects the Hugging Face dataset, class and image distributions, caption structure, duplicate images, and basic data integrity. The reusable Python data pipeline is in `src/data/`; it loads the training source, applies shared image preprocessing, and returns batches for the classification and later multimodal tasks.

The EDA results inform downstream work: the classes are close to balanced, original image sizes vary, the captions have a broad length range, and one exact duplicate pair needed to be kept out of separate train/validation splits.

## 3. Dataset Overview

The notebook loads these two Hugging Face dataset configurations:

| Source                                          | Use                     | Images |
| ----------------------------------------------- | ----------------------- | -----: |
| `Multimodal-Fatima/CUB_train` (`split="train"`) | Training and validation |  5,994 |
| `Multimodal-Fatima/CUB_test` (`split="test"`)   | Official test set       |  5,794 |

The notebook reports 200 bird species. Each record includes an image, a class label, a filename, and a `description` field containing ten human-written captions separated by line breaks. The reusable loader uses only `CUB_train`; it does not load the official test set. Keep the official test data for final evaluation rather than model selection.

## 4. EDA Findings

Findings below are from the saved outputs in `src/data/01_dataset_inspection.ipynb`:

| Area               | Finding                                                                                                                                                        | Why it matters                                                                                                              |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Class distribution | All 200 classes are represented. Training counts range from 29 to 30 images per class (mean 29.97). The official test counts range from 11 to 30 (mean 28.97). | The training set is nearly balanced, but test class counts vary; report class-aware metrics as well as overall accuracy.    |
| Image dimensions   | There are 839 unique original width-height pairs.                                                                                                              | A fixed model input size is needed; resizing every image to a square can change its aspect ratio.                           |
| Caption count      | Every training image has 10 captions, for 59,940 captions total.                                                                                               | The dataset provides multiple references per image for captioning.                                                          |
| Caption length     | Mean 15.25 words; minimum 1 word; maximum 65 words. The notebook lowercases text and counts word-like tokens for this statistic.                               | Caption batches may need padding/truncation when a captioning tokenizer is added; choose limits based on this distribution. |
| Caption vocabulary | Approximately 4,713 unique lowercased tokens under the notebook's word-counting rule.                                                                          | Vocabulary and tokenization choices should be made for the captioning model, not assumed by the image loader.               |

The short-caption inspection highlights `"this"` and `"the colorful bird"`. These may be low-information captions, but they are not automatically invalid and are not deleted by the data pipeline.

## 5. Data-Quality Checks

* **Image decoding:** all 5,994 training images were decoded; zero loading failures were recorded.
* **Empty captions:** all 59,940 training captions were checked; zero were empty after whitespace checks.
* **Exact duplicates:** the notebook hashes decoded RGB pixel bytes and found one exact duplicate pair, original dataset indices 1712 and 1731. Both have label 57, which the dataset maps to **Pigeon Guillemot**. The notebook image filenames also identify both as Pigeon Guillemots. The class name is not Olive-sided Flycatcher.
* **Duplicate handling:** index 1712 was removed from validation; index 1731 remains in training. This prevents the same image content appearing on both sides of the train/validation boundary. The duplicate check detects exact pixel matches, not visually similar near-duplicates.
* **Caption quality:** the notebook flags unusually short examples but does not detect or correct typos, and the loader does not clean or tokenize caption text.

## 6. Preprocessing and Augmentation

`src/data/dataset.py` and `src/data/transforms.py` implement these steps:

1. Convert each image to RGB so every example has three color channels.
2. During training only, randomly flip horizontally and rotate by up to 10 degrees. These modest augmentations add visual variation while retaining bird identity and label.
3. Resize images to 224 × 224 and convert them to PyTorch tensors with values in `[0, 1]`. Resizing to a fixed square shape gives the models a consistent input shape, but may distort the original aspect ratio.
4. Split `description` on line breaks into a list of captions. No caption cleaning, correction, or tokenization is performed in the loader.
5. Use deterministic RGB, resize, and tensor conversion for validation; random augmentation is not applied there.
6. Collate images and labels by stacking tensors, while preserving captions as nested lists (one list of strings per image).

`create_data_loaders()` defaults to a batch size of 32 and zero worker processes. The final batch may be smaller. No pixel normalization is applied; any model-specific normalization should be explicit and consistent with that model's requirements.

## 7. Train/Validation Split

The notebook creates a stratified 80/20 split from the 5,994-image training dataset with `random_state=42`, then removes duplicate index 1712 from validation. The checked-in `outputs/eda/split_indices.json` therefore contains:

* Training: 4,795 indices
* Validation: 1,198 indices
* Total included: 5,993 (one duplicate record excluded)
* Train/validation overlap: none
* Classes represented: all 200

The earlier 4,795/1,199 count was the split before removing the duplicate and is no longer the checked-in split. `src/data/data_loader.py` validates the split file's required keys, unique indices, no overlap, and index ranges before building loaders.

## 8. EDA Plots

The notebook contains code to save these plots under `outputs/eda/`:

| Plot                              | What it shows                                            |
| --------------------------------- | -------------------------------------------------------- |
| `train_class_distribution.png`    | Training image counts across the 200 classes.            |
| `sample_images_and_sizes.png`     | Example training images with their original dimensions.  |
| `sample_images_and_captions.png`  | Example images with a reference caption and class label. |
| `test_class_distribution.png`     | Official test image counts by class.                     |
| `duplicate_images.png`            | The duplicate pair, with indices, filenames, and labels. |
| `caption_length_distribution.png` | Caption word-count distribution.                         |
| `image_dimensions.png`            | Scatter plot of original image width versus height.      |
| `top_caption_words.png`           | The 20 most frequent lowercased caption words.           |

**Artifact status:** The eight EDA plot files and the final `split_indices.json` are stored in the repository's `outputs/eda/` directory.

## 9. Project Structure

```text
src/
└── data/
    ├── 01_dataset_inspection.ipynb  # EDA and exploratory plots
    ├── data_loader.py               # train/validation DataLoaders and split checks
    ├── dataset.py                   # RGB conversion and caption line splitting
    └── transforms.py                # train/validation image transforms

outputs/
└── eda/
    ├── caption_length_distribution.png
    ├── duplicate_images.png
    ├── image_dimensions.png
    ├── sample_images_and_captions.png
    ├── sample_images_and_sizes.png
    ├── split_indices.json
    ├── test_class_distribution.png
    ├── top_caption_words.png
    └── train_class_distribution.png

tests/
└── test_data_loader.py              # data-loader unit tests
```

## 10. Run the Notebook and Tests

Run commands from the repository root. Create and activate the environment, then install the listed project dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open `src/data/01_dataset_inspection.ipynb` in VS Code and select the project Python environment as its kernel. The notebook downloads the public Hugging Face datasets, so a network connection is required. `requirements.txt` includes the data, plotting, and ML packages used by the notebook, but not Jupyter itself; use the VS Code Jupyter extension or an environment with a Jupyter kernel available.

The notebook uses the repository root to locate the centralized `outputs/eda/` directory. The checked-in `split_indices.json` contains the final train/validation split, with duplicate index 1712 excluded from validation. Avoid rerunning split-generation cells unless you intentionally want to regenerate the split and have verified the resulting indices.

Run the unit tests from the repository root:

```powershell
python -m pytest tests -q
```

The data-loader tests (`tests/test_data_loader.py`) check the shared split and data-loader batch contract (image/label shapes and types, pixel range, caption lists, and final partial batch), and reject missing split keys, overlapping indices, and out-of-range indices. The tests mock the Hugging Face dataset; they do not rerun the full EDA audit or test augmentation behavior.

Use the reusable loader from Python:

```python
from src.data.data_loader import create_data_loaders

train_loader, val_loader = create_data_loaders(batch_size=32)
batch = next(iter(train_loader))

print(batch["image"].shape)       # [B, 3, 224, 224], float32, values in [0, 1]
print(batch["label"].shape)       # [B], torch.long
print(batch["captions"][0][0])    # first caption for the first image
```

## 11. Limitations and Notes

* Image quality was reviewed through image samples and decode checks; no objective blur, resolution-quality, or exposure metric is calculated.
* Exact duplicate hashing does not detect near-duplicates.
* The loader only splits captions on line breaks. Caption normalization, vocabulary construction, tokenization, and padding belong to the captioning pipeline.



## 12. Classification CLI, Inference and Grad-CAM (Workstream D)

All classification commands go through one entry point, `src/cli.py`.
Run them from the project root.

### Setup

```bash
pip install -r requirements.txt
```

Trained checkpoints are **not** in Git. Download `best_model.pth` from the shared
Google Drive folder (`Transfer-Learning/Fine-Tuning/` or `Feature-Extraction/`).

### Train

```bash
# Pretrained ResNet18, full fine-tuning (current best model)
python -m src.cli train --task classification --config configs/classification_fine_tuning.yaml

# Pretrained ResNet18, frozen backbone
python -m src.cli train --task classification --config configs/classification_feature_extraction.yaml

# Any config value can be overridden from the command line
python -m src.cli train --config configs/classification_fine_tuning.yaml --epochs 5 --weight-decay 0.001
```

`train` reuses the existing `src.transfer_learning.train.run_experiment`, so results
match the original pipeline. `configs/classification_scratch.yaml` is a template for
the scratch CNN and becomes runnable once that model is registered.

### Predict one image

```bash
python -m src.cli predict --task classification \
    --checkpoint path/to/Fine-Tuning/best_model.pth \
    --image path/to/bird.jpg --top-k 5
```

Prints the top-5 species with probabilities. Add `--json pred.json` to save them.
Species names come from the Hugging Face dataset metadata; pass
`--class-names names.json` to work offline.

### Evaluate a checkpoint

```bash
python -m src.cli evaluate --task classification \
    --checkpoint path/to/Hyperparameter-Tuning/WD-01/best_model.pth \
    --output-dir path/to/Hyperparameter-Tuning/WD-01
```

Computes, on the 1,198-image validation split: validation loss, accuracy, top-5
accuracy, and macro/weighted precision, recall and F1. It saves
`evaluation_metrics.json`, `confusion_matrix.csv` (rows = true class) and
`validation_predictions.csv` (one row per image), the same files as the earlier
experiments. Nothing is retrained.

### Hyperparameter tuning: Grid Search vs Random Search

```bash
python -m src.cli tune --task classification \
    --config configs/tuning_fine_tuning.yaml --method both
```

- Tunes **learning rate** and **weight decay** for fine-tuned ResNet18. Model, split,
  transforms, batch size, epochs and seed are fixed, so the comparison is fair.
- **Grid Search:** 3 learning rates x 2 weight decays = 6 trials.
- **Random Search:** the same budget (6 trials), sampled log-uniformly from
  `lr in [1e-5, 1e-3]` and `wd in [1e-6, 1e-2]`, with a fixed sampling seed.
- Each trial trains with the existing `run_experiment`, then evaluates its best
  checkpoint. Selection metric: **macro F1**.
- If Colab disconnects, run the same command again. Finished trials are skipped.
  `--method grid` and `--method random` can also be run in separate sessions.

Outputs in `output_dir`:

| File | Content |
|---|---|
| `grid_results.csv`, `random_results.csv` | one row per trial: lr, wd, metrics, training time |
| `comparison.csv` / `comparison.json` | per method: best macro F1 and its config, number of trials, total time, trials and time needed to reach the best |
| `tuning_comparison.png` | best-so-far score vs trials and vs time, plus the tried configurations |

### Grad-CAM

```bash
python -m src.cli gradcam --task classification \
    --checkpoint path/to/Fine-Tuning/best_model.pth \
    --output-dir outputs/gradcam/fine_tuning --num-correct 8 --num-incorrect 8
```

Runs the model on the original 1,198-image validation split and saves, under
`outputs/gradcam/...`:

- `correct/` – Grad-CAM for correctly classified images,
- `incorrect/` – Grad-CAM for the predicted class, plus a second figure for the
  true class (`*_cam-for-true.png`) to show why the model went wrong,
- `gradcam_summary.csv` – true and predicted species for every figure.

The target layer is the last convolutional block (`layer4[-1]` for ResNet18).

### Adding a new model (e.g. the scratch CNN)

Models are accessed only through `src/models/registry.py`. A model must take
`[B, 3, 224, 224]` and return raw logits `[B, 200]`. To plug one in:

```python
register_model("scratch_cnn", ModelSpec(
    builder=create_scratch_cnn,                     # (num_classes, mode, pretrained) -> nn.Module
    gradcam_layer=lambda m: m.<last_conv_block>,
    normalization="scratch",                         # uses src/data/transforms.py
))
```

Prediction, checkpoint loading and Grad-CAM then work without further changes.

### Tests

```bash
python -m pytest tests -v
```

The tests use random weights, fake data and a fake training function, so they run
offline on a CPU without checkpoints.

## 13. Milestone 2 — Captioning

Image-to-text generation on CUB-200-2011: the frozen Milestone 1 ResNet18 encoder
(`src/models/visual_encoder.py`) feeds a decoder that writes the caption one
token at a time. Code: `src/captioning/`. Data contract (batch format, vocabulary,
metrics, baselines): `docs/Milestone_2/captioning_data_contract.md`.

Three decoders are trained and compared:

| `--decoder` | Model | Encoder output used |
|---|---|---|
| `show_tell` | Show and Tell: the image initialises the LSTM state (baseline) | `pooled` `[B, 512]` |
| `attention` | Show, Attend and Tell: additive attention over 7×7 regions at every word | `layer4` → `[B, 49, 512]` |
| `transformer` | Transformer decoder with cross-attention over the same 7×7 regions (see `docs/Milestone_2/README_TRANSFORMER_BRANCH.md`) | `layer4` → `[B, 49, 512]` |

### Setup

```bash
pip install -r requirements.txt
```

The encoder checkpoint (~130 MB) is **not** in Git. Download it from the Google Drive
link in `docs/Milestone_2/milestone_2_team_setup_guide.md` and save it as
`checkpoints/finetuning_best_model.pth` (the path in `configs/milestone_2.yaml`):

```bash
pip install gdown   # preinstalled on Colab
gdown 1DZgXsHovLzdTBAbpgxAFTdhA7tBFCHrs -O checkpoints/finetuning_best_model.pth
```

Check its SHA-256. It must be
`946CEC0EDFDA47A7FA4BCF8DF0533D2A4DDB693C26367C279E4F172323948250`:

```bash
sha256sum checkpoints/finetuning_best_model.pth                          # macOS/Linux
Get-FileHash checkpoints/finetuning_best_model.pth -Algorithm SHA256     # Windows PowerShell
```

The trained decoders also record this hash and refuse to load with a different encoder.

### Vocabulary

`outputs/captioning/vocab.json` is tracked in Git (1,148 tokens, `min_freq=5`,
`max_len=40` including `<START>`/`<END>`, built from the training captions only).
The loaders rebuild it only if the file is missing. To inspect it:

```bash
python -c "from src.captioning import Vocabulary; v = Vocabulary.load('outputs/captioning/vocab.json'); print(len(v), v.itos[:12]); print(v.encode('A small red bird.'))"
# 1148 ('<PAD>', '<UNK>', '<START>', '<END>', 'a', 'and', 'bird', ',', '.', 'with', 'has', 'black')
# [2, 4, 18, 36, 6, 8, 3]
```

To rebuild it from the training captions and check that it matches the tracked file:

```bash
python - <<'EOF'
import json
from datasets import load_dataset
from src.captioning import Vocabulary
from src.captioning.dataset import build_vocabulary_from_train

train_indices = json.load(open("outputs/eda/split_indices.json"))["train_indices"]
vocab = build_vocabulary_from_train(load_dataset("Multimodal-Fatima/CUB_train", split="train"), train_indices)
print(len(vocab), vocab == Vocabulary.load("outputs/captioning/vocab.json"))   # 1148 True
EOF
```

### Train

Settings are in `configs/captioning_train.yaml` (data settings stay in
`configs/captioning.yaml`). Use a GPU: `Notebooks/Experiments/phase2_captioning_training_colab.ipynb`
runs everything below on Colab (or Kaggle) and saves the runs to Google Drive.

```bash
# Attention decoder (Show, Attend and Tell)
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder attention --output-dir outputs/captioning/runs

# Show and Tell baseline
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder show_tell --output-dir outputs/captioning/runs

# Transformer decoder (the default caption in the demo)
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder transformer --output-dir outputs/captioning/runs
```

Each run goes to `<output-dir>/captioning_<decoder>_v2/` (round 2; the round-1 runs in
`captioning_<decoder>/` are never touched): `best.pt` (lowest validation loss),
`best_cider.pt` (best validation CIDEr-D, for reference), `last.pt` (every epoch),
`history.json`, `curves.png`, `summary.json`, and an MLflow run in
`<output-dir>/mlflow/mlflow.db` (experiment `captioning`). Training stops early after
5 epochs without a lower validation loss (`selection_metric`, `min_delta` in the
config). An existing run is never overwritten.

**Resume** after a disconnect (same command plus `--resume`):

```bash
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder attention --output-dir outputs/captioning/runs --resume
```

`--epochs`, `--batch-size`, `--learning-rate` and `--seed` override the config as for
classification. The same commands are available as
`python -m src.captioning.train --config ... [--decoder ...] [--resume] [--max-epochs N] [--output-dir ...]`.

### Evaluate on val / test

```bash
python -m src.cli evaluate --task caption --checkpoint outputs/captioning/runs/captioning_attention_v2/best.pt --split val  --beam-size 3
python -m src.cli evaluate --task caption --checkpoint outputs/captioning/runs/captioning_attention_v2/best.pt --split test --beam-size 3
```

**Choose the decoding on validation, then evaluate test once** (round 2):

```bash
python -m src.cli evaluate --task caption --checkpoint outputs/captioning/runs/captioning_attention_v2/best.pt --select-decoding
```

This scores greedy, beam 3, and beam 3 with length penalty 0.7 on val. It keeps the best
CIDEr-D among the settings with at least 10% distinct captions (otherwise the most
diverse one), evaluates test with it, and writes `decoding_selection.json` next to the
checkpoint.

Both commands report BLEU-1..4, ROUGE-L, CIDEr-D, diversity (distinct captions, distinct-2,
vocabulary used, novelty) and the grounding gap. Next to the checkpoint it writes
`<split>_beam3_metrics.json` and `<split>_beam3_examples.json` (20 random captions with
their references). `--length-penalty 0.7` ranks finished beams by
`log p / length**0.7` instead of the raw `log p` (default `0`).

### Caption one image

```bash
python -m src.cli predict --task caption --checkpoint outputs/captioning/runs/captioning_attention_v2/best.pt --image path/to/bird.jpg --beam-size 3
```

### Tests

```bash
python -m pytest tests/test_captioning_vocabulary.py tests/test_captioning_dataset.py tests/test_captioning_evaluate.py tests/test_captioning_model.py tests/test_cli.py tests/test_cli_caption.py -q
```

They run offline on a CPU with random weights and tiny fake data, so no checkpoint or
dataset download is needed.

### Benchmark

`docs/Milestone_2/captioning_benchmark.md` compares our three models with the published open-source captioner BLIP base (Salesforce). The comparison uses the same 5,794 test images, the same references, the same metric code and greedy decoding. Ours win clearly on CIDEr-D: Show-and-Tell scores 0.503, BLIP prompted with "this bird has" 0.185 and BLIP unconditional 0.022. This is mostly because BLIP was never trained on CUB's attribute-style captions. Run it with `pip install transformers`, then `python -m src.captioning.benchmark --device auto`. Both benchmarks can also run on a Kaggle/Colab GPU with `Notebooks/Experiments/phase2_benchmarks_gpu.ipynb`.

## 14. Milestone 2 — Colorization

Grayscale-to-RGB with a U-Net-style decoder on the shared ResNet18 encoder. Code:
`src/colorization/`; design, settings and results: `docs/Milestone_2/colorization_model.md`.
Training needs `checkpoints/finetuning_best_model.pth` (see section 13, Setup).

```bash
# Train: frozen encoder, or fine-tuned encoder (the reported model). Add --resume to continue a run.
python -m src.cli train --task colorization --config configs/colorization.yaml --mode frozen
python -m src.cli train --task colorization --config configs/colorization.yaml --mode finetune

# Score an existing run on the test split (PSNR and MAE); nothing is trained
python -m src.cli train --task colorization --config configs/colorization.yaml --mode finetune --test-only

# Colorize one image (colour input is converted to grayscale first)
python -m src.cli predict --task colorization --checkpoint outputs/colorization/finetune/best_model.pth --image path/to/bird.jpg --output outputs/colorization/bird.png
```

Runs are saved in `outputs/colorization/<mode>/`. There is no `evaluate --task colorization`
command: use `train --test-only` as above.

**Benchmark.** `docs/Milestone_2/colorization_benchmark.md` compares the model with the published open-source colorizers of Zhang et al. (ECCV16 and SIGGRAPH17). All models are scored on the same CUB test images with the same PSNR/MAE code. On 1,000 test images ours scores 24.46 dB, SIGGRAPH17 24.13 dB and ECCV16 22.13 dB. Ours and SIGGRAPH17 tie on MAE. Run it with `python -m src.colorization.benchmark` (setup steps are in the doc).

## 15. Unified demo

Runs classification, colorization and all three captioning models on one or more images.

### Checkpoints

Checkpoints are **not** in Git. Get them from the team's shared Google Drive and save them
under these exact names (six files):

| File | Model |
|---|---|
| `checkpoints/classification_resnet18_finetune_best.pth` | Fine-tuned ResNet18 classifier |
| `checkpoints/colorization_finetune_best.pth` | Fine-tuned colorization model (`best_model.pth` of the `finetune` run) |
| `checkpoints/captioning/show_tell_v2_best.pt` | `best.pt` of `captioning_show_tell_v2` |
| `checkpoints/captioning/attention_v2_best.pt` | `best.pt` of `captioning_attention_v2` |
| `checkpoints/captioning/transformer_v2_best.pt` | `best.pt` of `captioning_transformer_v2` |
| `checkpoints/finetuning_best_model.pth` | Frozen encoder used by all three captioning models (download command and SHA-256 in section 13) |

If any file is missing, the demo lists all the missing ones before it loads anything.

### Run it

```bash
python -m src.cli demo --image path/to/bird.jpg --output-dir outputs/demo --no-show
python -m src.cli demo --images bird1.jpg bird2.jpg --output-dir outputs/demo --no-show
```

`--no-show` only saves the figure; without it a window also opens. Other options: `--top-k`
(default 5), `--beam-size` (default 3), `--device auto|cpu|cuda`, and
`--class-names names.json` (a JSON list of 200 names) to work offline.

The models are loaded once, then each image is processed. Output:

```text
outputs/demo/
├── demo_results.png                  # one row per image: original, colorized, top-k chart, three captions
└── colorized/
    ├── 1_bird1_colorized.png         # <position>_<image name>_colorized.png, 224 x 224
    └── 2_bird2_colorized.png
```

The terminal also prints the top species and the three captions for each image. The
Transformer caption is marked as the default.

### Web GUI (optional)

A small Streamlit page over the same pipeline: upload a bird image, click **Run Analysis**,
and see the top-5 species, original next to colorized, and the three captions. It needs the
same six checkpoints. Streamlit is needed only for this page, so it is not in
`requirements.txt`:

```bash
python -m pip install streamlit
python -m streamlit run app.py
```

### What to expect

| Task | Reported result | Source |
|---|---|---|
| Classification (validation) | 67.70% accuracy, 90.90% top-5 (Fine-Tuning run) | `docs/Milestone_1/transfer_learning_handoff.md` |
| Colorization (test) | PSNR 24.40 dB, MAE 0.0469 (grayscale baseline: 23.12 dB, 0.0580) | `docs/Milestone_2/colorization_model.md` |
| Captioning (test, greedy) | CIDEr-D: Show-Tell 0.503, Attention 0.415, Transformer 0.433 | `docs/Milestone_2/README_TRANSFORMER_BRANCH.md` |

### Limitations

* The models only know the 200 CUB bird species: any other image still gets a bird species and a bird caption.
* About one in three validation images gets the wrong top-1 species, so read the top-5 list.
* Images are resized to 224 × 224, so the colorized output is square and small. Colours are plausible guesses, not the true ones, and tend to be muted.
* Captions are generic and can name wrong colours or parts. The Transformer is the default because its captions are the most varied; Show and Tell has the best BLEU and CIDEr-D.
* Species names come from the Hugging Face dataset metadata. Without internet, a cache or `--class-names`, they appear as `class_<number>`.
* Training on a CPU is very slow. Use a GPU (the Colab notebooks are in `Notebooks/Experiments/`).
