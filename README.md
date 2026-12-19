# From Pixels to Language

One bird photo, three tasks: name the species, colorize it from grayscale, and describe it in a sentence.

CSE 485 / CSE 488 Deep Learning project, Ain Shams University.

| I want to | Go to |
|---|---|
| Run the demo | [Setup](#3-setup), [Checkpoints](#4-checkpoints), [Quick start](#5-quick-start) |
| Train or evaluate a model | [CLI reference](#6-cli-reference) |
| See the results | [Results](#7-results) |

## 1. Project overview

A ResNet18 is fine-tuned to classify 200 bird species. Its backbone then becomes the **shared visual
encoder** for the other two tasks: a U-Net-style decoder colorizes grayscale photos, and three
interchangeable language decoders write captions.

```mermaid
flowchart LR
    IMG[Bird photo<br/>224 x 224] --> ENC[Shared ResNet18 encoder<br/>fine-tuned on CUB]
    ENC -->|pooled features| CLS[Linear classifier]
    ENC -->|multi-scale features| COL[U-Net-style decoder]
    ENC -->|pooled or 7x7 features, frozen| CAP[Caption decoder:<br/>Show-Tell, Attention or Transformer]
    CLS --> O1[Top-5 species]
    COL --> O2[Colorized image]
    CAP --> O3[Caption]
```

For colorization the input is the grayscale version of the photo, and the encoder is fine-tuned further.
For captioning the encoder stays frozen.

**Dataset:** CUB-200-2011 with captions, from Hugging Face (`Multimodal-Fatima/CUB_train` and `CUB_test`).
It downloads automatically the first time a command needs it.

| Split | Images | Use |
|---|---:|---|
| Train | 4,795 | Training |
| Validation | 1,198 | Model and setting selection |
| Test | 5,794 | Final scores |

The 5,994 official training images are split 80/20 by species (seed 42) in `outputs/eda/split_indices.json`;
one exact duplicate is left out. There are 200 species and 10 captions per image.

## 2. Repository structure

```text
app.py                  Streamlit GUI
configs/                YAML settings for every experiment
docs/Milestone_1/       Classification: contracts, architecture, transfer-learning results
docs/Milestone_2/       Colorization and captioning: design, data contracts, results
Notebooks/Experiments/  Colab notebooks used for the real training runs
outputs/eda/            EDA plots and the train/validation split
outputs/cnn_v3/         Results of the CNN trained from scratch
report/                 LaTeX source of the final report
src/cli.py              Command-line entry point for everything below
src/data/               Shared dataset, transforms and loaders; EDA notebook
src/transfer_learning/  ResNet18 feature extraction and fine-tuning
src/training/           Training script of the CNN from scratch
src/models/             Shared visual encoder, model registry, scratch CNN
src/colorization/       Colorization data, model, training, PSNR/MAE
src/captioning/         Vocabulary, data, three decoders, training, metrics
src/tuning/             Grid search and random search
src/tracking/           MLflow logging
src/visualization/      Grad-CAM
src/demo/               Pipeline that runs all models on one image
tests/                  Unit and CLI tests
```

## 3. Setup

Python 3.10 or newer. Run every command from the repository root.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install streamlit      # optional: only for the GUI
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install streamlit      # optional: only for the GUI
```

**Google Colab** (use a GPU runtime for training)

```bash
!git clone https://github.com/OmarAbouraia/From-Pixels-to-Language.git
%cd From-Pixels-to-Language
!pip install -q -r requirements.txt
```

## 4. Checkpoints

Trained checkpoints are **not in Git**. They are in the
[team Drive folder](https://drive.google.com/drive/folders/1fEdPBCe4d1G1iotcUyqYxE3Fdera2z0G).

> **Download only the 6 files below, not the whole folder (several GB).**

The first two rows are the same file saved under two names, so there are five downloads.

| Save as | Drive file |
|---|---|
| `checkpoints/finetuning_best_model.pth` | `Transfer-Learning/Fine-Tuning/finetuning_best_model.pth` |
| `checkpoints/classification_resnet18_finetune_best.pth` | `Transfer-Learning/Fine-Tuning/finetuning_best_model.pth` (same file) |
| `checkpoints/colorization_finetune_best.pth` | `colorization/finetune/best_model.pth` |
| `checkpoints/captioning/show_tell_v2_best.pt` | `captioning_runs/captioning_show_tell_v2/best.pt` |
| `checkpoints/captioning/attention_v2_best.pt` | `captioning_runs/captioning_attention_v2/best.pt` |
| `checkpoints/captioning/transformer_v2_best.pt` | `captioning_runs/captioning_transformer_v2/best.pt` |

Three of the files are all called `best.pt`, so keep them in their Drive folders. Set `$drive` to the place
where you recreated that folder layout, then paste:

```powershell
$drive = "$HOME\Downloads\From-Pixels-to-Language (Trained Models)"   # edit this

New-Item -ItemType Directory -Force checkpoints\captioning | Out-Null
Copy-Item "$drive\Transfer-Learning\Fine-Tuning\finetuning_best_model.pth"    checkpoints\finetuning_best_model.pth
Copy-Item "$drive\Transfer-Learning\Fine-Tuning\finetuning_best_model.pth"    checkpoints\classification_resnet18_finetune_best.pth
Copy-Item "$drive\colorization\finetune\best_model.pth"                       checkpoints\colorization_finetune_best.pth
Copy-Item "$drive\captioning_runs\captioning_show_tell_v2\best.pt"            checkpoints\captioning\show_tell_v2_best.pt
Copy-Item "$drive\captioning_runs\captioning_attention_v2\best.pt"            checkpoints\captioning\attention_v2_best.pt
Copy-Item "$drive\captioning_runs\captioning_transformer_v2\best.pt"          checkpoints\captioning\transformer_v2_best.pt
```

Check the encoder. The caption models refuse to load with any other encoder file:

```powershell
(Get-FileHash checkpoints\finetuning_best_model.pth -Algorithm SHA256).Hash
# 946CEC0EDFDA47A7FA4BCF8DF0533D2A4DDB693C26367C279E4F172323948250
```

On Linux: `sha256sum checkpoints/finetuning_best_model.pth` (same value, in lowercase).

## 5. Quick start

**Sample images.** Put any bird photos in `demo_images/` (ignored by Git), or export one from the test set:

```bash
python -c "from pathlib import Path; from datasets import load_dataset; Path('demo_images').mkdir(exist_ok=True); load_dataset('Multimodal-Fatima/CUB_test', split='test')[912]['image'].convert('RGB').save('demo_images/bird912.jpg')"
```

### Unified demo (command line)

```bash
# One image
python -m src.cli demo --image demo_images/bird912.jpg --no-show

# Several images
python -m src.cli demo --images demo_images/bird912.jpg demo_images/bird5238.jpg --no-show
```

The models load once, then every image is processed. The terminal prints the top species and three captions
per image, and `outputs/demo/` receives:

| File | Content |
|---|---|
| `demo_results.png` | One row per image: original, colorized, top-5 chart, three captions |
| `colorized/<n>_<name>_colorized.png` | Colorized image, 224 × 224 |

| Option | Meaning |
|---|---|
| `--output-dir DIR` | Where to save (default `outputs/demo`) |
| `--beam-size 1` | Greedy captions, the setting behind the scores in section 7. The default, 3, gives more generic captions |
| `--top-k N` | Number of species in the chart (default 5) |
| `--device cpu` | `auto` (default), `cpu` or `cuda` |
| `--class-names FILE` | JSON list of the 200 species names, to work without internet |
| no `--no-show` | Also opens the figure in a window |

### GUI

```bash
python -m streamlit run app.py
```

Upload a JPG or PNG and click **Run Analysis**. The page shows the top species with a top-5 chart, the
original next to the colorized image, and the three captions with the Transformer highlighted. It needs the
same six checkpoints. The models load on the first run only.

## 6. CLI reference

`python -m src.cli <command> --help` lists every option.

| Task | `train` | `predict` | `evaluate` | Other |
|---|---|---|---|---|
| Classification | yes | yes | yes (validation) | `tune`, `gradcam`, `track` |
| Colorization | yes | yes | through `train --test-only` | |
| Captioning | yes | yes | yes (validation or test) | |

Train on a GPU; a CPU is far too slow for full runs.

### Classification

```bash
# Train: full fine-tuning (best model), or only the last layer
python -m src.cli train --task classification --config configs/classification_fine_tuning.yaml
python -m src.cli train --task classification --config configs/classification_feature_extraction.yaml

# Predict
python -m src.cli predict --task classification --checkpoint checkpoints/classification_resnet18_finetune_best.pth --image demo_images/bird912.jpg --top-k 5

# Evaluate on the validation split; saves metrics, confusion matrix and predictions
python -m src.cli evaluate --task classification --checkpoint checkpoints/classification_resnet18_finetune_best.pth --output-dir outputs/evaluation

# Grid search and random search over learning rate and weight decay
python -m src.cli tune --config configs/tuning_fine_tuning.yaml --method both

# Grad-CAM on correct and wrong validation predictions
python -m src.cli gradcam --checkpoint checkpoints/classification_resnet18_finetune_best.pth --output-dir outputs/gradcam

# Log finished runs to MLflow and export a summary
python -m src.cli track --runs-dir outputs/transfer_learning --tracking-dir outputs/mlflow --export
```

The CNN trained from scratch has its own script: `python -m src.training.train_v3 --help`.

### Colorization

```bash
# Train with a frozen encoder, or fine-tune it (best model). --resume continues a stopped run.
python -m src.cli train --task colorization --config configs/colorization.yaml --mode frozen
python -m src.cli train --task colorization --config configs/colorization.yaml --mode finetune

# Colorize one image (it is converted to grayscale first)
python -m src.cli predict --task colorization --checkpoint checkpoints/colorization_finetune_best.pth --image demo_images/bird912.jpg --output outputs/colorization/bird912.png

# Evaluate on the test split: PSNR and MAE, no training
python -m src.cli train --task colorization --config configs/colorization.yaml --mode finetune --test-only
```

There is no `evaluate --task colorization`. `--test-only` scores the run in `outputs/colorization/finetune/`,
so it needs `best_model.pth` there.

### Captioning

```bash
# Train one of the three decoders. --resume continues a stopped run.
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder show_tell
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder attention
python -m src.cli train --task caption --config configs/captioning_train.yaml --decoder transformer

# Caption one image
python -m src.cli predict --task caption --checkpoint checkpoints/captioning/show_tell_v2_best.pt --image demo_images/bird912.jpg --beam-size 1

# Evaluate with greedy decoding, the setting reported in section 7
python -m src.cli evaluate --task caption --checkpoint checkpoints/captioning/show_tell_v2_best.pt --split test --beam-size 1 --output-dir outputs/captioning/evaluation

# Choose the decoding on validation, then score the test split once
python -m src.cli evaluate --task caption --checkpoint checkpoints/captioning/show_tell_v2_best.pt --select-decoding --output-dir outputs/captioning/evaluation
```

Training writes to `outputs/captioning/runs/captioning_<decoder>_v2/` and never overwrites an existing run.

## 7. Results

### Classification

| Model | Split | Accuracy | Top-5 | Macro F1 |
|---|---|---:|---:|---:|
| Residual CNN from scratch (90 epochs) | validation | 48.83% | – | – |
| ResNet18, feature extraction | validation | 54.76% | 84.81% | 53.92% |
| **ResNet18, fine-tuning** | validation | **67.70%** | **90.90%** | **67.48%** |
| Residual CNN from scratch (90 epochs) | test | 50.64% | – | 50.52% |
| **ResNet18, fine-tuning** | test | **69.09%** | **90.56%** | – |

Compare rows only within the same split. "Test" is the official CUB test split (5,794 images); the fine-tuned
ResNet18 was measured on it with the published checkpoint. Other sources: `docs/Milestone_1/transfer_learning_handoff.md`,
`outputs/cnn_v3/`.

With an equal budget (6 trials of 5 epochs each), grid search reached 60.60% macro F1 and random search
60.54%. Both chose a learning rate near 1e-4. Weight decay did not improve the 10-epoch model.

### Colorization

| Model | Val PSNR (dB) | Val MAE | Test PSNR (dB) | Test MAE |
|---|---:|---:|---:|---:|
| Baseline: grayscale copied to RGB | 23.19 | 0.0582 | 23.12 | 0.0580 |
| Frozen encoder | 24.44 | 0.0469 | – | – |
| **Fine-tuned encoder** | **24.57** | **0.0463** | **24.40** | **0.0469** |

Source: `docs/Milestone_2/colorization_model.md`.

### Captioning

Test split (5,794 images), greedy decoding, 10 references per image:

| Metric | Show-Tell | Attention | Transformer |
|---|---:|---:|---:|
| BLEU-1 | **0.904** | 0.893 | 0.886 |
| BLEU-4 | **0.525** | 0.481 | 0.490 |
| ROUGE-L | **0.625** | 0.598 | 0.607 |
| CIDEr-D | **0.503** | 0.415 | 0.433 |
| Grounding gap | **0.299** | 0.256 | 0.284 |
| Distinct captions | 401 | 717 | **1,215** |
| Vocabulary used (words) | 51 | 62 | **84** |
| Novelty | 67.9% | **82.8%** | 65.4% |

*Grounding gap:* CIDEr-D with the right references minus CIDEr-D with another image's references. Zero means
the caption ignores the image.

Baselines on the validation split (1,198 images, 9 references). They show how the metrics behave; they are not
directly comparable with the test table above:

| Baseline | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Distinct captions |
|---|---:|---:|---:|---:|---:|
| Human caption of the same image | 0.733 | 0.232 | 0.462 | 0.228 | 1,197 |
| Constant caption: "this bird has a white belly and black wings" | 0.773 | 0.434 | 0.566 | 0.147 | 1 |
| Most frequent training caption, repeated for every image | 0.870 | 0.568 | 0.697 | 0.418 | 1 |

Sources: `docs/Milestone_2/README_TRANSFORMER_BRANCH.md`, `docs/Milestone_2/captioning_data_contract.md`.

## 8. Model choice

| Task | Final model | Why |
|---|---|---|
| Classification | ResNet18, fine-tuning | Lowest validation loss and best validation scores |
| Colorization | Fine-tuned encoder | Highest validation PSNR |
| Captioning | Show-and-Tell | Best BLEU, ROUGE-L, CIDEr-D and grounding gap |

**Captioning.** Show-and-Tell is the final model. Selected by validation CIDEr-D among models meeting the diversity
floor; by validation loss alone the Transformer would be chosen, and the demo shows it as default because it is
the most diverse.

* The floor is at least 10% distinct captions on validation. It was first written for choosing the decoding.
* Validation CIDEr-D: 0.503 for Show-and-Tell, 0.429 for the Transformer, 0.414 for Attention.
* The demo always shows all three captions side by side.

## 9. Key findings

* **Word-overlap metrics can be fooled on CUB.** The captions follow a few templates, so one sentence repeated
  for every image beats real human captions on BLEU, ROUGE-L and CIDEr-D. That is why every score is reported
  with diversity and the grounding gap.
* **Round 1 of captioning collapsed to a template.** Selecting by validation CIDEr-D picked epochs with only
  37 (Attention) and 57 (Show-Tell) distinct captions over 1,198 images, and beam search cut that to 6 and 19.
* **Round 2 fixed the selection.** Checkpoints are chosen by validation loss, and the decoding must keep at
  least 10% distinct captions. Distinct validation captions rose to 325 (Attention) and 221 (Show-Tell), still
  far below the 1,197 of humans.
* **Transfer learning beat training from scratch** on the test split: 69.09% against 50.64%, with 10 epochs
  instead of 90.

## 10. Tests

```bash
python -m pytest tests -q
```

The suite has 334 tests. On a CPU laptop with Streamlit but without MLflow: **331 passed, 1 skipped, 2 failed**.

| Package missing | Effect |
|---|---|
| `mlflow` (in `requirements.txt`) | The two run-logging tests in `tests/test_tracking.py` fail, and one captioning test is skipped |
| `streamlit` (optional) | One test in `tests/test_app.py` is skipped |

The tests use random weights and small fake data, so they need no checkpoint, dataset or GPU.

## 11. Limitations and future work

* The classifier knows only the 200 CUB species, and any image gets a bird species and a bird caption.
* Colors come out muted, especially bright plumage, because the L1 loss favors the average color.
  Colorized images are 224 × 224 and square.
* Captions are generic and far less varied than human ones, and they can name wrong colors or parts.
* The caption encoder is frozen and its attention grid is coarse (7 × 7).

Next steps: predict color in Lab space or add a perceptual loss; train captions with an objective that rewards
image-specific words; use a stronger encoder and a finer feature grid.

## 12. Team

| Name | ID | Main contribution |
|---|---|---|
| Mariam Tarek | 23P0214 | EDA, shared split and data pipeline; captioning data pipeline, vocabulary, evaluation metrics and baselines; Show-Tell and Attention decoders, training and inference; Streamlit GUI and CLI fixes |
| Mariam Ibrahim | 23P0123 | CNN trained from scratch (V3) and its evaluation; colorization data pipeline, PSNR/MAE evaluation and analysis |
| Hossam Osama | 23P0010 | Classification CLI and evaluation, Grad-CAM, grid and random search, MLflow tracking; colorization model and training |
| Omar Ahmed | 23P0100 | Project architecture; ResNet18 transfer learning; shared visual encoder; Transformer decoder; unified CLI and demo pipeline |

## 13. References

1. Wah et al., *The Caltech-UCSD Birds-200-2011 Dataset*, Caltech, 2011.
2. Reed et al., *Learning Deep Representations of Fine-Grained Visual Descriptions*, CVPR 2016 (the captions).
3. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
4. Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
5. Vinyals et al., *Show and Tell: A Neural Image Caption Generator*, CVPR 2015.
6. Xu et al., *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*, ICML 2015.
7. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
8. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, ICCV 2017.
9. Papineni et al., *BLEU: a Method for Automatic Evaluation of Machine Translation*, ACL 2002.
10. Lin, *ROUGE: A Package for Automatic Evaluation of Summaries*, ACL Workshop 2004.
11. Vedantam et al., *CIDEr: Consensus-based Image Description Evaluation*, CVPR 2015.
12. Bergstra and Bengio, *Random Search for Hyper-Parameter Optimization*, JMLR 2012.
13. Hendricks et al., *Generating Visual Explanations*, ECCV 2016.
