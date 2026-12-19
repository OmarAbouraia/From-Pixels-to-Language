# Milestone 2 — Colorization Benchmark

This document compares our final colorization model with **published open-source colorization models**. All models are scored on the same test images, against the same targets, with the same metric code.

- Code: `src/colorization/benchmark.py`
- Tests: `tests/test_colorization_benchmark.py`
- Raw results: `figures/colorization/benchmark_results.json`

Our model is the fine-tuned-encoder model, `outputs/colorization/finetune/best_model.pth` (epoch 12). Its design is in `colorization_model.md`, and its full-split results are in `colorization_data_contract.md` §6.

---

## 1. Models compared

| Method | Source | Training data | Output | Loss | Params |
|---|---|---|---|---|---:|
| **Ours (fine-tuned)** | This project | CUB train split, 4,795 images | RGB, sigmoid | L1 | 14.4 M |
| Zhang et al., ECCV 2016, *Colorful Image Colorization* | Official release, [richzhang/colorization](https://github.com/richzhang/colorization), BSD-2 | ImageNet, 1.3 M images | Lab *ab* (colour only) | Classification over 313 colour bins **with class rebalancing** | 32.2 M |
| Zhang et al., SIGGRAPH 2017, *Real-Time User-Guided Image Colorization with Learned Deep Priors* (automatic mode, no user hints) | Same official release | ImageNet, 1.3 M images | Lab *ab* | Smooth-L1 (Huber) regression, no rebalancing | 34.2 M |
| Grayscale → RGB (BT.601) | Trivial baseline | – | Input copied to 3 channels | – | 0 |
| Lab gray (true L, a = b = 0) | Trivial baseline, the "Predict gray" row of Zhang et al. 2017 | – | No colour | – | 0 |

We used the authors' official pretrained weights:
- `colorization_release_v2-9b330a0b.pth`
- `siggraph17-df00044c.pth`

Their SHA-256 prefixes are checked before loading, and they are loaded with `weights_only=True`.

## 2. Protocol: why the comparison is fair

| Aspect | Same for every model |
|---|---|
| Split | CUB-200-2011 official **test** split (`Multimodal-Fatima/CUB_test`). None of the models saw it in training. |
| Images | The same **1,000 test images**: a seeded random subset (seed 0) of the 5,794. Zhang et al. 2017 also report on 1,000 held-out images. |
| Target | Our loader's RGB target: 224 × 224, values in [0, 1]. |
| Metric | Our `evaluate.psnr` / `evaluate.mae`: computed per image, then averaged, with predictions clamped to [0, 1]. This is the same code used for all other colorization results in the project. |
| Statistics | Paired per-image differences, with 95% bootstrap confidence intervals (10,000 resamples). |

**Reference model pipeline.** We follow the authors' own demo code, `colorizers/util.py`:
1. Compute L from the 224 × 224 image.
2. Resize it to 256 × 256, the input size they trained with.
3. Predict *ab*, resize it back to 224 bilinearly, and recombine it with the full-resolution L.
4. Convert Lab → RGB.

Our Lab conversion uses the same constants as `skimage.color`, and the unit tests check it against skimage's reference values.

**The subset is representative.** Our model scores **24.46 dB** on the 1,000 images and **24.40 dB** on all 5,794. Its per-image scores on the subset match the earlier full-test run exactly. Scoring the two reference networks on all 5,794 images on CPU would take about 3 hours. The script does it with `--num-images 0`.

## 3. Results

1,000 CUB test images, 224 × 224. Higher PSNR is better, and lower MAE is better.

| Method | PSNR (dB) | MAE | Ours − method, PSNR (95% CI) | Images where ours has higher PSNR |
|---|---:|---:|---|---:|
| **Ours (fine-tuned)** | **24.46** | 0.0467 | – | – |
| Zhang et al. SIGGRAPH17 (automatic) | 24.13 | **0.0466** | **+0.33 dB** [+0.16, +0.50] | 54.1% |
| Zhang et al. ECCV16 | 22.13 | 0.0576 | **+2.33 dB** [+2.12, +2.55] | 74.2% |
| Grayscale → RGB (BT.601) | 22.97 | 0.0585 | +1.50 dB [+1.26, +1.72] | 70.0% |
| Lab gray (a = b = 0) | 22.61 | 0.0592 | +1.85 dB [+1.61, +2.08] | 72.6% |

**Summary.**
- Our model has the best PSNR. It beats SIGGRAPH17 by a small but statistically significant margin: the confidence interval does not include 0.
- On MAE, ours and SIGGRAPH17 are **tied**. The MAE difference is −0.0001, with a 95% CI of [−0.0010, +0.0009].
- ECCV16 scores **below both grayscale baselines**.

### Sanity check against the published numbers

The original paper reports these models on ImageNet. The numbers below are quoted from Zhang et al. 2017, Table 1: 1,000 held-out ILSVRC2012 validation images.

| Method | Published (ImageNet) PSNR | Relative to gray | Ours (CUB test) PSNR | Relative to gray |
|---|---:|---:|---:|---:|
| Predict gray / Lab gray | 22.82 | – | 22.61 | – |
| Zhang et al. 2016 (ECCV16) | 22.04 | −0.78 dB | 22.13 | −0.48 dB |
| SIGGRAPH17, automatic ("Ours (Local)") | 24.43 | +1.61 dB | 24.13 | +1.52 dB |

Our measurements reproduce the published pattern: ECCV16 is below gray, and SIGGRAPH17 is about 1.5 dB above it. This suggests that we ran their models correctly.

The absolute numbers are **not** directly comparable with the table above, because the dataset, resolution and PSNR implementation differ. The paper does not say whether its PSNR is averaged per image. That is why we re-ran the models on our split instead of copying their numbers.

## 4. Qualitative comparison

![Benchmark grid](figures/colorization/benchmark_grid.png)

Six test images spread evenly across the subset, so they cover different species. The numbers are per-image PSNR.

- **ECCV16** paints vivid colours: orange/brown birds, strong greens and blues. These are sometimes right (the merganser's orange head) but often wrong (a brown grosbeak, red-tinted water). It looks the most "colourful" but scores lowest.
- **SIGGRAPH17** and **ours** are conservative. Both colour backgrounds plausibly (water, foliage, ground) and keep plumage muted. SIGGRAPH17 is slightly more natural on some birds. Ours is more confident on CUB-typical backgrounds, for example the green foliage in row 5.
- **None** of the models recovers species-specific plumage, such as the yellow warbler or the merganser's orange bill, reliably from a single grayscale image.

## 5. Why the scores differ

1. **Loss function decides colourfulness vs. PSNR.**
   - ECCV16 deliberately **rebalances** its colour classes to produce saturated colours. The SIGGRAPH17 authors note that this leads to results that are "over-aggressively colorized".
   - When the guessed colour is wrong, a saturated guess costs much more squared error than a muted one, so ECCV16 falls even below the do-nothing gray baseline.
   - SIGGRAPH17 (smooth-L1) and ours (L1) are regression losses. They predict a "safe" colour close to the average, which is exactly what PSNR and MAE reward. This is why these two end up close to each other.
   - This is the known trade-off in colorization: PSNR favours conservative outputs over vivid but risky ones. A higher PSNR here does **not** mean the images look more realistic to people.

2. **Domain-specific training vs. scale.**
   - The Zhang models were trained on 1.3 M general ImageNet images, about 270× more data, with more than twice our parameters. They are evaluated here **zero-shot** on birds.
   - Our model was trained only on CUB, so it knows the typical bird-photo colour statistics: foliage, water, sky, brown/grey plumage.
   - This domain match is our advantage. It explains how a smaller model trained on 4,795 images can match or slightly beat a general model trained on ImageNet. It also means the comparison measures "a specialised model vs. general models on this dataset", not which architecture is better in general.

3. **Input representation (favours the reference models).**
   - The Zhang models receive the exact Lab lightness L and predict only the two colour channels. Their output lightness is therefore exact by construction.
   - Our model receives BT.601 luma and must reconstruct all three RGB channels, lightness included.
   - Despite this handicap, we match them on MAE and slightly beat them on PSNR.

4. **Resolution.** The Zhang models run at their native 256 × 256 on images upsampled from our 224 × 224 split, and their colour output is resized back to 224. Ours runs natively at 224. This affects only fine detail, where colour has little impact on PSNR.

5. **Two definitions of "gray".** The BT.601 baseline (22.97 dB) and the Lab-gray baseline (22.61 dB) differ by 0.36 dB, because they define "no colour" differently. We compare each model against both baselines. Ours beats both, and SIGGRAPH17 beats both.

## 6. Limitations

- The reference models are scored on 1,000 of the 5,794 test images, to keep CPU time under 30 minutes. Our model's subset mean (24.46) is within 0.06 dB of its full-split mean (24.40), and the confidence intervals above account for the sampling.
- The reference models were not fine-tuned on CUB. A fine-tuned SIGGRAPH17 would likely beat our model. We did not do this, because the benchmark is meant to compare against released models as they are published.
- PSNR and MAE do not measure perceived realism. A user study, or a perceptual metric such as LPIPS or a colourfulness score, would rank ECCV16 much higher.

## 7. Reproducing

```bash
# one-time setup (not committed: external_models/ is ignored locally)
git clone --depth 1 https://github.com/richzhang/colorization external_models/zhang_colorization
# download into external_models/weights/:
#   https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth
#   https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth
# our checkpoint: outputs/colorization/finetune/best_model.pth

python -m src.colorization.benchmark                   # 1,000-image subset, about 30 min on CPU
python -m src.colorization.benchmark --num-images 0    # all 5,794 test images, about 3 h on CPU
```

Outputs are written to `outputs/colorization/benchmark/`: `benchmark_results.json`, `benchmark_per_image.json` and `benchmark_grid.png`.
