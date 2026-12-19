"""Benchmark our colorization model against published open-source models.

Fair comparison: every model is scored on the SAME images (our 5,794-image
CUB_test split, resized to 224x224 by our loader), against the SAME RGB target,
with the SAME metric code (``evaluate.psnr`` / ``evaluate.mae``, per image, then
averaged).

Reference models (official author release, BSD-2 licence):
    Zhang, Isola, Efros. "Colorful Image Colorization", ECCV 2016.
    Zhang, Zhu, Isola, Geng, Lin, Yu, Efros. "Real-Time User-Guided Image
    Colorization with Learned Deep Priors", SIGGRAPH 2017 (run automatically,
    i.e. with no user hints).
Both were trained on ImageNet (1.3M images) and predict only the Lab "ab"
colour channels from the Lab "L" channel. We follow their own demo pipeline:
L is taken from the image, resized to 256x256 for the network, the predicted
ab is resized back with bilinear interpolation and recombined with the
full-resolution L, then converted to RGB.

Setup (nothing here is committed; ``external_models/`` is ignored locally)::

    git clone --depth 1 https://github.com/richzhang/colorization external_models/zhang_colorization
    # weights from the authors' bucket, https://colorizers.s3.us-east-2.amazonaws.com/
    external_models/weights/colorization_release_v2-9b330a0b.pth
    external_models/weights/siggraph17-df00044c.pth

Run::

    python -m src.colorization.benchmark                     # full test split
    python -m src.colorization.benchmark --max-batches 2     # quick check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from src.colorization.dataset import create_colorization_loaders
from src.colorization.evaluate import mae, psnr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = PROJECT_ROOT / "external_models"
ZHANG_REPO = EXTERNAL_DIR / "zhang_colorization"
WEIGHTS = {
    "zhang_eccv16": EXTERNAL_DIR / "weights" / "colorization_release_v2-9b330a0b.pth",
    "zhang_siggraph17": EXTERNAL_DIR / "weights" / "siggraph17-df00044c.pth",
}
OUR_CHECKPOINT = PROJECT_ROOT / "outputs" / "colorization" / "finetune" / "best_model.pth"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "colorization" / "benchmark"
ZHANG_INPUT_SIZE = 256

# --- sRGB <-> CIE Lab (D65), same constants as skimage.color ------------------
_RGB_TO_XYZ = torch.tensor(
    [[0.412453, 0.357580, 0.180423],
     [0.212671, 0.715160, 0.072169],
     [0.019334, 0.119193, 0.950227]]
)
_XYZ_TO_RGB = torch.linalg.inv(_RGB_TO_XYZ)
_WHITE_D65 = torch.tensor([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """[B,3,H,W] sRGB in [0,1] -> [B,3,H,W] Lab (L in [0,100])."""
    lin = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = torch.einsum("ij,bjhw->bihw", _RGB_TO_XYZ.to(rgb), lin)
    xyz = xyz / _WHITE_D65.to(rgb).view(1, 3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    return torch.stack((116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)), dim=1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """[B,3,H,W] Lab -> [B,3,H,W] sRGB clipped to [0,1]."""
    fy = (lab[:, 0] + 16) / 116
    fx = lab[:, 1] / 500 + fy
    fz = (fy - lab[:, 2] / 200).clamp_min(0)
    f = torch.stack((fx, fy, fz), dim=1)
    xyz = torch.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787)
    xyz = xyz * _WHITE_D65.to(lab).view(1, 3, 1, 1)
    lin = torch.einsum("ij,bjhw->bihw", _XYZ_TO_RGB.to(lab), xyz)
    rgb = torch.where(lin > 0.0031308, 1.055 * lin.clamp_min(0) ** (1 / 2.4) - 0.055, 12.92 * lin)
    return rgb.clamp(0, 1)


# --- reference models ----------------------------------------------------------
def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def load_zhang_model(name: str) -> torch.nn.Module:
    """Build ECCV16 / SIGGRAPH17 from the official code with verified weights."""
    if not ZHANG_REPO.exists():
        raise FileNotFoundError(f"Clone the official repo into {ZHANG_REPO} (see module docstring).")
    # The official files import IPython.embed for debugging only; stub it.
    real_ipython = sys.modules.get("IPython")
    sys.modules["IPython"] = types.SimpleNamespace(embed=lambda *a, **k: None)
    # Register the package without running its __init__ (which imports skimage for
    # the demo utilities only); the two model files need just torch.
    if "colorizers" not in sys.modules:
        package = types.ModuleType("colorizers")
        package.__path__ = [str(ZHANG_REPO / "colorizers")]
        sys.modules["colorizers"] = package
    from colorizers.eccv16 import ECCVGenerator
    from colorizers.siggraph17 import SIGGRAPHGenerator

    # Undo the stub so other libraries (matplotlib) see the real IPython state.
    if real_ipython is None:
        sys.modules.pop("IPython", None)
    else:
        sys.modules["IPython"] = real_ipython

    weights = WEIGHTS[name]
    expected = weights.stem.split("-")[-1]  # torch.hub convention: sha256 prefix in the name
    actual = _sha256_prefix(weights)
    if actual != expected:
        raise ValueError(f"{weights.name}: sha256 prefix {actual} != {expected}")
    model = ECCVGenerator() if name == "zhang_eccv16" else SIGGRAPHGenerator()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


@torch.no_grad()
def zhang_colorize(model: torch.nn.Module, rgb: torch.Tensor) -> torch.Tensor:
    """Their demo pipeline, applied to our 224x224 images."""
    size = rgb.shape[-2:]
    rgb_rs = F.interpolate(rgb, size=(ZHANG_INPUT_SIZE,) * 2, mode="bicubic", align_corners=False).clamp(0, 1)
    l_rs = rgb_to_lab(rgb_rs)[:, :1]
    ab = model(l_rs)
    ab = F.interpolate(ab, size=size, mode="bilinear", align_corners=False)
    l_full = rgb_to_lab(rgb)[:, :1]
    return lab_to_rgb(torch.cat((l_full, ab), dim=1))


def lab_gray_baseline(rgb: torch.Tensor) -> torch.Tensor:
    """True L, a=b=0: the 'predict gray' row of Zhang et al. 2017, Table 1."""
    l_full = rgb_to_lab(rgb)[:, :1]
    return lab_to_rgb(torch.cat((l_full, torch.zeros_like(l_full).repeat(1, 2, 1, 1)), dim=1))


# --- main loop -----------------------------------------------------------------
def bootstrap_ci(diff: torch.Tensor, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of the mean of paired per-image differences."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(diff), (n_boot, len(diff)), generator=gen)
    means = diff[idx].mean(dim=1)
    return means.quantile(0.025).item(), means.quantile(0.975).item()


def run(max_batches: int | None, batch_size: int, out_dir: Path, num_images: int | None = 1000,
        seed: int = 0, grid_images: int = 6, device: str = "cpu") -> dict:
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                          else ("cpu" if device == "auto" else device))
    from torch.utils.data import DataLoader, Subset

    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, _, full_loader = create_colorization_loaders(batch_size=batch_size, include_test=True)
    test_set = full_loader.dataset
    if num_images is not None and num_images < len(test_set):
        # Seeded random subset of the test split (Zhang et al. 2017 also report on
        # 1,000 held-out images). Same images for every model.
        positions = sorted(torch.randperm(len(test_set), generator=torch.Generator().manual_seed(seed))
                           [:num_images].tolist())
        test_set = Subset(test_set, positions)
    else:
        positions = list(range(len(test_set)))
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    models, ckpt = build_models(device)
    scores = {name: {"psnr": [], "mae": []} for name in models}
    start = time.time()
    with torch.no_grad():
        for b, batch in enumerate(test_loader):
            if max_batches is not None and b >= max_batches:
                break
            gray, rgb = batch["grayscale"].to(device), batch["rgb"].to(device)
            preds = {name: fn(gray, rgb) for name, fn in models.items()}
            for name, pred in preds.items():
                scores[name]["psnr"] += psnr(pred, rgb).tolist()
                scores[name]["mae"] += mae(pred, rgb).tolist()
            done = len(scores["ours_finetuned"]["psnr"])
            print(f"batch {b + 1}: {done} images, {time.time() - start:.0f}s", flush=True)

    n = len(scores["ours_finetuned"]["psnr"])
    ours_psnr = torch.tensor(scores["ours_finetuned"]["psnr"])
    summary = {"num_images": n, "test_split_size": len(full_loader.dataset), "subset_seed": seed,
               "complete": max_batches is None,
               "image_size": list(rgb.shape[-2:]), "our_checkpoint_epoch": ckpt.get("epoch"), "models": {}}
    for name, s in scores.items():
        p, m = torch.tensor(s["psnr"]), torch.tensor(s["mae"])
        entry = {"psnr": p.mean().item(), "mae": m.mean().item(), "psnr_median": p.median().item()}
        if name != "ours_finetuned":
            diff = ours_psnr - p
            entry["ours_minus_this_psnr"] = diff.mean().item()
            entry["ours_minus_this_psnr_ci95"] = bootstrap_ci(diff)
            entry["ours_better_psnr_fraction"] = (diff > 0).float().mean().item()
        summary["models"][name] = entry
    (out_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "benchmark_per_image.json").write_text(
        json.dumps({"test_positions": positions[:n], "scores": scores}))
    # Grid: images spread evenly over the scored subset (the split is ordered by
    # species, so the first rows alone would all show one species).
    grid_positions = [positions[k * n // grid_images] for k in range(grid_images)]
    save_benchmark_grid(build_grid(full_loader.dataset, grid_positions, models, device),
                        out_dir / "benchmark_grid.png")
    return summary


def build_models(device: torch.device | str = "cpu") -> tuple[dict, dict]:
    """Every compared method as ``fn(grayscale, rgb) -> rgb prediction``.

    Only the Lab-based reference models read ``rgb``, and only its L channel
    (their own input convention), never its colour.
    """
    from src.colorization.model import load_colorization_model

    ours, ckpt = load_colorization_model(OUR_CHECKPOINT, device=device)
    eccv16 = load_zhang_model("zhang_eccv16").to(device)
    siggraph17 = load_zhang_model("zhang_siggraph17").to(device)
    models = {
        "ours_finetuned": lambda g, rgb: ours(g).clamp(0, 1),
        "zhang_eccv16": lambda g, rgb: zhang_colorize(eccv16, rgb),
        "zhang_siggraph17": lambda g, rgb: zhang_colorize(siggraph17, rgb),
        "gray_baseline_bt601": lambda g, rgb: g.repeat(1, 3, 1, 1),
        "gray_baseline_lab": lambda g, rgb: lab_gray_baseline(rgb),
    }
    return models, ckpt


@torch.no_grad()
def build_grid(dataset, positions: list[int], models: dict, device: torch.device | str = "cpu") -> dict:
    samples = [dataset[p] for p in positions]
    gray = torch.stack([s["grayscale"] for s in samples]).to(device)
    rgb = torch.stack([s["rgb"] for s in samples]).to(device)
    grid = {"gray": gray, "rgb": rgb, **{name: fn(gray, rgb) for name, fn in models.items()}}
    return {name: t.cpu() for name, t in grid.items()}


def save_benchmark_grid(grid: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = [("gray", "Input (grayscale)"), ("ours_finetuned", "Ours (fine-tuned)"),
               ("zhang_eccv16", "Zhang ECCV16"), ("zhang_siggraph17", "Zhang SIGGRAPH17"),
               ("rgb", "Original")]
    rows = grid["rgb"].shape[0]
    fig, axes = plt.subplots(rows, len(columns), figsize=(3 * len(columns), 3 * rows), squeeze=False)
    for r in range(rows):
        target = grid["rgb"][r:r + 1]
        for c, (key, label) in enumerate(columns):
            img = grid[key][r]
            ax = axes[r][c]
            ax.imshow(img.squeeze(0) if img.shape[0] == 1 else img.permute(1, 2, 0),
                      cmap="gray" if img.shape[0] == 1 else None, vmin=0, vmax=1)
            ax.axis("off")
            title = label if r == 0 else ""
            if key not in ("gray", "rgb"):
                title += f"\n{psnr(grid[key][r:r + 1], target).item():.1f} dB"
            ax.set_title(title, fontsize=9)
    fig.suptitle("CUB test: ours vs. published open-source colorizers (same images, same metric)")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-images", type=int, default=1000,
                        help="seeded random subset of the test split; 0 = all 5,794 images (~3 h on CPU)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or auto")
    args = parser.parse_args()
    summary = run(args.max_batches, args.batch_size, args.out_dir, args.num_images or None, args.seed,
                  device=args.device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
