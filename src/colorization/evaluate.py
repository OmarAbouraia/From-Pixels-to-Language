"""PSNR / MAE metrics and visual comparisons for image colorization.

All metrics work on RGB tensors in ``[0, 1]`` (the dataset target range).
Predictions are clamped to ``[0, 1]`` before scoring so that a model without
an output sigmoid is scored on the image it would actually display.

Metrics are computed **per image** and the dataset score is the mean over
images (not one MSE over all pixels of the split):

* ``MAE_i  = mean(|pred_i - target_i|)``                      lower is better
* ``PSNR_i = 10 * log10(max_val**2 / max(MSE_i, eps))``  dB,   higher is better

``eps`` caps PSNR for a perfect prediction (``eps=1e-10`` gives 100 dB), so a
single exact match cannot turn the mean into infinity.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

PSNR_EPS = 1e-10


def _check_pair(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate shapes and return ``[B, C, H, W]`` float tensors (pred clamped)."""
    if pred.shape != target.shape:
        raise ValueError(
            f"Prediction shape {list(pred.shape)} does not match target shape {list(target.shape)}."
        )
    if pred.ndim == 3:
        pred, target = pred.unsqueeze(0), target.unsqueeze(0)
    if pred.ndim != 4:
        raise ValueError(f"Expected [C, H, W] or [B, C, H, W], got {list(pred.shape)}.")
    return pred.float().clamp(0.0, 1.0), target.float()


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-image mean absolute error. Returns a ``[B]`` tensor."""
    pred, target = _check_pair(pred, target)
    return (pred - target).abs().flatten(1).mean(dim=1)


def psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    max_val: float = 1.0,
    eps: float = PSNR_EPS,
) -> torch.Tensor:
    """Per-image peak signal-to-noise ratio in dB. Returns a ``[B]`` tensor."""
    pred, target = _check_pair(pred, target)
    mse = (pred - target).pow(2).flatten(1).mean(dim=1)
    return 10.0 * torch.log10(max_val**2 / mse.clamp_min(eps))


@torch.no_grad()
def evaluate_colorization(
    model: Callable[[torch.Tensor], torch.Tensor],
    loader: Any,
    device: str | torch.device = "cpu",
    max_batches: int | None = None,
) -> dict[str, float]:
    """Score a colorization model on a DataLoader of colorization batches.

    The model is called as ``model(batch["grayscale"])`` and must return
    ``[B, 3, H, W]`` RGB matching ``batch["rgb"]``. If it is an
    ``nn.Module`` it is put in eval mode and its previous mode is restored.

    Returns:
        ``{"psnr": mean dB, "mae": mean, "num_images": n}`` averaged per image.
    """
    was_training = getattr(model, "training", None)
    if was_training is not None:
        model.eval()

    psnr_sum, mae_sum, count = 0.0, 0.0, 0
    try:
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            grayscale = batch["grayscale"].to(device)
            target = batch["rgb"].to(device)
            pred = model(grayscale)
            psnr_sum += psnr(pred, target).sum().item()
            mae_sum += mae(pred, target).sum().item()
            count += target.shape[0]
    finally:
        if was_training:
            model.train()

    if count == 0:
        raise ValueError("The loader produced no images to evaluate.")
    return {"psnr": psnr_sum / count, "mae": mae_sum / count, "num_images": count}


def save_comparison_grid(
    grayscale: torch.Tensor,
    prediction: torch.Tensor,
    rgb: torch.Tensor,
    path: str | Path,
    max_images: int = 8,
    title: str | None = None,
) -> Path:
    """Save a figure with one row per image: grayscale | predicted | original.

    Each row is labelled with that image's PSNR and MAE.

    Args:
        grayscale: ``[B, 1, H, W]`` model inputs.
        prediction: ``[B, 3, H, W]`` model outputs (clamped to ``[0, 1]``).
        rgb: ``[B, 3, H, W]`` ground-truth targets.
        path: Output image path; parent folders are created.
        max_images: Rows to draw at most.
        title: Optional figure title.

    Returns:
        The path written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if grayscale.ndim != 4 or grayscale.shape[1] != 1:
        raise ValueError(f"grayscale must be [B, 1, H, W], got {list(grayscale.shape)}.")
    if grayscale.shape[0] != rgb.shape[0] or grayscale.shape[-2:] != rgb.shape[-2:]:
        raise ValueError("grayscale and rgb must have the same batch size and spatial size.")

    prediction, rgb = _check_pair(prediction.detach().cpu(), rgb.detach().cpu())
    grayscale = grayscale.detach().cpu().float().clamp(0.0, 1.0)
    rows = min(max_images, rgb.shape[0])
    if rows == 0:
        raise ValueError("Nothing to draw: the batch is empty.")
    image_psnr, image_mae = psnr(prediction, rgb), mae(prediction, rgb)

    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows), squeeze=False)
    for row in range(rows):
        panels = (
            (grayscale[row, 0].numpy(), "Grayscale input", "gray"),
            (prediction[row].permute(1, 2, 0).numpy(),
             f"Predicted  (PSNR {image_psnr[row]:.2f} dB, MAE {image_mae[row]:.4f})", None),
            (rgb[row].permute(1, 2, 0).numpy(), "Original", None),
        )
        for col, (image, label, cmap) in enumerate(panels):
            axis = axes[row][col]
            axis.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
            axis.set_title(label, fontsize=8)
            axis.axis("off")
    if title:
        fig.suptitle(title)
        # Reserve ~0.5 inch at the top so the title does not cover the first row's labels.
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.5 / fig.get_figheight()))
    else:
        fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
