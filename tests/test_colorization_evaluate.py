"""Tests for src/colorization/evaluate.py."""

import math

import pytest
import torch
from torch import nn

from src.colorization.dataset import rgb_to_grayscale
from src.colorization.evaluate import (
    PSNR_EPS,
    evaluate_colorization,
    mae,
    psnr,
    save_comparison_grid,
)


def test_mae_and_psnr_known_values():
    target = torch.full((2, 3, 4, 4), 0.5)
    pred = target.clone()
    pred[1] += 0.1  # error 0.1 everywhere: MAE 0.1, MSE 0.01, PSNR 20 dB

    assert torch.allclose(mae(pred, target), torch.tensor([0.0, 0.1]), atol=1e-6)
    scores = psnr(pred, target)
    assert scores[1].item() == pytest.approx(20.0, abs=1e-3)
    assert scores[0].item() == pytest.approx(10 * math.log10(1 / PSNR_EPS))


def test_metrics_are_per_image():
    target = torch.zeros(3, 3, 2, 2)
    pred = torch.stack([torch.full((3, 2, 2), v) for v in (0.1, 0.2, 0.4)])
    assert mae(pred, target).shape == (3,)
    assert psnr(pred, target).shape == (3,)
    assert torch.allclose(mae(pred, target), torch.tensor([0.1, 0.2, 0.4]))


def test_single_image_input_is_supported():
    target = torch.zeros(3, 4, 4)
    assert mae(target + 0.25, target).shape == (1,)


def test_predictions_are_clamped():
    target = torch.ones(1, 3, 2, 2)
    assert mae(torch.full((1, 3, 2, 2), 5.0), target).item() == pytest.approx(0.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mae(torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 4, 5))
    with pytest.raises(ValueError):
        psnr(torch.zeros(4, 4), torch.zeros(4, 4))


class GrayToRGB(nn.Module):
    """Predicts R = G = B = grayscale."""

    def forward(self, grayscale):
        return grayscale.repeat(1, 3, 1, 1)


def _loader(num_batches=3, batch_size=2, size=8):
    torch.manual_seed(0)
    batches = []
    for _ in range(num_batches):
        rgb = torch.rand(batch_size, 3, size, size)
        batches.append({"grayscale": rgb_to_grayscale(rgb), "rgb": rgb})
    return batches


def test_evaluate_colorization_averages_per_image_and_restores_mode():
    model = GrayToRGB().train()
    loader = _loader()
    result = evaluate_colorization(model, loader)

    all_rgb = torch.cat([b["rgb"] for b in loader])
    all_pred = torch.cat([b["grayscale"] for b in loader]).repeat(1, 3, 1, 1)
    assert result["num_images"] == 6
    assert result["mae"] == pytest.approx(mae(all_pred, all_rgb).mean().item(), rel=1e-5)
    assert result["psnr"] == pytest.approx(psnr(all_pred, all_rgb).mean().item(), rel=1e-5)
    assert model.training


def test_evaluate_colorization_respects_max_batches_and_plain_callables():
    result = evaluate_colorization(lambda g: g.repeat(1, 3, 1, 1), _loader(), max_batches=1)
    assert result["num_images"] == 2


def test_evaluate_colorization_empty_loader_raises():
    with pytest.raises(ValueError):
        evaluate_colorization(GrayToRGB(), [])


def test_save_comparison_grid_writes_png(tmp_path):
    batch = _loader(num_batches=1, batch_size=3)[0]
    pred = batch["grayscale"].repeat(1, 3, 1, 1)
    path = save_comparison_grid(
        batch["grayscale"], pred, batch["rgb"], tmp_path / "out" / "grid.png",
        max_images=2, title="test",
    )
    assert path.is_file() and path.stat().st_size > 0


def test_save_comparison_grid_rejects_bad_grayscale(tmp_path):
    rgb = torch.rand(2, 3, 4, 4)
    with pytest.raises(ValueError):
        save_comparison_grid(rgb, rgb, rgb, tmp_path / "grid.png")
