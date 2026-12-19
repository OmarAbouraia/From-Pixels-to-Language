"""Tests for the benchmark helpers that do not need the external weights."""

import pytest
import torch

from src.colorization.benchmark import bootstrap_ci, lab_gray_baseline, lab_to_rgb, rgb_to_lab


def _pixel(r, g, b):
    return torch.tensor([r, g, b], dtype=torch.float64).view(1, 3, 1, 1)


@pytest.mark.parametrize(
    "rgb, lab",
    [
        # Reference values from skimage.color.rgb2lab (sRGB, D65).
        ((1.0, 1.0, 1.0), (100.0, 0.0, 0.0)),
        ((1.0, 0.0, 0.0), (53.2408, 80.0925, 67.2032)),
        ((0.0, 1.0, 0.0), (87.7347, -86.1827, 83.1793)),
        ((0.0, 0.0, 1.0), (32.2970, 79.1875, -107.8602)),
    ],
)
def test_rgb_to_lab_matches_reference(rgb, lab):
    out = rgb_to_lab(_pixel(*rgb)).flatten()
    assert torch.allclose(out, torch.tensor(lab, dtype=torch.float64), atol=0.01)


def test_lab_roundtrip():
    x = torch.rand(2, 3, 16, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert (lab_to_rgb(rgb_to_lab(x)) - x).abs().max() < 1e-4


def test_lab_gray_baseline_is_colorless_and_keeps_lightness():
    x = torch.rand(2, 3, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    out = lab_gray_baseline(x)
    assert (out[:, 0] - out[:, 1]).abs().max() < 1e-4
    assert (out[:, 1] - out[:, 2]).abs().max() < 1e-4
    assert torch.allclose(rgb_to_lab(out)[:, 0], rgb_to_lab(x)[:, 0], atol=1e-3)


def test_bootstrap_ci_contains_mean_and_is_ordered():
    diff = torch.randn(500, generator=torch.Generator().manual_seed(2)) + 1.0
    low, high = bootstrap_ci(diff, n_boot=2000)
    assert low < diff.mean().item() < high
    assert 0.0 < low < high < 2.0
