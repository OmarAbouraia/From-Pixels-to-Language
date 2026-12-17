"""Tests for the colorization model and training loop (no checkpoint, no download)."""

import json

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.colorization.dataset import rgb_to_grayscale
from src.colorization.evaluate import evaluate_colorization
from src.colorization.model import ColorizationModel, load_colorization_model
from src.colorization.train import (
    build_optimizer,
    load_colorization_config,
    run_colorization_experiment,
    evaluate_test,
)


class TinyPairs(Dataset):
    """Random colour images at 64 x 64 in the colorization batch format."""

    def __init__(self, n=6, size=64, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.rgb = torch.rand(n, 3, size, size, generator=generator)

    def __len__(self):
        return len(self.rgb)

    def __getitem__(self, index):
        rgb = self.rgb[index]
        return {"grayscale": rgb_to_grayscale(rgb), "rgb": rgb}


@pytest.fixture
def model():
    return ColorizationModel(checkpoint_path=None, freeze_encoder=True)


def test_output_shape_and_range(model):
    model.eval()
    gray = torch.rand(2, 1, 224, 224)
    with torch.no_grad():
        out = model(gray)
    assert out.shape == (2, 3, 224, 224)
    assert out.dtype == torch.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_other_input_size():
    model = ColorizationModel(checkpoint_path=None).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 1, 128, 128)).shape == (1, 3, 128, 128)


def test_plain_head_without_input_skip():
    model = ColorizationModel(checkpoint_path=None, input_skip=False).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 1, 224, 224)).shape == (1, 3, 224, 224)


def test_rejects_rgb_input(model):
    with pytest.raises(ValueError):
        model(torch.rand(1, 3, 224, 224))


def test_frozen_encoder_gets_no_gradient(model):
    model.train()
    assert model.encoder_frozen
    assert not model.encoder.backbone.training  # BatchNorm stays in eval mode
    model(torch.rand(2, 1, 64, 64)).mean().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert any(p.grad is not None for p in model.decoder.parameters())
    assert len(build_optimizer(model, load_colorization_config(None)).param_groups) == 1


def test_finetune_encoder_gets_gradient():
    model = ColorizationModel(checkpoint_path=None, freeze_encoder=False).train()
    assert not model.encoder_frozen
    model(torch.rand(2, 1, 64, 64)).mean().backward()
    assert any(p.grad is not None for p in model.encoder.parameters())
    groups = build_optimizer(model, load_colorization_config(None)).param_groups
    assert {g["name"]: g["lr"] for g in groups} == {"decoder": 1e-3, "encoder": 1e-4}


def test_works_with_evaluate_colorization(model):
    loader = DataLoader(TinyPairs(), batch_size=3)
    metrics = evaluate_colorization(model, loader)
    assert metrics["num_images"] == 6
    assert metrics["psnr"] > 0


def test_missing_encoder_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ColorizationModel(checkpoint_path=tmp_path / "missing.pth")


@pytest.mark.parametrize("mode", ["frozen", "finetune"])
def test_training_run_writes_outputs_and_reloads(tmp_path, mode):
    config = load_colorization_config(None)
    config.update({
        "mode": mode, "epochs": 2, "batch_size": 3, "num_workers": 0,
        "output_dir": str(tmp_path), "random_encoder": True, "device": "cpu",
        "num_grid_images": 2,
    })
    loader = DataLoader(TinyPairs(), batch_size=3)
    summary = run_colorization_experiment(config, loaders=(loader, loader))

    run_dir = tmp_path / mode
    for name in ("best_model.pth", "last_checkpoint.pth", "history.csv", "history.json",
                 "curves.png", "results.json", "grids/epoch_01.png", "grids/epoch_02.png"):
        assert (run_dir / name).is_file(), name
    assert summary["best_epoch"] in (1, 2)
    assert len(json.loads((run_dir / "history.json").read_text())) == 2

    reloaded, checkpoint = load_colorization_model(run_dir / "best_model.pth")
    assert checkpoint["epoch"] == summary["best_epoch"]
    metrics = evaluate_colorization(reloaded, loader)
    assert metrics["psnr"] == pytest.approx(summary["best_val_psnr"], abs=1e-4)

    test_metrics = evaluate_test(config, test_loader=loader)
    assert test_metrics["num_images"] == 6
    assert "test" in json.loads((run_dir / "results.json").read_text())


def test_resume_continues_from_last_epoch(tmp_path):
    config = load_colorization_config(None)
    config.update({"epochs": 1, "batch_size": 3, "num_workers": 0, "output_dir": str(tmp_path),
                   "random_encoder": True, "device": "cpu", "num_grid_images": 2})
    loader = DataLoader(TinyPairs(), batch_size=3)
    run_colorization_experiment(config, loaders=(loader, loader))
    config["epochs"] = 2
    run_colorization_experiment(config, loaders=(loader, loader), resume=True)
    history = json.loads((tmp_path / "frozen" / "history.json").read_text())
    assert [row["epoch"] for row in history] == [1, 2]
