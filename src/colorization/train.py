"""Training and validation for the colorization model (owner: Hossam).

Run from the repository root::

    # Experiment A: frozen encoder, decoder only
    python -m src.colorization.train --mode frozen

    # Experiment B: fine-tune encoder + decoder
    python -m src.colorization.train --mode finetune

    # Score the best checkpoint of a run on the test split (final numbers only)
    python -m src.colorization.train --mode frozen --test-only

Defaults come from ``configs/colorization.yaml``; command-line flags override
them. Each run writes to ``outputs/colorization/<mode>/``:

* ``best_model.pth``      best epoch by validation PSNR (model + config)
* ``last_checkpoint.pth`` latest epoch (model + optimizer, for ``--resume``)
* ``history.csv`` / ``history.json``  per-epoch train loss and val PSNR/MAE
* ``grids/epoch_XX.png``  grayscale | predicted | original on a fixed val batch
* ``curves.png``          train loss and val PSNR vs the grayscale baseline
* ``results.json``        summary (best epoch, baseline, test metrics if run)

Validation runs every epoch through Mariam's ``evaluate_colorization``, so the
numbers here are the same metric definitions as the data contract.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.colorization.evaluate import evaluate_colorization, save_comparison_grid
from src.colorization.model import ColorizationModel, count_parameters, load_colorization_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "colorization.yaml"
SHARED_CONFIG_PATH = PROJECT_ROOT / "configs" / "milestone_2.yaml"

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "frozen",
    "epochs": 15,
    "batch_size": 32,
    "num_workers": 2,
    "seed": 42,
    "loss": "l1",
    "decoder_lr": 1e-3,
    "encoder_lr": 1e-4,
    "weight_decay": 0.0,
    "scheduler": "cosine",
    "amp": True,
    "model": {"decoder_channels": [256, 128, 64, 64], "final_channels": 32, "input_skip": True},
    "selection_metric": "psnr",
    "output_dir": "outputs/colorization",
    "num_grid_images": 8,
    "encoder_checkpoint": None,  # None -> configs/milestone_2.yaml encoder.checkpoint_path
    "max_train_batches": None,   # debugging: cap batches per epoch
    "max_val_batches": None,
}

MODES = ("frozen", "finetune")


# ---------------------------------------------------------------------------
# Config.
# ---------------------------------------------------------------------------


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_colorization_config(path: str | Path | None = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Defaults, updated with the YAML file (if it exists)."""
    import yaml

    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None and _resolve(path).is_file():
        with _resolve(path).open(encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        model_cfg = {**config["model"], **(data.pop("model", None) or {})}
        config.update(data)
        config["model"] = model_cfg
    return config


def default_encoder_checkpoint() -> str:
    import yaml

    with SHARED_CONFIG_PATH.open(encoding="utf-8") as file:
        return yaml.safe_load(file)["encoder"]["checkpoint_path"]


def validate_config(config: dict[str, Any]) -> None:
    if config["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {config['mode']!r}.")
    if config["loss"] not in ("l1", "mse"):
        raise ValueError(f"loss must be 'l1' or 'mse', got {config['loss']!r}.")
    if config["selection_metric"] not in ("psnr", "mae"):
        raise ValueError("selection_metric must be 'psnr' or 'mae'.")
    if config["scheduler"] not in ("cosine", "none"):
        raise ValueError("scheduler must be 'cosine' or 'none'.")
    if int(config["epochs"]) <= 0:
        raise ValueError("epochs must be positive.")


# ---------------------------------------------------------------------------
# Building blocks.
# ---------------------------------------------------------------------------


def build_model(config: dict[str, Any]) -> ColorizationModel:
    """Build the model. ``random_encoder: true`` skips the M1 checkpoint (tests only)."""
    if config.get("random_encoder"):
        checkpoint = None
    else:
        checkpoint = config.get("encoder_checkpoint") or default_encoder_checkpoint()
    return ColorizationModel(
        checkpoint_path=checkpoint,
        freeze_encoder=config["mode"] == "frozen",
        **config["model"],
    )


def build_criterion(name: str) -> nn.Module:
    return nn.L1Loss() if name == "l1" else nn.MSELoss()


def build_optimizer(model: ColorizationModel, config: dict[str, Any]) -> torch.optim.Optimizer:
    """Adam with separate LRs: decoder at ``decoder_lr``, encoder at ``encoder_lr``.

    In frozen mode the encoder has no trainable parameters and is left out.
    """
    groups = model.parameter_groups()
    param_groups = [{"params": groups["decoder"], "lr": float(config["decoder_lr"]), "name": "decoder"}]
    if groups["encoder"]:
        param_groups.append(
            {"params": groups["encoder"], "lr": float(config["encoder_lr"]), "name": "encoder"}
        )
    return torch.optim.Adam(param_groups, weight_decay=float(config["weight_decay"]))


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]):
    if config["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config["epochs"]))
    return None


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    max_batches: int | None = None,
) -> float:
    """One pass over ``loader``. Returns the mean training loss per image."""
    model.train()
    use_amp = scaler is not None and scaler.is_enabled()
    total_loss, total_images = 0.0, 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        grayscale = batch["grayscale"].to(device, non_blocking=True)
        target = batch["rgb"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model(grayscale)
        # Loss in float32: the sigmoid output is already in [0, 1].
        loss = criterion(pred.float(), target)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Non-finite training loss at batch {batch_index}.")
        total_loss += loss.item() * target.shape[0]
        total_images += target.shape[0]

    if total_images == 0:
        raise ValueError("The training loader produced no batches.")
    return total_loss / total_images


def grayscale_baseline(loader: Any, max_batches: int | None = None) -> dict[str, float]:
    """Score copying the grayscale input into all three channels (no colour)."""
    return evaluate_colorization(
        lambda gray: gray.repeat(1, 3, 1, 1), loader, device="cpu", max_batches=max_batches
    )


def _is_better(value: float, best: float | None, metric: str) -> bool:
    if best is None:
        return True
    return value > best if metric == "psnr" else value < best


def _save_curves(history: list[dict[str, Any]], baseline: dict[str, float], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, (ax_loss, ax_psnr) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax_loss.plot(epochs, [row["train_loss"] for row in history], marker="o", label="train loss")
    ax_loss.plot(epochs, [row["val_mae"] for row in history], marker="o", label="val MAE")
    ax_loss.axhline(baseline["mae"], color="gray", linestyle="--", label="grayscale baseline MAE")
    ax_loss.set_xlabel("epoch")
    ax_loss.legend(fontsize=8)
    ax_psnr.plot(epochs, [row["val_psnr"] for row in history], marker="o", label="val PSNR")
    ax_psnr.axhline(baseline["psnr"], color="gray", linestyle="--", label="grayscale baseline")
    ax_psnr.set_xlabel("epoch")
    ax_psnr.set_ylabel("dB")
    ax_psnr.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment.
# ---------------------------------------------------------------------------


def run_colorization_experiment(
    config: dict[str, Any],
    loaders: tuple[Any, Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train, validate every epoch, keep the best checkpoint by val PSNR (or MAE).

    Args:
        config: See ``configs/colorization.yaml``.
        loaders: Optional ``(train_loader, val_loader)``; built with
            ``create_colorization_loaders`` when ``None``.
        resume: Continue from ``last_checkpoint.pth`` in the run folder.

    Returns:
        The summary written to ``results.json``.
    """
    from src.utils import set_seed

    validate_config(config)
    set_seed(int(config["seed"]))
    device = torch.device(config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    mode = config["mode"]
    output_dir = _resolve(config["output_dir"]) / mode
    (output_dir / "grids").mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"COLORIZATION EXPERIMENT  mode={mode}  device={device}")
    print("=" * 60)
    if device.type == "cpu":
        print("WARNING: CUDA is unavailable. Training will be slow on CPU.")

    # 1. Data
    if loaders is None:
        from src.colorization.dataset import create_colorization_loaders

        train_loader, val_loader, _ = create_colorization_loaders(
            batch_size=int(config["batch_size"]),
            num_workers=int(config["num_workers"]),
            seed=int(config["seed"]),
            include_test=False,
            pin_memory=device.type == "cuda",
        )
    else:
        train_loader, val_loader = loaders
    print(f"Train images: {len(train_loader.dataset)} | Val images: {len(val_loader.dataset)}")

    # 2. Model, loss, optimizer
    model = build_model(config).to(device)
    criterion = build_criterion(config["loss"])
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(config["amp"]) and device.type == "cuda")
    print(
        f"Parameters: {count_parameters(model):,} total, "
        f"{count_parameters(model, trainable_only=True):,} trainable "
        f"(encoder frozen: {model.encoder_frozen})"
    )

    # 3. Fixed validation batch for comparison grids, and the no-colour baseline
    grid_batch = next(iter(val_loader))
    num_grid = int(config["num_grid_images"])
    grid_gray = grid_batch["grayscale"][:num_grid]
    grid_rgb = grid_batch["rgb"][:num_grid]
    baseline = grayscale_baseline(val_loader, config.get("max_val_batches"))
    print(f"Grayscale baseline (val): PSNR {baseline['psnr']:.2f} dB | MAE {baseline['mae']:.4f}")

    metric = config["selection_metric"]
    history: list[dict[str, Any]] = []
    best_value, best_epoch, start_epoch = None, None, 0
    last_path = output_dir / "last_checkpoint.pth"
    best_path = output_dir / "best_model.pth"

    if resume and last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and state.get("scheduler_state_dict"):
            scheduler.load_state_dict(state["scheduler_state_dict"])
        history = state["history"]
        best_value, best_epoch = state["best_value"], state["best_epoch"]
        start_epoch = state["epoch"]
        print(f"Resumed from epoch {start_epoch} (best {metric} {best_value} at epoch {best_epoch}).")

    model_config = model.config
    run_config = {k: v for k, v in config.items() if k != "model"}

    # 4. Epochs
    for epoch in range(start_epoch + 1, int(config["epochs"]) + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            max_batches=config.get("max_train_batches"),
        )
        val = evaluate_colorization(model, val_loader, device=device,
                                    max_batches=config.get("max_val_batches"))
        lrs = {group.get("name", str(i)): group["lr"] for i, group in enumerate(optimizer.param_groups)}
        if scheduler is not None:
            scheduler.step()
        elapsed = time.perf_counter() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_psnr": val["psnr"],
            "val_mae": val["mae"],
            "decoder_lr": lrs.get("decoder"),
            "encoder_lr": lrs.get("encoder"),
            "seconds": elapsed,
        }
        history.append(row)

        is_best = _is_better(val[metric], best_value, metric)
        if is_best:
            best_value, best_epoch = val[metric], epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "config": run_config,
                "val_metrics": val,
                "baseline": baseline,
            }, best_path)

        model.eval()
        with torch.no_grad():
            grid_pred = model(grid_gray.to(device)).cpu()
        model.train()
        save_comparison_grid(
            grid_gray, grid_pred, grid_rgb, output_dir / "grids" / f"epoch_{epoch:02d}.png",
            max_images=num_grid, title=f"{mode} - epoch {epoch}",
        )

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "model_config": model_config,
            "config": run_config,
            "history": history,
            "best_value": best_value,
            "best_epoch": best_epoch,
        }, last_path)

        print(
            f"Epoch {epoch:02d}/{config['epochs']} | train loss {train_loss:.4f} | "
            f"val PSNR {val['psnr']:.2f} dB | val MAE {val['mae']:.4f} | "
            f"{elapsed:.0f}s{'  <- best' if is_best else ''}"
        )

    # 5. Logs and summary
    _write_history(history, output_dir)
    _save_curves(history, baseline, output_dir / "curves.png")
    best_row = next(row for row in history if row["epoch"] == best_epoch)
    summary = {
        "mode": mode,
        "selection_metric": metric,
        "best_epoch": best_epoch,
        "best_val_psnr": best_row["val_psnr"],
        "best_val_mae": best_row["val_mae"],
        "baseline_val_psnr": baseline["psnr"],
        "baseline_val_mae": baseline["mae"],
        "beats_baseline": best_row["val_psnr"] > baseline["psnr"] and best_row["val_mae"] < baseline["mae"],
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "config": run_config,
        "model_config": model_config,
        "best_checkpoint": str(best_path),
    }
    _write_results(summary, output_dir)
    print(
        f"\nBest epoch {best_epoch}: val PSNR {summary['best_val_psnr']:.2f} dB "
        f"(baseline {baseline['psnr']:.2f}) | val MAE {summary['best_val_mae']:.4f} "
        f"(baseline {baseline['mae']:.4f})"
    )
    print(f"Saved to {output_dir}")
    return summary


def evaluate_test(
    config: dict[str, Any],
    test_loader: Any | None = None,
) -> dict[str, float]:
    """Score ``best_model.pth`` of a run on the test split and save a grid.

    Use only for the final reported numbers, never for model selection.
    """
    device = torch.device(config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = _resolve(config["output_dir"]) / config["mode"]
    model, checkpoint = load_colorization_model(output_dir / "best_model.pth", device=device)

    if test_loader is None:
        from src.colorization.dataset import create_colorization_loaders

        _, _, test_loader = create_colorization_loaders(
            batch_size=int(config["batch_size"]),
            num_workers=int(config["num_workers"]),
            include_test=True,
            pin_memory=device.type == "cuda",
        )
    metrics = evaluate_colorization(model, test_loader, device=device)
    baseline = grayscale_baseline(test_loader)
    print(
        f"Test ({config['mode']}, epoch {checkpoint['epoch']}): PSNR {metrics['psnr']:.2f} dB "
        f"(baseline {baseline['psnr']:.2f}) | MAE {metrics['mae']:.4f} "
        f"(baseline {baseline['mae']:.4f}) | {metrics['num_images']} images"
    )

    batch = next(iter(test_loader))
    num_grid = int(config["num_grid_images"])
    with torch.no_grad():
        pred = model(batch["grayscale"][:num_grid].to(device)).cpu()
    save_comparison_grid(batch["grayscale"][:num_grid], pred, batch["rgb"][:num_grid],
                         output_dir / "test_examples.png", max_images=num_grid,
                         title=f"{config['mode']} - test")

    results_path = output_dir / "results.json"
    summary = json.loads(results_path.read_text()) if results_path.is_file() else {}
    summary["test"] = metrics
    summary["baseline_test_psnr"] = baseline["psnr"]
    summary["baseline_test_mae"] = baseline["mae"]
    _write_results(summary, output_dir)
    return metrics


def _write_history(history: list[dict[str, Any]], output_dir: Path) -> None:
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _write_results(summary: dict[str, Any], output_dir: Path) -> None:
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2, default=str))


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Milestone 2 colorization model.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--decoder-lr", type=float)
    parser.add_argument("--encoder-lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--loss", choices=("l1", "mse"))
    parser.add_argument("--scheduler", choices=("cosine", "none"))
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-input-skip", action="store_true",
                        help="Plain head: upsample -> 1x1 conv -> sigmoid.")
    parser.add_argument("--encoder-checkpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-train-batches", type=int, help="Debug: cap batches per epoch.")
    parser.add_argument("--max-val-batches", type=int, help="Debug: cap validation batches.")
    parser.add_argument("--resume", action="store_true", help="Continue from last_checkpoint.pth.")
    parser.add_argument("--test", action="store_true", help="After training, score the best model on test.")
    parser.add_argument("--test-only", action="store_true", help="Only score an existing best_model.pth on test.")
    return parser


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    config = load_colorization_config(args.config)
    overrides = {
        "mode": args.mode, "epochs": args.epochs, "batch_size": args.batch_size,
        "num_workers": args.num_workers, "decoder_lr": args.decoder_lr,
        "encoder_lr": args.encoder_lr, "weight_decay": args.weight_decay, "loss": args.loss,
        "scheduler": args.scheduler, "encoder_checkpoint": args.encoder_checkpoint,
        "output_dir": args.output_dir, "device": args.device, "seed": args.seed,
        "max_train_batches": args.max_train_batches, "max_val_batches": args.max_val_batches,
    }
    config.update({key: value for key, value in overrides.items() if value is not None})
    if args.no_amp:
        config["amp"] = False
    if args.no_input_skip:
        config["model"]["input_skip"] = False
    return config


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    if not args.test_only:
        run_colorization_experiment(config, resume=args.resume)
    if args.test or args.test_only:
        evaluate_test(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
