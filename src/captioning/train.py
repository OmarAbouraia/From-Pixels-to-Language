"""Train a captioning decoder on top of the frozen shared encoder.

    python -m src.captioning.train --config configs/captioning_train.yaml
        [--decoder attention|show_tell|transformer] [--resume] [--max-epochs N] [--output-dir PATH]

Each epoch: teacher-forced training (cross-entropy that ignores ``<PAD>``,
plus the doubly stochastic attention regularisation for the attention
decoder), validation loss, greedy generation on the whole validation split,
and ``evaluate_captions`` (BLEU-1..4, ROUGE-L, CIDEr-D, diversity).

Model selection and early stopping follow ``selection_metric``: ``val_loss``
(default, lower is better) or ``cider`` (higher is better). An epoch counts as
an improvement only if it beats the best value by more than ``min_delta``.
Round 1 selected by CIDEr-D and picked epochs where the captions had collapsed
to a template, which CIDEr-D on CUB rewards; see
``docs/Milestone_2/captioning_report_section.md``.

Files in ``<output_dir>/<run_name>/``: ``last.pt`` (every epoch, for
``--resume``), ``best.pt`` (best ``selection_metric``), ``best_cider.pt``
(best validation CIDEr-D, kept for reference), ``history.json``,
``curves.png``, ``summary.json``. The run is logged to MLflow once, at the end.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.utils import set_seed

from .model import MODEL_KEYS, CaptioningModel, build_captioning_model
from .vocabulary import PAD_ID, Vocabulary, split_captions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "captioning_train.yaml"
CHECKPOINT_FORMAT_VERSION = 1

DEFAULTS: dict[str, Any] = {
    "data_config": "configs/captioning.yaml",
    "encoder_config": "configs/milestone_2.yaml",
    "decoder": "attention",
    "embed_dim": 256,
    "hidden_dim": 512,
    "attention_dim": 256,
    "d_model": 512,
    "num_heads": 8,
    "num_layers": 3,
    "dim_feedforward": 2048,
    "max_len": 40,
    "transformer_dropout": 0.1,
    "dropout": 0.5,
    "learning_rate": 4e-4,
    "grad_clip": 5.0,
    "alpha_c": 1.0,
    "epochs": 30,
    "batch_size": 32,
    "num_workers": 2,
    "patience": 5,
    "selection_metric": "val_loss",
    "min_delta": 0.0,
    "lr_scheduler": {"enabled": True, "monitor": "val_loss", "factor": 0.5, "patience": 2},
    "amp": True,
    "seed": 42,
    "beam_size": 3,
    "output_dir": "outputs/captioning/runs",
    "run_name": None,
    "run_suffix": "",
    "tracking": {"enabled": True, "dir": None, "experiment": "captioning"},
}


# ---------------------------------------------------------------------------
# Configuration.
# ---------------------------------------------------------------------------
def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with resolve_path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def load_train_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Defaults <- YAML file <- overrides (``None`` values are ignored). Unknown keys are errors."""
    config = copy.deepcopy(DEFAULTS)
    loaded = _read_yaml(path) if path is not None else {}
    for source in (loaded, overrides or {}):
        for key, value in source.items():
            if key not in DEFAULTS:
                raise ValueError(f"Unknown training config key: {key!r}")
            if value is None and key != "run_name":
                continue
            if isinstance(DEFAULTS[key], dict):
                config[key] = {**config[key], **value}
            else:
                config[key] = value
    if config["decoder"] not in ("attention", "show_tell", "transformer"):
        raise ValueError(f"decoder must be one of 'attention', 'show_tell', or 'transformer', got {config['decoder']!r}")
    if config["selection_metric"] not in SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {sorted(SELECTION_METRICS)}, got {config['selection_metric']!r}")
    if config["lr_scheduler"]["monitor"] not in SELECTION_METRICS:
        raise ValueError(f"lr_scheduler.monitor must be one of {sorted(SELECTION_METRICS)}")
    if config["min_delta"] < 0:
        raise ValueError("min_delta must be >= 0.")
    if config["run_name"] is None:
        config["run_name"] = f"captioning_{config['decoder']}{config['run_suffix']}"
    return config


# selection metric -> (history key, "min" or "max")
SELECTION_METRICS = {"val_loss": ("val_loss", "min"), "cider": ("cider", "max")}


def is_improvement(value: float, best: float | None, mode: str, min_delta: float = 0.0) -> bool:
    """True if ``value`` beats ``best`` by more than ``min_delta`` (``best=None``: always)."""
    if best is None:
        return True
    return value < best - min_delta if mode == "min" else value > best + min_delta


def encoder_checkpoint_path(config: Mapping[str, Any]) -> Path:
    return resolve_path(_read_yaml(config["encoder_config"])["encoder"]["checkpoint_path"])


def run_directory(config: Mapping[str, Any]) -> Path:
    return resolve_path(config["output_dir"]) / config["run_name"]


def file_sha256(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


# ---------------------------------------------------------------------------
# Loss.
# ---------------------------------------------------------------------------
def caption_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alphas: torch.Tensor | None = None,
    alpha_c: float = 1.0,
    pad_id: int = PAD_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(total, cross_entropy)``.

    Cross-entropy over non-``<PAD>`` targets. With ``alphas`` ``[B, T, P]``,
    adds ``alpha_c * ((1 - sum_t alpha)^2).mean()``, where the sum runs over
    the steps whose target is not ``<PAD>``.
    """
    cross_entropy = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=pad_id
    )
    total = cross_entropy
    if alphas is not None and alpha_c > 0:
        valid = (targets != pad_id).unsqueeze(2).to(alphas.dtype)
        attention_sum = (alphas * valid).sum(dim=1)  # [B, P]
        total = total + alpha_c * ((1.0 - attention_sum.float()) ** 2).mean()
    return total, cross_entropy


# ---------------------------------------------------------------------------
# One epoch of training and validation.
# ---------------------------------------------------------------------------
def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, enabled=enabled and device.type == "cuda")


def train_one_epoch(
    model: CaptioningModel,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    config: Mapping[str, Any],
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    totals = {"train_loss": 0.0, "train_total_loss": 0.0}
    batches = 0
    for batch in loader:
        if max_batches is not None and batches >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        captions = batch["captions"].to(device, non_blocking=True)
        with _autocast(device, config["amp"]):
            output = model(images, captions[:, :-1])
            logits, alphas = output if isinstance(output, tuple) else (output, None)
        total, cross_entropy = caption_loss(logits, captions[:, 1:], alphas, config["alpha_c"])

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.trainable_parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        totals["train_loss"] += cross_entropy.item()
        totals["train_total_loss"] += total.item()
        batches += 1
    if batches == 0:
        raise ValueError("The training loader produced no batches.")
    return {key: value / batches for key, value in totals.items()}


def validate(
    model: CaptioningModel,
    loader,
    vocab: Vocabulary,
    device: torch.device,
    config: Mapping[str, Any],
    train_captions: Sequence[str] | None = None,
    max_batches: int | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Validation loss (teacher forcing, first caption) and greedy-decoding metrics in one pass."""
    from .evaluate import evaluate_captions

    model.eval()
    loss_sum, token_count = 0.0, 0
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = batch["image"].to(device, non_blocking=True)
            captions = batch["captions"].to(device, non_blocking=True)
            with _autocast(device, config["amp"]):
                features = model.extract_features(images)
                output = model.decoder(features, captions[:, :-1])
                logits = output[0] if isinstance(output, tuple) else output
                generated = model.decoder.generate(features, max_len=vocab.max_len, beam_size=1)
            targets = captions[:, 1:]
            loss_sum += nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=PAD_ID, reduction="sum"
            ).item()
            token_count += int((targets != PAD_ID).sum())
            for image_id, token_ids, references in zip(batch["image_ids"], generated, batch["references"]):
                records.append({"image_id": image_id, "generated": vocab.decode(token_ids), "references": list(references)})
    if not records:
        raise ValueError("The validation loader produced no batches.")
    metrics = evaluate_captions(
        [r["generated"] for r in records], [r["references"] for r in records], train_captions=train_captions
    )
    metrics["val_loss"] = loss_sum / max(token_count, 1)
    return metrics, records


def training_captions(train_loader) -> list[str]:
    """Raw training captions of the training split (for the novelty metric)."""
    dataset = train_loader.dataset
    descriptions = list(dataset.dataset["description"])
    return [caption for index in dataset.indices for caption in split_captions(descriptions[index])]


# ---------------------------------------------------------------------------
# Checkpoints.
# ---------------------------------------------------------------------------
def save_checkpoint(path: str | Path, state: Mapping[str, Any]) -> None:
    """Write to a temporary file first, so an interrupted save never leaves a broken checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(state), temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"{path} is not a captioning checkpoint (format_version {checkpoint.get('format_version')!r}).")
    return checkpoint


def checkpoint_state(
    model: CaptioningModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler,
    epoch: int,
    progress: Mapping[str, Any],
    config: Mapping[str, Any],
    vocab: Vocabulary,
    encoder_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Everything needed to resume. The frozen encoder is not stored: it is the M1 checkpoint (see ``encoder``)."""
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": epoch,
        "decoder_state_dict": model.decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "selection_metric": config["selection_metric"],
        "best_score": progress["best_score"],
        "best_epoch": progress["best_epoch"],
        "best_cider": progress.get("best_cider"),
        "best_cider_epoch": progress.get("best_cider_epoch", 0),
        "epochs_without_improvement": progress["epochs_without_improvement"],
        "history": list(progress["history"]),
        "config": dict(config),
        "vocab": vocab.to_dict(),
        "encoder": dict(encoder_info),
    }


# ---------------------------------------------------------------------------
# Outputs: history, curves, MLflow.
# ---------------------------------------------------------------------------
def save_history(run_dir: Path, history: Sequence[Mapping[str, Any]], selected_epoch: int | None = None) -> None:
    (run_dir / "history.json").write_text(json.dumps(list(history), indent=2) + "\n", encoding="utf-8")
    if history:
        plot_curves(history, run_dir / "curves.png", selected_epoch)


def plot_curves(history: Sequence[Mapping[str, Any]], path: Path, selected_epoch: int | None = None) -> None:
    """Loss, validation CIDEr-D and distinct validation captions per epoch; the selected epoch is a dashed line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    epochs = [row["epoch"] for row in history]
    best_cider = max(history, key=lambda row: row["cider"])
    style = {"marker": "o", "markersize": 4, "linewidth": 2}
    fig, (loss_axis, cider_axis, distinct_axis) = plt.subplots(1, 3, figsize=(15, 4))
    loss_axis.plot(epochs, [row["train_loss"] for row in history], color="#2a6fdb", label="train", **style)
    loss_axis.plot(epochs, [row["val_loss"] for row in history], color="#e07b00", label="validation", **style)
    loss_axis.set(title="Cross-entropy per token", xlabel="Epoch", ylabel="Loss")
    loss_axis.legend(frameon=False)
    cider_axis.plot(epochs, [row["cider"] for row in history], color="#2a6fdb", **style)
    cider_axis.scatter([best_cider["epoch"]], [best_cider["cider"]], s=80, facecolors="none", edgecolors="#222222",
                       linewidths=1.5, zorder=3)
    cider_axis.annotate(f"best {best_cider['cider']:.3f} (epoch {best_cider['epoch']})",
                        (best_cider["epoch"], best_cider["cider"]), textcoords="offset points", xytext=(0, -18),
                        ha="center", fontsize=9)
    cider_axis.set(title="Validation CIDEr-D (greedy)", xlabel="Epoch", ylabel="CIDEr-D")
    distinct_axis.plot(epochs, [row["distinct_captions"] for row in history], color="#2a6fdb", **style)
    distinct_axis.set(title="Distinct validation captions (greedy)", xlabel="Epoch", ylabel="Captions")
    for axis in (loss_axis, cider_axis, distinct_axis):
        if selected_epoch:
            axis.axvline(selected_epoch, color="#666666", linestyle="--", linewidth=1)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    if selected_epoch:
        loss_axis.annotate(f"selected (epoch {selected_epoch})", (selected_epoch, 1), xycoords=("data", "axes fraction"),
                           xytext=(4, -12), textcoords="offset points", fontsize=9, color="#444444")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _flat_params(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key, value in config.items():
        if isinstance(value, Mapping):
            params.update(_flat_params(value, f"{prefix}{key}."))
        else:
            params[f"{prefix}{key}"] = value
    return params


def log_to_mlflow(run_dir: Path, config: Mapping[str, Any], history: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]) -> bool:
    """Log one finished run, like Milestone 1: SQLite built in a local temp copy, then copied back.

    Returns False (and logs nothing) if MLflow is not installed or this run folder is already logged.
    """
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed: skipping tracking (history.json and summary.json are still saved).")
        return False
    from src.tracking.mlflow_tracking import DB_NAME, _dispose_mlflow_store

    tracking = config["tracking"]
    tracking_dir = resolve_path(tracking["dir"]) if tracking["dir"] else resolve_path(config["output_dir"]) / "mlflow"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    source = str(run_dir.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        local_db = Path(tmp) / DB_NAME
        if (tracking_dir / DB_NAME).exists():
            shutil.copy2(tracking_dir / DB_NAME, local_db)
        mlflow.set_tracking_uri(f"sqlite:///{local_db.as_posix()}")
        experiment = tracking["experiment"]
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=(tracking_dir / "artifacts").resolve().as_uri())
        mlflow.set_experiment(experiment)
        if len(mlflow.search_runs(filter_string=f"tags.source_dir = '{source}'", max_results=1)):
            print(f"Already tracked in MLflow, skipping: {run_dir}")
            _dispose_mlflow_store()
            return False
        with mlflow.start_run(run_name=config["run_name"]):
            mlflow.log_params({k: str(v) for k, v in _flat_params(config).items()})
            for row in history:
                mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "epoch"}, step=int(row["epoch"]))
            mlflow.log_metrics({k: float(v) for k, v in summary.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
            mlflow.set_tags({"task": "captioning", "source_dir": source, "best_checkpoint": str(summary["best_checkpoint"])})
            for name in ("history.json", "summary.json", "curves.png"):
                if (run_dir / name).exists():
                    mlflow.log_artifact(str(run_dir / name))
        shutil.copy2(local_db, tracking_dir / DB_NAME)
        _dispose_mlflow_store()
    print(f"Logged to MLflow: {tracking_dir / DB_NAME}")
    return True


# ---------------------------------------------------------------------------
# Main loop.
# ---------------------------------------------------------------------------
def _data_config(config: Mapping[str, Any]) -> dict[str, Any]:
    from .dataset import load_captioning_config

    data_config = load_captioning_config(resolve_path(config["data_config"]))
    data_config["batch_size"] = config["batch_size"]
    data_config["num_workers"] = config["num_workers"]
    data_config["seed"] = config["seed"]
    return data_config


def train(
    config: Mapping[str, Any],
    resume: bool = False,
    loaders: tuple | None = None,
    encoder_checkpoint: str | Path | None | bool = True,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Train one decoder. Returns the summary (also written to ``summary.json``).

    Args:
        config: From :func:`load_train_config`.
        resume: Continue from ``<run_dir>/last.pt``.
        loaders: ``(train_loader, val_loader, vocab)`` to use instead of
            building them from ``data_config`` (tests).
        encoder_checkpoint: ``True`` reads the path from ``encoder_config``;
            ``None`` uses a randomly initialised encoder (tests only).
        max_batches: Limit batches per epoch (smoke tests).
    """
    config = dict(config)
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = run_directory(config)
    last_path, best_path, best_cider_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "best_cider.pt"
    if not resume and last_path.exists():
        raise FileExistsError(f"{last_path} exists. Use --resume to continue it, or choose another run_name/output_dir.")
    run_dir.mkdir(parents=True, exist_ok=True)

    if loaders is None:
        from .dataset import create_captioning_loaders

        train_loader, val_loader, _, vocab = create_captioning_loaders(_data_config(config))
    else:
        train_loader, val_loader, vocab = loaders
    try:
        train_captions = training_captions(train_loader)
    except (AttributeError, KeyError, TypeError):
        train_captions = None  # loaders without a Hugging Face dataset (tests): no novelty metric

    if encoder_checkpoint is True:
        encoder_checkpoint = encoder_checkpoint_path(config)
    encoder_info = {
        "checkpoint_path": str(encoder_checkpoint) if encoder_checkpoint else None,
        "sha256": file_sha256(encoder_checkpoint) if encoder_checkpoint else None,
    }
    model = build_captioning_model(config, len(vocab), encoder_checkpoint).to(device)
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"] and device.type == "cuda")
    scheduler = None
    if config["lr_scheduler"]["enabled"]:
        monitor_key, monitor_mode = SELECTION_METRICS[config["lr_scheduler"]["monitor"]]
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=monitor_mode, factor=config["lr_scheduler"]["factor"], patience=config["lr_scheduler"]["patience"]
        )
    selection_key, selection_mode = SELECTION_METRICS[config["selection_metric"]]

    progress: dict[str, Any] = {"best_score": None, "best_epoch": 0, "best_cider": None, "best_cider_epoch": 0,
                                "epochs_without_improvement": 0, "history": []}
    start_epoch = 1
    if resume:
        if not last_path.exists():
            raise FileNotFoundError(f"--resume given but {last_path} does not exist.")
        checkpoint = load_checkpoint(last_path, map_location=device)
        for key in MODEL_KEYS:
            if checkpoint["config"][key] != config[key]:
                raise ValueError(f"Cannot resume: {key} is {checkpoint['config'][key]!r} in last.pt but {config[key]!r} now.")
        stored_metric = checkpoint.get("selection_metric", "cider")  # round-1 checkpoints selected by CIDEr-D
        if stored_metric != config["selection_metric"]:
            raise ValueError(f"Cannot resume: last.pt selects by {stored_metric!r} but selection_metric is {config['selection_metric']!r}.")
        if Vocabulary.from_dict(checkpoint["vocab"]) != vocab:
            raise ValueError("Cannot resume: the vocabulary differs from the one in last.pt.")
        model.decoder.load_state_dict(checkpoint["decoder_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if scheduler is not None and checkpoint["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        for key in progress:
            progress[key] = checkpoint.get(key, progress[key])
        start_epoch = checkpoint["epoch"] + 1
        set_seed(config["seed"] + start_epoch)  # different random captions/augmentations than epoch 1
        print(f"Resumed from {last_path} at epoch {checkpoint['epoch']} "
              f"(best {config['selection_metric']} {progress['best_score']} at epoch {progress['best_epoch']}).")

    print(f"Training {config['decoder']} on {device}; {sum(p.numel() for p in model.trainable_parameters()):,} trainable parameters.")
    for epoch in range(start_epoch, config["epochs"] + 1):
        if progress["epochs_without_improvement"] >= config["patience"]:
            break
        started = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, scaler, device, config, max_batches)
        val_metrics, _ = validate(model, val_loader, vocab, device, config, train_captions, max_batches)
        if scheduler is not None:
            scheduler.step(val_metrics[monitor_key])

        row = {"epoch": epoch, **train_metrics, **val_metrics,
               "lr": optimizer.param_groups[0]["lr"], "epoch_seconds": time.time() - started}
        progress["history"].append(row)
        improved = is_improvement(val_metrics[selection_key], progress["best_score"], selection_mode, config["min_delta"])
        if improved:
            progress.update(best_score=val_metrics[selection_key], best_epoch=epoch, epochs_without_improvement=0)
        else:
            progress["epochs_without_improvement"] += 1
        best_cider = is_improvement(val_metrics["cider"], progress["best_cider"], "max")
        if best_cider:
            progress.update(best_cider=val_metrics["cider"], best_cider_epoch=epoch)
        state = checkpoint_state(model, optimizer, scaler, scheduler, epoch, progress, config, vocab, encoder_info)
        if improved:
            save_checkpoint(best_path, state)
        if best_cider:
            save_checkpoint(best_cider_path, state)
        save_checkpoint(last_path, state)
        save_history(run_dir, progress["history"], progress["best_epoch"])
        print(
            f"epoch {epoch:3d} | train {row['train_loss']:.4f} | val {row['val_loss']:.4f}{' *' if improved else '  '} | "
            f"BLEU-4 {row['bleu_4']:.4f} | CIDEr-D {row['cider']:.4f}{' c' if best_cider else '  '} | "
            f"distinct {row['distinct_captions']} | lr {row['lr']:.1e} | {row['epoch_seconds']:.0f}s"
        )

    if progress["epochs_without_improvement"] >= config["patience"]:
        print(f"Early stopping: no better val {config['selection_metric']} (by more than {config['min_delta']}) "
              f"for {config['patience']} epochs.")
    best_row = next((row for row in progress["history"] if row["epoch"] == progress["best_epoch"]), {})
    summary = {
        "decoder": config["decoder"],
        "run_name": config["run_name"],
        "selection_metric": config["selection_metric"],
        "epochs_trained": len(progress["history"]),
        "best_epoch": progress["best_epoch"],
        "best_val_loss": best_row.get("val_loss"),
        "best_val_cider": best_row.get("cider"),
        **{f"best_val_{key}": best_row[key] for key in ("bleu_1", "bleu_4", "rouge_l", "distinct_captions") if key in best_row},
        "best_cider_epoch": progress.get("best_cider_epoch", 0),
        "best_cider": progress.get("best_cider"),
        "best_checkpoint": str(best_path),
        "best_cider_checkpoint": str(best_cider_path),
        "last_checkpoint": str(last_path),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if config["tracking"]["enabled"]:
        try:
            log_to_mlflow(run_dir, config, progress["history"], summary)
        except Exception as error:  # tracking must never lose a finished run; the files above are already saved
            print(f"MLflow logging failed ({type(error).__name__}: {error}); the run files are saved in {run_dir}.")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a captioning decoder on the frozen shared encoder.")
    parser.add_argument("--config", default=str(DEFAULT_TRAIN_CONFIG))
    parser.add_argument("--decoder", choices=("attention", "show_tell", "transformer"), help="override decoder type")
    parser.add_argument("--resume", action="store_true", help="continue from <output_dir>/<run_name>/last.pt")
    parser.add_argument("--max-epochs", type=int, help="override epochs")
    parser.add_argument("--output-dir", help="override output_dir (e.g. a Google Drive folder)")
    parser.add_argument("--run-name", help="override run_name")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = {"decoder": args.decoder, "epochs": args.max_epochs, "output_dir": args.output_dir}
    config = load_train_config(args.config, overrides)
    if args.run_name:
        config["run_name"] = args.run_name
    summary = train(config, resume=args.resume)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
