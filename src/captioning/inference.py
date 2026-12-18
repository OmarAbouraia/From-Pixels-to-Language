"""Caption images and evaluate trained captioning checkpoints.

    python -m src.captioning.inference --checkpoint RUN/best.pt --image bird.jpg [--beam-size 3] [--length-penalty 0.0]
    python -m src.captioning.inference --checkpoint RUN/best.pt --evaluate --split test [--beam-size 3]
    python -m src.captioning.inference --checkpoint RUN/best.pt --select-decoding

``length_penalty`` (alpha) only matters for beam search: the finished beam with
the best ``sum log p / n**alpha`` wins. The default 0 keeps the raw score.

A checkpoint stores the decoder weights, the training config, and the whole
vocabulary. The frozen encoder is rebuilt from the Milestone 1 checkpoint and
its SHA-256 is checked against the one recorded at training time.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.data.transforms import get_image_transforms

from .model import CaptioningModel, build_captioning_model
from .train import _data_config, encoder_checkpoint_path, file_sha256, load_checkpoint, load_train_config, training_captions
from .vocabulary import Vocabulary

SPLITS = ("val", "test")


def load_captioning_model(
    checkpoint: str | Path,
    config: Mapping[str, Any] | str | Path | None = None,
    device: str | torch.device | None = None,
    encoder_checkpoint: str | Path | None | bool = True,
) -> tuple[CaptioningModel, Vocabulary]:
    """Load ``(model, vocab)`` in eval mode.

    Args:
        checkpoint: ``best.pt`` or ``last.pt`` from training.
        config: Training config (dict or YAML path) used only to find the
            encoder checkpoint; defaults to the config stored in the checkpoint.
            Model sizes always come from the checkpoint.
        device: Defaults to CUDA when available.
        encoder_checkpoint: ``True`` reads the path from ``encoder_config``;
            a path uses that file; ``None`` uses a random encoder (tests only).
    """
    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_checkpoint(checkpoint)
    stored = state["config"]
    if isinstance(config, (str, Path)):
        config = load_train_config(config)
    lookup = dict(config) if config is not None else stored

    if encoder_checkpoint is True:
        encoder_checkpoint = encoder_checkpoint_path(lookup)
    expected = state["encoder"].get("sha256")
    if encoder_checkpoint is not None and expected is not None:
        actual = file_sha256(encoder_checkpoint)
        if actual != expected:
            raise ValueError(f"Encoder checkpoint {encoder_checkpoint} has SHA-256 {actual}, but the decoder was trained with {expected}.")

    vocab = Vocabulary.from_dict(state["vocab"])
    model = build_captioning_model(stored, len(vocab), encoder_checkpoint)
    model.decoder.load_state_dict(state["decoder_state_dict"])
    return model.to(device).eval(), vocab


def _image_tensor(image: str | Path | Image.Image) -> torch.Tensor:
    """The same eval transform as the captioning dataset: RGB, resize to 224, ``[0, 1]``."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    return get_image_transforms(training=False)(image.convert("RGB")).unsqueeze(0)


def _device(model: torch.nn.Module) -> torch.device:
    return next(model.decoder.parameters()).device


def caption_image(
    model: CaptioningModel,
    vocab: Vocabulary,
    image_path: str | Path | Image.Image,
    beam_size: int = 3,
    length_penalty: float = 0.0,
) -> str:
    """Caption one image file (or PIL image)."""
    model.eval()
    images = _image_tensor(image_path).to(_device(model))
    token_ids = model.generate(images, max_len=vocab.max_len, beam_size=beam_size, length_penalty=length_penalty)[0]
    return vocab.decode(token_ids)


def caption_with_attention(
    model: CaptioningModel,
    vocab: Vocabulary,
    image: str | Path | Image.Image,
    beam_size: int = 3,
    length_penalty: float = 0.0,
) -> tuple[list[str], torch.Tensor]:
    """Words of the generated caption and the attention map used for each, ``[n_words, 7, 7]``.

    The generated sequence is fed back with teacher forcing; in eval mode this
    reproduces the attention weights of generation. The last map is for ``<END>``.
    Attention decoder only.
    """
    if not model.decoder.returns_alphas:
        raise ValueError("caption_with_attention needs the attention decoder.")
    model.eval()
    images = _image_tensor(image).to(_device(model))
    token_ids = model.generate(images, max_len=vocab.max_len, beam_size=beam_size, length_penalty=length_penalty)[0]
    with torch.no_grad():
        _, alphas = model(images, torch.tensor([token_ids[:-1]], device=images.device))
    words = [vocab.itos[i] for i in token_ids[1:]]
    side = int(alphas.size(-1) ** 0.5)
    return words, alphas[0].reshape(-1, side, side).cpu()


def _load_for_evaluation(
    checkpoint: str | Path,
    config: Mapping[str, Any] | str | Path | None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Model, vocabulary, loaders and raw training captions, loaded once per checkpoint."""
    from .dataset import create_captioning_loaders

    model, vocab = load_captioning_model(checkpoint, config, device=device)
    state_config = load_checkpoint(checkpoint)["config"]
    train_config = load_train_config(config) if isinstance(config, (str, Path)) else dict(config or state_config)
    train_loader, val_loader, test_loader, loaded_vocab = create_captioning_loaders(_data_config(train_config))
    if loaded_vocab != vocab:
        raise ValueError("The vocabulary in the checkpoint differs from the data pipeline's vocab.json.")
    try:
        train_captions = training_captions(train_loader)
    except (AttributeError, KeyError, TypeError):
        train_captions = None  # loaders without a Hugging Face dataset (tests): no novelty metric
    return {"checkpoint": Path(checkpoint), "decoder": state_config["decoder"], "model": model, "vocab": vocab,
            "loaders": {"val": val_loader, "test": test_loader}, "train_captions": train_captions}


def _evaluate_setting(
    loaded: Mapping[str, Any],
    split: str,
    beam_size: int,
    length_penalty: float,
    output_dir: str | Path | None,
    max_batches: int | None,
    n_examples: int,
) -> dict[str, Any]:
    from .evaluate import METRIC_CONFIG, compute_grounding_gap, evaluate_loader, save_examples

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    model, vocab = loaded["model"], loaded["vocab"]
    device = _device(model)

    def generate_fn(images: torch.Tensor) -> list[list[int]]:
        return model.generate(images.to(device), max_len=vocab.max_len, beam_size=beam_size, length_penalty=length_penalty)

    metrics, records = evaluate_loader(generate_fn, loaded["loaders"][split], vocab, max_batches=max_batches,
                                       train_captions=loaded["train_captions"])
    metrics.update(compute_grounding_gap([r["generated"] for r in records], [r["references"] for r in records]))

    output_dir = Path(output_dir) if output_dir is not None else loaded["checkpoint"].parent
    stem = f"{split}_beam{beam_size}" + (f"_lp{length_penalty:g}" if length_penalty else "")
    save_examples(records, output_dir / f"{stem}_examples.json", n=n_examples)
    payload = {
        "checkpoint": str(loaded["checkpoint"]),
        "decoder": loaded["decoder"],
        "split": split,
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "metrics": metrics,
        "metric_config": METRIC_CONFIG,
    }
    (output_dir / f"{stem}_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def evaluate_checkpoint(
    checkpoint: str | Path,
    split: str = "val",
    beam_size: int = 3,
    config: Mapping[str, Any] | str | Path | None = None,
    output_dir: str | Path | None = None,
    max_batches: int | None = None,
    n_examples: int = 20,
    length_penalty: float = 0.0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Generate captions for a split, score them, and write ``<split>_beam<k>_metrics.json`` and ``_examples.json``.

    With a non-zero ``length_penalty`` the file names get ``_lp<alpha>`` (e.g. ``test_beam3_lp0.7_metrics.json``).

    Metrics: BLEU-1..4, ROUGE-L, CIDEr-D, diversity (with novelty), and the
    grounding gap. Files go next to the checkpoint unless ``output_dir`` is given.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    loaded = _load_for_evaluation(checkpoint, config, device)
    return _evaluate_setting(loaded, split, beam_size, length_penalty, output_dir, max_batches, n_examples)


# ---------------------------------------------------------------------------
# Decoding selection (round 2).
# ---------------------------------------------------------------------------
# Round 1: beam search cut the distinct validation captions from 142-187 (greedy) to 6-19, so the
# decoding setting is chosen on validation with a diversity floor, and test is evaluated once.
DECODING_SETTINGS: tuple[dict[str, float], ...] = (
    {"beam_size": 1, "length_penalty": 0.0},
    {"beam_size": 3, "length_penalty": 0.0},
    {"beam_size": 3, "length_penalty": 0.7},
)
MIN_DISTINCT_RATIO = 0.10


def choose_decoding(rows: Sequence[Mapping[str, Any]], min_distinct_ratio: float = MIN_DISTINCT_RATIO) -> dict[str, Any]:
    """The decoding rule. ``rows`` need ``cider`` and ``distinct_captions_ratio`` (validation).

    Best CIDEr-D among the rows with ``distinct_captions_ratio >= min_distinct_ratio``;
    if no row qualifies, the row with the highest ratio (ties: higher CIDEr-D).
    Earlier rows win exact ties. Returns the chosen row plus ``"reason"``.
    """
    if not rows:
        raise ValueError("choose_decoding needs at least one row.")
    qualifying = [row for row in rows if row["distinct_captions_ratio"] >= min_distinct_ratio]
    if qualifying:
        chosen = max(qualifying, key=lambda row: row["cider"])
        reason = f"best val CIDEr-D among settings with distinct_captions_ratio >= {min_distinct_ratio}"
    else:
        chosen = max(rows, key=lambda row: (row["distinct_captions_ratio"], row["cider"]))
        reason = f"no setting reached distinct_captions_ratio >= {min_distinct_ratio}: highest ratio"
    return {**chosen, "reason": reason}


def select_decoding(
    checkpoint: str | Path,
    settings: Sequence[Mapping[str, float]] = DECODING_SETTINGS,
    min_distinct_ratio: float = MIN_DISTINCT_RATIO,
    config: Mapping[str, Any] | str | Path | None = None,
    output_dir: str | Path | None = None,
    max_batches: int | None = None,
    n_examples: int = 20,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Score every decoding setting on VAL, choose one with :func:`choose_decoding`, then evaluate TEST once with it.

    Writes ``decoding_selection.json`` (validation table, rule, choice, test metrics) and the usual
    per-setting metrics/examples files next to the checkpoint (or in ``output_dir``).
    """
    loaded = _load_for_evaluation(checkpoint, config, device)
    keys = ("bleu_1", "bleu_4", "rouge_l", "cider", "grounding_gap", "distinct_captions", "distinct_captions_ratio",
            "distinct_2", "vocab_used", "avg_length", "novelty")
    rows = []
    for setting in settings:
        result = _evaluate_setting(loaded, "val", int(setting["beam_size"]), float(setting["length_penalty"]),
                                   output_dir, max_batches, n_examples)
        rows.append({"beam_size": int(setting["beam_size"]), "length_penalty": float(setting["length_penalty"]),
                     **{k: result["metrics"][k] for k in keys if k in result["metrics"]}})
        print(f"val beam {setting['beam_size']} lp {setting['length_penalty']}: CIDEr-D {result['metrics']['cider']:.4f}, "
              f"distinct {result['metrics']['distinct_captions']} ({result['metrics']['distinct_captions_ratio']:.3f})")
    chosen = choose_decoding(rows, min_distinct_ratio)
    test = _evaluate_setting(loaded, "test", chosen["beam_size"], chosen["length_penalty"], output_dir, max_batches,
                             n_examples)
    output_dir = Path(output_dir) if output_dir is not None else loaded["checkpoint"].parent
    payload = {
        "checkpoint": str(loaded["checkpoint"]),
        "decoder": loaded["decoder"],
        "rule": {"min_distinct_ratio": min_distinct_ratio,
                 "description": "best val CIDEr-D among settings with distinct_captions_ratio >= min_distinct_ratio; "
                                "otherwise the highest ratio"},
        "val": rows,
        "chosen": {"beam_size": chosen["beam_size"], "length_penalty": chosen["length_penalty"], "reason": chosen["reason"]},
        "test": test["metrics"],
    }
    (output_dir / "decoding_selection.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"chosen: beam {chosen['beam_size']}, length penalty {chosen['length_penalty']} ({chosen['reason']}); "
          f"test CIDEr-D {test['metrics']['cider']:.4f}")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Caption an image or evaluate a captioning checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", help="training config, used to find the encoder checkpoint (default: the one stored in the checkpoint)")
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--length-penalty", type=float, default=0.0, help="beam search: score / length**alpha (0 = off)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--image", help="caption this image file")
    action.add_argument("--evaluate", action="store_true", help="evaluate on --split")
    action.add_argument("--select-decoding", action="store_true",
                        help="score greedy / beam 3 / beam 3 + length penalty 0.7 on val, choose one, then evaluate test once")
    parser.add_argument("--min-distinct-ratio", type=float, default=MIN_DISTINCT_RATIO)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--output-dir", help="where to write metrics and examples (default: next to the checkpoint)")
    args = parser.parse_args(argv)

    if args.select_decoding:
        result = select_decoding(args.checkpoint, min_distinct_ratio=args.min_distinct_ratio, config=args.config,
                                 output_dir=args.output_dir)
        print(json.dumps(result["chosen"], indent=2))
    elif args.image:
        model, vocab = load_captioning_model(args.checkpoint, args.config)
        print(caption_image(model, vocab, args.image, beam_size=args.beam_size, length_penalty=args.length_penalty))
    else:
        result = evaluate_checkpoint(args.checkpoint, args.split, args.beam_size, args.config, args.output_dir,
                                     length_penalty=args.length_penalty)
        print(json.dumps(result["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
