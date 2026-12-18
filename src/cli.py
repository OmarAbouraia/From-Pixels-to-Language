"""Project command line interface.

    python -m src.cli train   --task classification --config configs/classification_fine_tuning.yaml
    python -m src.cli predict --task classification --checkpoint best_model.pth --image bird.jpg
    python -m src.cli evaluate --task classification --checkpoint best_model.pth --output-dir outputs/eval
    python -m src.cli gradcam --task classification --checkpoint best_model.pth --output-dir outputs/gradcam
    python -m src.cli tune    --task classification --config configs/tuning_fine_tuning.yaml --method both
    python -m src.cli track   --runs-dir <runs folder> --tracking-dir outputs/mlflow --export

    python -m src.cli train    --task caption --config configs/captioning_train.yaml [--decoder attention|show_tell|transformer] [--resume] [--output-dir DIR]
    python -m src.cli predict  --task caption --checkpoint RUN/best.pt --image bird.jpg [--beam-size 3] [--length-penalty 0.0]
    python -m src.cli evaluate --task caption --checkpoint RUN/best.pt --split test [--beam-size 3]
    python -m src.cli evaluate --task caption --checkpoint RUN/best.pt --select-decoding

    python -m src.cli train    --task colorization --config configs/colorization.yaml [--mode finetune] [--resume] [--test | --test-only]
    python -m src.cli predict  --task colorization --checkpoint best_model.pth --image bird.jpg [--output out.png]

    python -m src.cli demo     --image bird.jpg | --images a.jpg b.jpg [--output-dir outputs/demo] [--no-show]

Design choice: this file only parses arguments and dispatches. Training is
delegated to the existing src.transfer_learning.train.run_experiment (not
re-implemented), and model building/loading goes through src.models.
Captioning (Milestone 2) is a separate branch of train/predict/evaluate that
delegates to src.captioning.train and src.captioning.inference; colorization
delegates to src.colorization, and demo to src.demo.
"""

import argparse
import json
import sys
from pathlib import Path

import torch


from src.utils import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TASKS = ["classification"]
TASKS_WITH_CAPTION = ["classification", "caption"]    # train, predict, evaluate
TASKS_WITH_COLORIZATION = [
    "classification",
    "caption",
    "colorization",
]
CAPTION_TRAIN_OVERRIDES = {"epochs": "epochs", "batch_size": "batch_size", "learning_rate": "learning_rate",
                           "output_dir": "output_dir", "seed": "seed", "decoder": "decoder"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _reject_if_set(args, names, message: str) -> None   :
    """Reject arguments that do not apply to the selected task."""
    given = [
        f"--{name.replace('_', '-')}"
        for name in names
        if getattr(args, name, None) is not None
        and getattr(args, name, None) is not False
    ]
    if given:
        raise SystemExit(f"error: {', '.join(given)} {message}")    

def load_config(path: str | Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must be a YAML mapping.")
    return config


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"error: --device {name} was requested, but CUDA is not available. Use --device cpu or auto.")
    return torch.device(name)


def positive_int(text: str) -> int:
    """argparse type for values that must be at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def get_val_loader(model_name: str, batch_size: int = 32, num_workers: int = 0):
    """Validation loader of the original EDA split (1,198 images, not shuffled),
    with the preprocessing that matches the model."""
    from src.models import get_model_spec

    if get_model_spec(model_name).normalization == "imagenet":
        from src.transfer_learning.data import create_transfer_learning_loaders

        _, val_loader = create_transfer_learning_loaders(
            batch_size=batch_size, num_workers=num_workers)
    else:
        from src.data.data_loader import create_data_loaders

        _, val_loader = create_data_loaders(
            batch_size=batch_size, num_workers=num_workers)
    return val_loader


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_train_colorization(args) -> int:
    from src.colorization.train import (
        load_colorization_config,
        run_colorization_experiment,
        evaluate_test,
        validate_config,
    )

    # These options are not supported by colorization.
    if args.decoder is not None:
        raise SystemExit("error: --decoder only applies to --task caption.")

    if args.learning_rate is not None:
        raise SystemExit(
            "error: --learning-rate is not supported for colorization. "
            "Use --decoder-lr and --encoder-lr instead."
        )

    # load_colorization_config falls back to its defaults when the file is missing,
    # so a mistyped --config would silently train with the wrong settings.
    config_path = Path(args.config)
    if not config_path.is_file() and not (PROJECT_ROOT / config_path).is_file():
        raise SystemExit(f"error: file not found: {args.config}")
    config = load_colorization_config(args.config)

    # Apply CLI overrides while preserving YAML defaults.
    overrides = {
        "mode": args.mode,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "decoder_lr": args.decoder_lr,
        "encoder_lr": args.encoder_lr,
        "weight_decay": args.weight_decay,
        "loss": args.loss,
        "scheduler": args.scheduler,
        "encoder_checkpoint": args.encoder_checkpoint,
        "output_dir": args.output_dir,
        "device": str(resolve_device(args.device)) if args.device is not None else None,
        "seed": args.seed,
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
    }

    config.update({
        key: value
        for key, value in overrides.items()
        if value is not None
    })

    if args.no_amp:
        config["amp"] = False

    if args.no_input_skip:
        config["model"]["input_skip"] = False

    validate_config(config)

    print(f"Config: {args.config}")
    print(json.dumps(config, indent=2))

    # Training
    if not args.test_only:
        summary = run_colorization_experiment(
            config,
            resume=args.resume,
        )
        print(json.dumps(summary, indent=2, default=str))

    # Optional test evaluation
    if args.test or args.test_only:
        metrics = evaluate_test(config)
        print("\nTest metrics:")
        print(json.dumps(metrics, indent=2))

    return 0


def cmd_train(args) -> int:
    if args.task == "caption":
        return cmd_train_caption(args)
    if args.task == "colorization":
        return cmd_train_colorization(args)
    
    _reject_if_set(
    args,
    [
        "mode", "num_workers", "decoder_lr", "encoder_lr",
        "loss", "scheduler", "no_amp", "no_input_skip",
        "encoder_checkpoint", "max_train_batches",
        "max_val_batches", "test", "test_only", "device",
        "decoder",
    ],
    "are not supported for classification training.",
)

    if args.resume:
     raise SystemExit("error: --resume only applies to caption/colorization training.")
    config = load_config(args.config)
    # Command-line flags override the config file.
    for key in ("epochs", "batch_size", "learning_rate", "weight_decay",
                "output_dir", "seed"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    model_name = config.get("model", "resnet18")
    set_seed(int(config.get("seed", 42)))
    print(f"Config: {args.config}")
    print(json.dumps(config, indent=2))

    if model_name == "resnet18":
        from src.transfer_learning.train import run_experiment

        run_experiment(
            mode=config.get("mode", "fine_tuning"),
            epochs=int(config.get("epochs", 10)),
            batch_size=int(config.get("batch_size", 32)),
            learning_rate=config.get("learning_rate"),
            weight_decay=float(config.get("weight_decay", 0.0)),
            num_workers=int(config.get("num_workers", 0)),
            output_dir=config.get("output_dir"),
        )
        tracking = config.get("tracking") or {}
        if tracking.get("enabled") and config.get("output_dir"):
            from src.tracking import log_runs

            log_runs(config["output_dir"], tracking.get("dir", "outputs/mlflow"),
                     experiment=tracking.get("experiment", "classification"))
        return 0

    print(f"ERROR: training for model '{model_name}' is not connected yet. "
          "Register the model in src/models/registry.py and add its training "
          "entry point here.", file=sys.stderr)
    return 2


def cmd_predict(args) -> int:
    if args.task == "caption":
        return cmd_predict_caption(args)

    if args.task == "colorization":
        return cmd_predict_colorization(args)

    # Classification-only validation.
    _reject_if_set(
        args,
        ["beam_size", "length_penalty", "output"],
        "only apply to their respective tasks (caption/colorization).",
    )

    from src.inference import load_class_names, predict_image
    from src.models import load_classifier

    device = resolve_device(args.device)
    model, meta = load_classifier(
        args.checkpoint,
        name=args.model,
        device=device,
    )
    class_names = load_class_names(args.class_names)

    # Preserve the default behavior when --top-k is omitted.
    top_k = args.top_k if args.top_k is not None else 5

    results = predict_image(
        model,
        args.model,
        args.image,
        class_names,
        top_k,
    )

    print(
        f"Model: {args.model} ({meta.get('mode', 'unknown mode')}), "
        f"checkpoint epoch {meta.get('epoch', '?')}"
    )
    print(f"Image: {args.image}\n")

    for row in results:
        print(
            f"{row['rank']}. {row['species']:<35} "
            f"{row['probability'] * 100:6.2f}%"
        )

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved to {args.json}")

    return 0


def cmd_evaluate(args) -> int:
    if args.task == "caption":
        return cmd_evaluate_caption(args)
    _reject_if_set(
    args,
    ["beam_size", "length_penalty", "min_distinct_ratio"],
    "only apply to caption evaluation.",
)
    if args.split is not None or args.select_decoding:
        raise SystemExit("error: --split and --select-decoding only apply to --task caption.")
    
    from src.evaluation import evaluate_model, print_metrics
    from src.inference import load_class_names
    from src.models import load_classifier

    device = resolve_device(args.device)
    model, meta = load_classifier(args.checkpoint, name=args.model, device=device)
    class_names = load_class_names(args.class_names)
    batch_size = args.batch_size if args.batch_size is not None else 32
    num_workers = args.num_workers if args.num_workers is not None else 0
    val_loader = get_val_loader(args.model, batch_size, num_workers)

    metrics = evaluate_model(model, val_loader, class_names,
                             output_dir=args.output_dir, device=device,
                             extra_info=meta)
    print_metrics(metrics)
    return 0


def _reject_classification_only(args, names) -> None:
    """Exit with an error if a classification-only flag was given with --task caption."""
    given = [f"--{name.replace('_', '-')}" for name in names if getattr(args, name, None) is not None]
    if given:
        raise SystemExit(f"error: {', '.join(given)} only apply to --task classification.")


def cmd_train_caption(args) -> int:
    from src.captioning.train import load_train_config, train
    _reject_if_set(
    args,
    [
        "mode", "num_workers", "decoder_lr", "encoder_lr",
        "loss", "scheduler", "no_amp", "no_input_skip",
        "encoder_checkpoint", "max_train_batches",
        "max_val_batches", "test", "test_only", "device",
    ],
    "only apply to --task colorization.",
)

    _reject_classification_only(args, ["weight_decay"])
    overrides = {key: getattr(args, attr) for attr, key in CAPTION_TRAIN_OVERRIDES.items()}
    config = load_train_config(args.config, overrides)
    print(f"Config: {args.config}")
    print(json.dumps(config, indent=2))
    summary = train(config, resume=args.resume)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_predict_caption(args) -> int:
    from src.captioning.inference import (
        caption_image,
        load_captioning_model,
    )

    _reject_classification_only(args, ["class_names", "json"])

    _reject_if_set(
        args,
        ["output", "top_k"],
        "do not apply to caption prediction.",
    )

    model, vocab = load_captioning_model(
        args.checkpoint,
        device=resolve_device(args.device),
    )

    beam_size = args.beam_size if args.beam_size is not None else 3
    length_penalty = (
        args.length_penalty
        if args.length_penalty is not None
        else 0.0
    )

    caption = caption_image(
        model,
        vocab,
        args.image,
        beam_size=beam_size,
        length_penalty=length_penalty,
    )

    print(f"Image: {args.image}")
    print(f"Caption: {caption}")

    return 0

def cmd_predict_colorization(args) -> int:
    _reject_if_set(
        args,
        ["top_k", "json", "class_names", "beam_size", "length_penalty"],
        "do not apply to colorization prediction.",
    )

    from PIL import Image
    import numpy as np

    from src.colorization.model import load_colorization_model
    from src.colorization.dataset import (
        get_colorization_transforms,
        load_input_size,
        rgb_to_grayscale,
    )

    device = resolve_device(args.device)

    # Load the fine-tuned colorization model.
    model, checkpoint = load_colorization_model(
        args.checkpoint,
        device=device,
    )

    # Apply the same preprocessing used during training.
    image = Image.open(args.image).convert("RGB")
    image_size = load_input_size()

    transform = get_colorization_transforms(
        training=False,
        image_size=image_size,
    )

    rgb_tensor = transform(image).unsqueeze(0).to(device)
    grayscale = rgb_to_grayscale(rgb_tensor)

    # Generate colorized image.
    with torch.no_grad():
        prediction = model(grayscale)

    prediction = prediction.squeeze(0).cpu().clamp(0.0, 1.0)
    prediction = prediction.permute(1, 2, 0).numpy()

    output_image = Image.fromarray(
        (prediction * 255).round().astype(np.uint8)
    )

    # Save output.
    output_path = Path(
    args.output or "outputs/colorization/prediction.jpg"
)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_image.save(output_path)

    print(f"Task: Colorization")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', '?')}")
    print(f"Input image: {args.image}")
    print(f"Output image: {output_path.resolve()}")

    return 0

def cmd_demo(args) -> int:
    from PIL import Image

    from src.demo.pipeline import UnifiedDemoPipeline
    from src.demo.visualization import (
        visualize_results,
        visualize_multiple_results,
    )

    image_paths = [
        Path(path)
        for path in (args.images if args.images else [args.image])
    ]
    # Validate all input images before loading the models.
    missing_images = [path for path in image_paths if not path.is_file()]

    if missing_images:
        missing = "\n".join(str(path) for path in missing_images)
        raise SystemExit(f"error: image(s) not found:\n{missing}")

    for path in image_paths:
        with Image.open(path) as image:      # a non-image file raises UnidentifiedImageError (see main)
            image.verify()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all five models only once.
    pipeline = UnifiedDemoPipeline(
    device=resolve_device(args.device),
    top_k=args.top_k,
    beam_size=args.beam_size,
    class_names_file=args.class_names,
)

    results_by_sample = {}

    for index, image_path in enumerate(image_paths, start=1):
        image_path = Path(image_path)
        sample_name = f"{index}_{image_path.stem}"

        print(f"\n{'=' * 60}")
        print(f"Processing image {index}/{len(image_paths)}: {image_path}")
        print("=" * 60)

        results = pipeline.run(image_path)
        results_by_sample[sample_name] = results

        # Save colorized image separately.
        colorized_path = (
            output_dir / "colorized" /
            f"{sample_name}_colorized.png"
        )

        colorized_path.parent.mkdir(parents=True, exist_ok=True)
        results["colorization"]["image"].save(colorized_path)

        print(f"\nTop prediction: "
              f"{results['classification']['top_prediction']['species']}")

        print("\nGenerated captions:")
        for model_name in ("show_tell", "attention", "transformer"):
            print(f"{model_name}: {results['captioning'][model_name]}")

        print(f"\nColorized image saved to: {colorized_path}")

    # Generate visualization.
    visualization_path = output_dir / "demo_results.png"

    if len(results_by_sample) == 1:
        results = next(iter(results_by_sample.values()))

        visualize_results(
            results,
            save_path=visualization_path,
            title="Unified Bird Analysis Demo",
            show=not args.no_show,
        )
    else:
        visualize_multiple_results(
            results_by_sample,
            save_path=visualization_path,
            show=not args.no_show,
        )

    print("\nDemo completed successfully!")
    print(f"Results directory: {output_dir.resolve()}")

    return 0

def cmd_evaluate_caption(args) -> int:
    from src.captioning.inference import evaluate_checkpoint, select_decoding

    _reject_classification_only(args, ["class_names"])

    _reject_if_set(
        args,
        ["batch_size", "num_workers"],
        "only apply to classification evaluation.",
    )

    # "auto" is already the default of the evaluation functions.
    device_option = {} if args.device == "auto" else {"device": resolve_device(args.device)}

    if args.select_decoding:
        if args.split is not None:
            raise SystemExit(
                "error: --select-decoding uses val to choose and then "
                "evaluates test; do not pass --split."
            )
        _reject_if_set(
            args,
            ["beam_size", "length_penalty"],
            "cannot be combined with --select-decoding, which chooses them.",
        )

        min_distinct_ratio = (
            args.min_distinct_ratio
            if args.min_distinct_ratio is not None
            else 0.10
        )

        result = select_decoding(
            args.checkpoint,
            min_distinct_ratio=min_distinct_ratio,
            output_dir=args.output_dir,
            **device_option,
        )
        print(json.dumps({"chosen": result["chosen"], "test": result["test"]}, indent=2))
        return 0

    if args.min_distinct_ratio is not None:
        raise SystemExit(
            "error: --min-distinct-ratio requires --select-decoding."
        )

    beam_size = args.beam_size if args.beam_size is not None else 3
    length_penalty = (
        args.length_penalty
        if args.length_penalty is not None
        else 0.0
    )

    result = evaluate_checkpoint(
        args.checkpoint,
        split=args.split or "val",
        beam_size=beam_size,
        output_dir=args.output_dir,
        length_penalty=length_penalty,
        **device_option,
    )
    print(json.dumps(result["metrics"], indent=2))
    return 0


def cmd_tune(args) -> int:
    from src.tuning import run_tuning

    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    run_tuning(config, methods=args.method)
    return 0


def cmd_track(args) -> int:
    from src.tracking import export_summary, log_runs

    for runs_dir in args.runs_dir:
        log_runs(runs_dir, args.tracking_dir, experiment=args.experiment)
    if args.export:
        export_summary(args.tracking_dir, experiment=args.experiment)
    return 0


def cmd_gradcam(args) -> int:
    from src.inference import load_class_names
    from src.models import load_classifier
    from src.visualization.gradcam_examples import generate_gradcam_examples

    device = resolve_device(args.device)
    model, _ = load_classifier(args.checkpoint, name=args.model, device=device)
    class_names = load_class_names(args.class_names)

    val_loader = get_val_loader(args.model, args.batch_size, args.num_workers)
    generate_gradcam_examples(
        model, args.model, val_loader, class_names, args.output_dir,
        num_correct=args.num_correct, num_incorrect=args.num_incorrect,
        device=device,
    )
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli",
                                     description="From Pixels to Language CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_model_args(p, tasks=TASKS):
        p.add_argument("--task", choices=tasks, default="classification")
        p.add_argument("--checkpoint", required=True, help="Path to the trained checkpoint (.pth / .pt) of the selected task")
        p.add_argument("--model", default="resnet18", help="Registered model name")
        p.add_argument("--class-names", default=None,
                       help="Optional JSON list of species names (works offline)")
        p.add_argument("--device", default="auto", help="auto, cpu or cuda")

    def add_caption_decoding_args(p):
        p.add_argument("--beam-size", dest="beam_size", type=positive_int, default=None, help="caption only")
        p.add_argument("--length-penalty", dest="length_penalty", type=float, default=None,
                       help="caption only: beam score / length**alpha (0 = off)")

    train = sub.add_parser("train", help="Train a model from a YAML config")
    train.add_argument("--task", choices=TASKS_WITH_COLORIZATION, default="classification")
    train.add_argument("--config", required=True)
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch-size", dest="batch_size", type=int)
    train.add_argument("--learning-rate", dest="learning_rate", type=float)
    train.add_argument("--weight-decay", dest="weight_decay", type=float)
    train.add_argument("--output-dir", dest="output_dir")
    train.add_argument("--seed", type=int)
    train.add_argument("--decoder", choices=["attention", "show_tell", "transformer"], help="caption only")
    train.add_argument( "--resume", action="store_true", help="caption/colorization only: resume training",)
        # Colorization-specific training options
    train.add_argument(
        "--mode",
        choices=["frozen", "finetune"],
        help="colorization only",
    )
    train.add_argument("--num-workers", type=int, help="colorization only")
    train.add_argument("--decoder-lr", type=float, help="colorization only")
    train.add_argument("--encoder-lr", type=float, help="colorization only")
    train.add_argument(
        "--loss",
        choices=["l1", "mse"],
        help="colorization only",
    )
    train.add_argument(
        "--scheduler",
        choices=["cosine", "none"],
        help="colorization only",
    )
    train.add_argument("--no-amp", action="store_true", help="colorization only")
    train.add_argument("--no-input-skip", action="store_true", help="colorization only")
    train.add_argument("--encoder-checkpoint", help="colorization only")
    train.add_argument("--max-train-batches", type=int, help="colorization only: debug")
    train.add_argument("--max-val-batches", type=int, help="colorization only: debug")
    train.add_argument("--test", action="store_true", help="colorization only: evaluate test after training")
    train.add_argument("--test-only", action="store_true", help="colorization only: evaluate existing checkpoint")
    train.add_argument("--device", help="colorization only: auto, cpu or cuda")
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="Predict the species of one image, caption it (--task caption) "
                                               "or colorize it (--task colorization)")
    add_model_args(predict, TASKS_WITH_COLORIZATION)
    predict.add_argument("--image", required=True)
    predict.add_argument(
    "--output",
    default=None,
    help="colorization only: output image path (default outputs/colorization/prediction.jpg)",
)
    predict.add_argument("--top-k", type=positive_int, default=None, help="classification only (default 5)")
    predict.add_argument("--json", default=None, help="classification only: also save results as JSON")
    add_caption_decoding_args(predict)
    predict.set_defaults(func=cmd_predict)

    evaluate = sub.add_parser("evaluate",
                              help="Metrics, confusion matrix and predictions on the validation split "
                                   "(--task caption: caption metrics on --split val|test)")
    add_model_args(evaluate, TASKS_WITH_CAPTION)
    evaluate.add_argument("--output-dir", default=None,
                          help="Where to save evaluation_metrics.json etc. "
                               "(default: print only)")
    evaluate.add_argument("--batch-size", type=int, default=None)
    evaluate.add_argument("--num-workers", type=int, default=None)
    evaluate.add_argument("--split", choices=["val", "test"], default=None, help="caption only (default val)")
    evaluate.add_argument("--select-decoding", dest="select_decoding", action="store_true",
                          help="caption only: choose greedy / beam 3 / beam 3 + length penalty 0.7 on val "
                               "(best CIDEr-D with distinct-caption ratio >= --min-distinct-ratio), then evaluate test once")
    evaluate.add_argument("--min-distinct-ratio", dest="min_distinct_ratio", type=float, default=None,
                          help="caption only, with --select-decoding")
    add_caption_decoding_args(evaluate)
    evaluate.set_defaults(func=cmd_evaluate)

    tune = sub.add_parser("tune", help="Grid Search and/or Random Search")
    tune.add_argument("--task", choices=TASKS, default="classification")
    tune.add_argument("--config", required=True)
    tune.add_argument("--method", choices=["grid", "random", "both"], default="both")
    tune.add_argument("--output-dir", default=None)
    tune.set_defaults(func=cmd_tune)

    track = sub.add_parser("track", help="Log existing run folders to MLflow")
    track.add_argument("--runs-dir", action="append", required=True,
                       help="Folder to scan for runs (repeat for several folders)")
    track.add_argument("--tracking-dir", default="outputs/mlflow",
                       help="Where mlflow.db and artifacts/ are stored")
    track.add_argument("--experiment", default="classification")
    track.add_argument("--export", action="store_true",
                       help="Also write runs_summary.csv and tracked_runs_curves.png")
    track.set_defaults(func=cmd_track)

    gradcam = sub.add_parser("gradcam",
                             help="Grad-CAM for correct/incorrect validation images")
    add_model_args(gradcam)
    gradcam.add_argument("--output-dir", default="outputs/gradcam")
    gradcam.add_argument("--num-correct", type=int, default=8)
    gradcam.add_argument("--num-incorrect", type=int, default=8)
    gradcam.add_argument("--batch-size", type=int, default=32)
    gradcam.add_argument("--num-workers", type=int, default=0)
    gradcam.set_defaults(func=cmd_gradcam)

    demo = sub.add_parser(
        "demo",
        help="Run the unified classification, colorization and captioning pipeline",
    )

    image_group = demo.add_mutually_exclusive_group(required=True)

    image_group.add_argument(
        "--image",
        help="Path to a single input image",
    )

    image_group.add_argument(
        "--images",
        nargs="+",
        help="Paths to multiple input images",
    )

    demo.add_argument(
        "--output-dir",
        default="outputs/demo",
        help="Directory for generated results",
    )

    demo.add_argument(
        "--device",
        default="auto",
        help="auto, cpu or cuda",
    )

    demo.add_argument(
        "--top-k",
        type=positive_int,
        default=5,
        help="Number of classification predictions",
    )

    demo.add_argument(
        "--beam-size",
        type=positive_int,
        default=3,
        help="Beam size for caption generation",
    )

    demo.add_argument(
        "--class-names",
        default=None,
        help="Optional JSON list of species names (works offline)",
    )

    demo.add_argument(
        "--no-show",
        action="store_true",
        help="Save visualization without displaying it",
    )

    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv=None) -> int:
    from PIL import UnidentifiedImageError

    args = build_parser().parse_args(argv)
    # Wrong paths are user errors: print one clear line instead of a traceback.
    try:
        return args.func(args)
    except FileNotFoundError as error:
        raise SystemExit(f"error: file not found: {error.filename}" if error.filename else f"error: {error}") from error
    except (FileExistsError, UnidentifiedImageError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    sys.exit(main())
