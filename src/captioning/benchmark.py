"""Benchmark our captioning models against a published open-source captioner.

Fair comparison with the numbers in ``docs/Milestone_2/README_TRANSFORMER_BRANCH.md`` §8:

* same split: every one of the 5,794 images of ``Multimodal-Fatima/CUB_test``;
* same references: all captions of each image (``split_captions``), raw;
* same metric code: ``evaluate.evaluate_captions`` and ``compute_grounding_gap``
  (identical normalization, BLEU, ROUGE-L, CIDEr-D, diversity, novelty);
* same decoding: greedy (beam size 1), as used for our reported numbers.

CIDEr-D takes its IDF weights from the evaluated set, so only a run on the full
test split can be compared with our reported CIDEr. ``--num-images`` is for
quick checks only.

Reference model: BLIP base, Li et al., "BLIP: Bootstrapping Language-Image
Pre-training for Unified Vision-Language Understanding and Generation", ICML
2022; checkpoint ``Salesforce/blip-image-captioning-base`` (BSD-3), pre-trained
on 129M image-text pairs and fine-tuned for captioning on COCO. It has never
seen CUB captions. It is run twice:

* ``blip_base``: unconditional captioning (its default use);
* ``blip_base_prompted``: conditional captioning with the text prefix
  ``"this bird has"``, which the model then continues (a documented BLIP
  feature). This isolates "style mismatch" from "visual understanding".

Run (GPU strongly recommended; on CPU expect several hours)::

    pip install transformers
    python -m src.captioning.benchmark --device auto
    python -m src.captioning.benchmark --num-images 64      # quick check only

Generation is saved incrementally, so an interrupted run continues where it
stopped when started again with the same ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from .evaluate import compute_grounding_gap, evaluate_captions
from .vocabulary import split_captions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "captioning" / "benchmark"
TEST_DATASET = "Multimodal-Fatima/CUB_test"
TRAIN_DATASET = "Multimodal-Fatima/CUB_train"
SPLIT_FILE = PROJECT_ROOT / "outputs" / "eda" / "split_indices.json"
BLIP_CHECKPOINT = "Salesforce/blip-image-captioning-base"
MAX_NEW_TOKENS = 30

VARIANTS: dict[str, str | None] = {
    "blip_base": None,
    "blip_base_prompted": "this bird has",
}

# Our models on the full test split, greedy decoding
# (docs/Milestone_2/README_TRANSFORMER_BRANCH.md §8; evaluation JSONs hold full precision).
TEAM_REPORTED: dict[str, dict[str, float]] = {
    "show_and_tell": {"bleu_1": 0.9038, "bleu_2": 0.7789, "bleu_3": 0.6460, "bleu_4": 0.5245,
                      "rouge_l": 0.6248, "cider": 0.5026, "grounding_gap": 0.2993,
                      "distinct_captions_ratio": 0.0692, "vocab_used": 51, "novelty": 0.6790,
                      "avg_length": 13.68},
    "attention_lstm": {"bleu_1": 0.8930, "bleu_2": 0.7555, "bleu_3": 0.6124, "bleu_4": 0.4806,
                       "rouge_l": 0.5980, "cider": 0.4150, "grounding_gap": 0.2561,
                       "distinct_captions_ratio": 0.1237, "vocab_used": 62, "novelty": 0.8279,
                       "avg_length": 13.96},
    "transformer": {"bleu_1": 0.8863, "bleu_2": 0.7566, "bleu_3": 0.6186, "bleu_4": 0.4899,
                    "rouge_l": 0.6067, "cider": 0.4330, "grounding_gap": 0.2841,
                    "distinct_captions_ratio": 0.2097, "vocab_used": 84, "novelty": 0.6538,
                    "avg_length": 13.33},
}


# --- data ----------------------------------------------------------------------
def load_test_split():
    from datasets import load_dataset

    return load_dataset(TEST_DATASET, split="test")


def test_references(hf_test, positions: list[int]) -> list[list[str]]:
    column = hf_test["description"]
    return [[c.strip() for c in split_captions(column[p])] for p in positions]


def train_captions() -> list[str]:
    """Raw captions of our training split (for the novelty metric)."""
    from datasets import load_dataset

    from src.data.data_loader import _read_split_indices

    train_indices, _ = _read_split_indices(SPLIT_FILE)
    column = load_dataset(TRAIN_DATASET, split="train")["description"]
    return [c for i in train_indices for c in split_captions(column[i])]


# --- model ---------------------------------------------------------------------
def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_blip(device: torch.device):
    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained(BLIP_CHECKPOINT)
    # float32 on every device, so a GPU run reproduces the CPU captions.
    dtype = torch.float32
    # The hub repo ships pytorch_model.bin (loaded by transformers with
    # torch.load(weights_only=True)); skip the safetensors lookup, which can stall.
    model = BlipForConditionalGeneration.from_pretrained(BLIP_CHECKPOINT, torch_dtype=dtype,
                                                         use_safetensors=False)
    return processor, model.to(device).eval()


@torch.no_grad()
def blip_captions(processor, model, images: list, prompt: str | None) -> list[str]:
    """Greedy BLIP captions (beam size 1, no sampling), the same decoding as ours."""
    inputs = processor(images=images, text=[prompt] * len(images) if prompt else None,
                       return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    output = model.generate(**inputs, num_beams=1, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
    return [c.strip() for c in processor.batch_decode(output, skip_special_tokens=True)]


# --- generation with resume ----------------------------------------------------
def _read_done(path: Path) -> dict[int, str]:
    done: dict[int, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[int(row["image_id"])] = row["generated"]
    return done


def generate_variant(hf_test, positions: list[int], processor, model, prompt: str | None,
                     path: Path, batch_size: int) -> list[str]:
    done = _read_done(path)
    todo = [p for p in positions if p not in done]
    start = time.time()
    with path.open("a", encoding="utf8") as fh:
        for b in range(0, len(todo), batch_size):
            batch = todo[b:b + batch_size]
            images = [hf_test[p]["image"].convert("RGB") for p in batch]
            for p, caption in zip(batch, blip_captions(processor, model, images, prompt)):
                done[p] = caption
                fh.write(json.dumps({"image_id": p, "generated": caption}) + "\n")
            fh.flush()
            print(f"  {path.stem}: {len(done)}/{len(positions)} images, {time.time() - start:.0f}s", flush=True)
    return [done[p] for p in positions]


# --- scoring -------------------------------------------------------------------
def score(hypotheses: list[str], references: list[list[str]], train: list[str] | None) -> dict[str, Any]:
    metrics = evaluate_captions(hypotheses, references, train_captions=train)
    gap = compute_grounding_gap(hypotheses, references)
    metrics["cider_shuffled"] = gap["cider_shuffled"]
    metrics["grounding_gap"] = gap["grounding_gap"]
    return metrics


def run(num_images: int | None, batch_size: int, device: str, out_dir: Path,
        variants: list[str]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_test = load_test_split()
    positions = list(range(len(hf_test)))
    if num_images:
        positions = positions[:: max(1, len(positions) // num_images)][:num_images]
    full = len(positions) == len(hf_test)
    references = test_references(hf_test, positions)

    dev = resolve_device(device)
    processor, model = load_blip(dev)
    train = train_captions()

    results: dict[str, Any] = {
        "num_images": len(positions), "full_test_split": full, "decoding": "greedy",
        "device": str(dev), "blip_checkpoint": BLIP_CHECKPOINT, "models": {},
        "team_reported_full_test_greedy": TEAM_REPORTED,
    }
    for name in variants:
        captions_path = out_dir / f"{name}_captions{'' if full else f'_{len(positions)}'}.jsonl"
        hypotheses = generate_variant(hf_test, positions, processor, model, VARIANTS[name],
                                      captions_path, batch_size)
        results["models"][name] = {"prompt": VARIANTS[name], **score(hypotheses, references, train)}
        results["models"][name]["examples"] = [
            {"image_id": positions[i], "generated": hypotheses[i], "reference": references[i][0]}
            for i in range(0, len(positions), max(1, len(positions) // 8))
        ][:8]
    name = "benchmark_results.json" if full else f"benchmark_results_{len(positions)}.json"
    (out_dir / name).write_text(json.dumps(results, indent=2), encoding="utf8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-images", type=int, default=0,
                        help="0 = full test split (required for comparable CIDEr)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    results = run(args.num_images or None, args.batch_size, args.device, args.out_dir, args.variants)
    for name, m in results["models"].items():
        print(f"{name}: BLEU-4 {m['bleu_4']:.4f}  ROUGE-L {m['rouge_l']:.4f}  CIDEr {m['cider']:.4f}  "
              f"gap {m['grounding_gap']:.4f}  distinct {m['distinct_captions_ratio']:.3f}")


if __name__ == "__main__":
    main()
