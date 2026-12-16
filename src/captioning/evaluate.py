"""Caption evaluation: corpus BLEU-1..4 and ROUGE-L.

Metric configuration (report this together with any scores):

* **Text normalization**, applied identically to hypotheses and references
  (:func:`normalize_for_metrics`):

  1. ``<PAD>``, ``<START>``, and ``<END>`` are removed. ``<UNK>`` is kept as
     the token ``"<UNK>"``. References never contain it, so it never matches.
  2. The remaining text is tokenized with ``src.captioning.vocabulary.tokenize``
     (``TOKENIZER_VERSION`` ``candidate_a_v2``): lowercase, whitespace
     collapsed, curly apostrophe mapped to ``'``, contractions kept together
     (``bird's``), hyphenated words split.
  3. Punctuation-only tokens (``,`` ``.`` ``-`` ``!`` ...) are dropped.

  The vocabulary is **not** applied to references: a reference word outside
  the vocabulary stays as itself, so a model cannot score a match by
  predicting ``<UNK>``.

* **BLEU**: ``nltk.translate.bleu_score.corpus_bleu`` at corpus level, all
  references of each image used together. ``bleu_n`` is cumulative BLEU-n
  with uniform weights ``(1/n, ..., 1/n)``. NLTK's default brevity penalty
  (closest reference length) applies. No smoothing by default: if a corpus
  has no matching n-grams of some order, BLEU of that and higher orders is
  effectively 0 (NLTK returns about 1e-78, or exactly 0 if not even a unigram
  matches).
  Optional smoothing: an NLTK ``SmoothingFunction`` method name such as
  ``"method1"``.

* **ROUGE-L**: ``rouge_score.rouge_scorer.RougeScorer(["rougeL"],
  use_stemmer=False)`` with a whitespace tokenizer over the normalized
  tokens, so ROUGE-L and BLEU see exactly the same tokens (rouge-score's own
  tokenizer would split ``bird's`` and rewrite ``<UNK>``). Per hypothesis:
  the maximum F1 (``fmeasure``) over its references. Reported value: the
  mean over hypotheses.

* All scores are in ``[0, 1]``.
"""

from __future__ import annotations

import json
import random
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

from .vocabulary import END_TOKEN, PAD_TOKEN, START_TOKEN, UNK_TOKEN, Vocabulary, tokenize

BLEU_ORDERS = (1, 2, 3, 4)

METRIC_CONFIG: dict[str, Any] = {
    "normalization": (
        "drop <PAD>/<START>/<END>, keep <UNK>; vocabulary.tokenize "
        "(candidate_a_v2); drop punctuation-only tokens"
    ),
    "bleu": "nltk corpus_bleu, cumulative BLEU-1..4, uniform weights, all references, no smoothing by default",
    "rouge_l": "rouge-score rougeL F1, whitespace tokenizer on normalized tokens, no stemming, max over references, mean over hypotheses",
}

_DROPPED_SPECIALS = {PAD_TOKEN, START_TOKEN, END_TOKEN}
_SPECIAL_PATTERN = re.compile(
    "(" + "|".join(re.escape(t) for t in (PAD_TOKEN, UNK_TOKEN, START_TOKEN, END_TOKEN)) + ")"
)
_PUNCTUATION_ONLY = re.compile(r"[^\w\s]+")


class _WhitespaceTokenizer:
    """Tokenizer for rouge-score: the input is already normalized and space-joined."""

    def tokenize(self, text: str) -> list[str]:
        return text.split()


# ---------------------------------------------------------------------------
# Normalization and validation.
# ---------------------------------------------------------------------------


def normalize_for_metrics(text: str) -> list[str]:
    """Turn a caption into the token list used by every metric.

    Example:
        >>> normalize_for_metrics("<START> A bird's red-blue <UNK>, beak! <END>")
        ['a', "bird's", 'red', 'blue', '<UNK>', 'beak']
    """
    if not isinstance(text, str):
        raise TypeError(f"Caption must be a str, got {type(text).__name__}.")

    tokens: list[str] = []
    for piece in _SPECIAL_PATTERN.split(text):
        if piece in _DROPPED_SPECIALS or not piece:
            continue
        if piece == UNK_TOKEN:
            tokens.append(UNK_TOKEN)
            continue
        tokens.extend(t for t in tokenize(piece) if not _PUNCTUATION_ONLY.fullmatch(t))
    return tokens


def _validate(hypotheses: Sequence[str], references: Sequence[Sequence[str]]) -> None:
    if isinstance(hypotheses, str) or not isinstance(hypotheses, Sequence):
        raise TypeError("hypotheses must be a list of strings.")
    if isinstance(references, str) or not isinstance(references, Sequence):
        raise TypeError("references must be a list of lists of strings.")
    if len(hypotheses) != len(references):
        raise ValueError(
            f"Got {len(hypotheses)} hypotheses but {len(references)} reference lists."
        )
    if not hypotheses:
        raise ValueError("At least one hypothesis is required.")
    for index, refs in enumerate(references):
        if isinstance(refs, str) or not isinstance(refs, Sequence):
            raise TypeError(f"references[{index}] must be a list of strings, not {type(refs).__name__}.")
        if not refs:
            raise ValueError(f"references[{index}] is empty; every hypothesis needs at least one reference.")


# ---------------------------------------------------------------------------
# Metrics.
# ---------------------------------------------------------------------------


def compute_bleu(
    hypotheses: Sequence[str],
    references: Sequence[Sequence[str]],
    smoothing: str | None = None,
) -> dict[str, float]:
    """Corpus-level cumulative BLEU-1..4.

    Args:
        hypotheses: One generated caption per image.
        references: All reference captions per image, aligned with ``hypotheses``.
        smoothing: ``None`` (default) or an NLTK ``SmoothingFunction`` method
            name, e.g. ``"method1"``.

    Returns:
        ``{"bleu_1": ..., "bleu_2": ..., "bleu_3": ..., "bleu_4": ...}``.
    """
    _validate(hypotheses, references)

    smoothing_function = None
    if smoothing is not None:
        if isinstance(smoothing, str) and smoothing.startswith("method"):
            smoothing_function = getattr(SmoothingFunction(), smoothing, None)
        if not callable(smoothing_function):
            raise ValueError(f"Unknown smoothing {smoothing!r}; use e.g. 'method1'..'method7'.")

    hyp_tokens = [normalize_for_metrics(h) for h in hypotheses]
    ref_tokens = [[normalize_for_metrics(r) for r in refs] for refs in references]

    scores: dict[str, float] = {}
    for n in BLEU_ORDERS:
        with warnings.catch_warnings():
            # NLTK warns when an n-gram order has no matches; the score is then 0
            # (documented above).
            warnings.simplefilter("ignore", UserWarning)
            score = corpus_bleu(
                ref_tokens,
                hyp_tokens,
                weights=tuple(1.0 / n for _ in range(n)),
                smoothing_function=smoothing_function,
            )
        scores[f"bleu_{n}"] = float(score)
    return scores


def compute_rouge_l(
    hypotheses: Sequence[str],
    references: Sequence[Sequence[str]],
) -> dict[str, float]:
    """Mean over hypotheses of the best ROUGE-L F1 against any reference.

    Returns:
        ``{"rouge_l": ...}``.
    """
    _validate(hypotheses, references)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False, tokenizer=_WhitespaceTokenizer())

    total = 0.0
    for hypothesis, refs in zip(hypotheses, references):
        hyp_text = " ".join(normalize_for_metrics(hypothesis))
        total += max(
            scorer.score(" ".join(normalize_for_metrics(ref)), hyp_text)["rougeL"].fmeasure
            for ref in refs
        )
    return {"rouge_l": total / len(hypotheses)}


def evaluate_captions(
    hypotheses: Sequence[str],
    references: Sequence[Sequence[str]],
    smoothing: str | None = None,
) -> dict[str, float | int]:
    """Compute BLEU-1..4 and ROUGE-L for aligned hypotheses and references.

    Returns:
        ``{"bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_l", "n_samples"}``.
    """
    _validate(hypotheses, references)
    return {
        **compute_bleu(hypotheses, references, smoothing=smoothing),
        **compute_rouge_l(hypotheses, references),
        "n_samples": len(hypotheses),
    }


# ---------------------------------------------------------------------------
# Model-facing helpers.
# ---------------------------------------------------------------------------


def evaluate_loader(
    generate_fn: Callable[[torch.Tensor], Iterable[Iterable[int]]],
    loader: Iterable[Mapping[str, Any]],
    vocab: Vocabulary,
    max_batches: int | None = None,
    smoothing: str | None = None,
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    """Generate captions for a captioning loader and score them.

    This is the only function that calls a model, and only through
    ``generate_fn``, so this package does not depend on the decoder code.

    Args:
        generate_fn: Takes the batch's ``image`` tensor ``[B, 3, H, W]`` (on
            CPU; move it to the model's device inside the function) and
            returns ``B`` token-ID sequences (lists or tensor rows). Each is
            decoded with ``vocab.decode``, which stops at ``<END>`` and drops
            ``<PAD>``/``<START>``.
        loader: Yields batches from ``collate_captions`` (needs ``image``,
            ``image_ids``, ``references``).
        vocab: The vocabulary the model was trained with.
        max_batches: Stop after this many batches (``None`` = all).
        smoothing: Passed to :func:`compute_bleu`.

    Returns:
        ``(metrics, records)`` where each record is
        ``{"image_id", "generated", "references"}``.
    """
    if max_batches is not None and (isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches < 1):
        raise ValueError("max_batches must be None or a positive int.")

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            outputs = list(generate_fn(batch["image"]))
            if len(outputs) != len(batch["image_ids"]):
                raise ValueError(
                    f"generate_fn returned {len(outputs)} sequences for a batch of "
                    f"{len(batch['image_ids'])} images."
                )
            for image_id, token_ids, references in zip(batch["image_ids"], outputs, batch["references"]):
                records.append({
                    "image_id": image_id,
                    "generated": vocab.decode(token_ids),
                    "references": list(references),
                })

    if not records:
        raise ValueError("The loader produced no batches to evaluate.")
    metrics = evaluate_captions(
        [r["generated"] for r in records],
        [r["references"] for r in records],
        smoothing=smoothing,
    )
    return metrics, records


def save_examples(
    records: Sequence[Mapping[str, Any]],
    path: str | Path,
    n: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Save a reproducible random sample of records as JSON for qualitative review.

    Args:
        records: Output of :func:`evaluate_loader`.
        path: Destination ``.json`` file; parent directories are created.
        n: Number of examples (all records if fewer).
        seed: Seed for the sample.

    Returns:
        The saved examples.
    """
    if n < 1:
        raise ValueError("n must be at least 1.")
    chosen = random.Random(seed).sample(list(records), min(n, len(records)))
    examples = [dict(record) for record in chosen]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "n_examples": len(examples), "metric_config": METRIC_CONFIG, "examples": examples}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return examples
