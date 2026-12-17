"""Milestone 2 image captioning package.

Vocabulary names are imported eagerly and have no torch dependency. Dataset
and evaluation names are loaded lazily on first access, so
``import src.captioning.vocabulary`` does not import torch, datasets, nltk,
or rouge-score.
"""

from importlib import import_module
from typing import Any

from .vocabulary import (
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_FREQ,
    END_ID,
    END_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    START_ID,
    START_TOKEN,
    TOKENIZER_VERSION,
    UNK_ID,
    UNK_TOKEN,
    Vocabulary,
    normalize_caption,
    split_captions,
    tokenize,
)

_DATASET_EXPORTS = (
    "CaptionDataset",
    "TEST_DATASET_NAME",
    "build_vocabulary_from_train",
    "collate_captions",
    "create_captioning_loaders",
    "load_captioning_config",
)

_EVALUATE_EXPORTS = (
    "METRIC_CONFIG",
    "compute_bleu",
    "compute_cider",
    "compute_diversity",
    "compute_grounding_gap",
    "compute_rouge_l",
    "evaluate_captions",
    "evaluate_loader",
    "normalize_for_metrics",
    "save_examples",
)

_LAZY_MODULES = {
    **{name: ".dataset" for name in _DATASET_EXPORTS},
    **{name: ".evaluate" for name in _EVALUATE_EXPORTS},
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MODULES:
        return getattr(import_module(_LAZY_MODULES[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_MAX_LEN",
    "DEFAULT_MIN_FREQ",
    "END_ID",
    "END_TOKEN",
    "PAD_ID",
    "PAD_TOKEN",
    "SPECIAL_TOKENS",
    "START_ID",
    "START_TOKEN",
    "TOKENIZER_VERSION",
    "UNK_ID",
    "UNK_TOKEN",
    "Vocabulary",
    "normalize_caption",
    "split_captions",
    "tokenize",
    *_DATASET_EXPORTS,
    *_EVALUATE_EXPORTS,
]
