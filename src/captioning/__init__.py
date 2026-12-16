"""Milestone 2 image captioning package.

Vocabulary names are imported eagerly and have no torch dependency. Dataset
names are loaded lazily on first access, so ``import src.captioning.vocabulary``
does not import torch or datasets.
"""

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


def __getattr__(name: str) -> Any:
    if name in _DATASET_EXPORTS:
        from . import dataset

        return getattr(dataset, name)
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
]
