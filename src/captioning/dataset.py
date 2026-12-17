"""Image-caption Dataset, collate function, and DataLoaders for captioning.

Data sources:

* Training and validation images come from ``Multimodal-Fatima/CUB_train``,
  split by the shared Phase 1 file ``outputs/eda/split_indices.json``.
* Test images are every record of ``Multimodal-Fatima/CUB_test``.

Images follow the Milestone 2 contract: ``float32`` RGB tensors in ``[0, 1]``
with no ImageNet normalization (``VisualEncoder`` normalizes internally). The
Phase 1 transforms in ``src/data/transforms.py`` are reused unchanged.

Batch contract produced by :func:`collate_captions`::

    {
        "image":        FloatTensor [B, 3, H, W], values in [0, 1]
        "captions":     LongTensor  [B, T], <START> ... <END> then <PAD>
        "lengths":      LongTensor  [B], tokens per row incl. <START>/<END>
        "padding_mask": BoolTensor  [B, T], True where captions == PAD_ID
        "references":   list[list[str]], all captions of each image
        "image_ids":    list[int], record index in the source HF split
    }

``T`` is the longest caption in the batch and never exceeds ``max_len``.
Input/target shifting for teacher forcing is left to the model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.data.data_loader import (
    DATASET_NAME as TRAIN_DATASET_NAME,
    _read_split_indices,
    _validate_index_range,
)
from src.data.transforms import get_image_transforms

from .vocabulary import (
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_FREQ,
    PAD_ID,
    Vocabulary,
    split_captions,
)

TEST_DATASET_NAME = "Multimodal-Fatima/CUB_test"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "captioning.yaml"

# src/data/transforms.get_image_transforms() always resizes to 224 x 224.
SUPPORTED_IMAGE_SIZE = 224
MODES = ("train", "eval")

DEFAULT_CONFIG: dict[str, Any] = {
    "train_dataset": TRAIN_DATASET_NAME,
    "test_dataset": TEST_DATASET_NAME,
    "split_file": "outputs/eda/split_indices.json",
    "vocab_path": "outputs/captioning/vocab.json",
    "min_freq": DEFAULT_MIN_FREQ,
    "max_len": DEFAULT_MAX_LEN,
    "batch_size": 32,
    "num_workers": 2,
    "seed": 42,
    "image_size": SUPPORTED_IMAGE_SIZE,
}


# ---------------------------------------------------------------------------
# Dataset.
# ---------------------------------------------------------------------------


def _validate_image(image: Any, source_index: int) -> None:
    """Check the image matches the encoder contract: float32 [3, H, W] in [0, 1]."""
    if not isinstance(image, torch.Tensor):
        raise TypeError(
            f"Image for record {source_index} must be a torch.Tensor after the "
            f"transform, got {type(image).__name__}. Use a transform that ends with ToTensor()."
        )
    if image.dtype != torch.float32:
        raise TypeError(
            f"Image for record {source_index} must be torch.float32, got {image.dtype}."
        )
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(
            f"Image for record {source_index} must have shape [3, H, W], "
            f"got {list(image.shape)}."
        )
    low, high = image.min().item(), image.max().item()
    if low < 0.0 or high > 1.0:
        raise ValueError(
            f"Image for record {source_index} must have values in [0, 1], got "
            f"[{low:.4f}, {high:.4f}]. Do not apply ImageNet normalization in the "
            f"dataset; VisualEncoder normalizes internally."
        )


class CaptionDataset(Dataset):
    """CUB images paired with encoded captions and all reference captions.

    Each sample is a dict:

    * ``image``: ``float32`` tensor ``[3, H, W]`` in ``[0, 1]``.
    * ``caption_ids``: ``LongTensor`` ``[L]`` starting with ``<START>`` and
      ending with ``<END>``, where ``L <= max_len``.
    * ``references``: every non-empty caption of the image, whitespace-trimmed
      but otherwise raw.
    * ``image_id``: the record's index in ``hf_dataset``.

    In ``"train"`` mode one caption is drawn at random on every access with
    :func:`torch.randint`. In the main process it uses the global torch RNG
    (seed it with ``torch.manual_seed``). In DataLoader workers each worker's
    RNG is seeded from the loader's base seed, which comes from the loader's
    ``generator``. In ``"eval"`` mode the first caption is always encoded.

    Args:
        hf_dataset: Indexable dataset whose records have ``"image"`` (PIL
            image) and ``"description"`` (newline-separated captions).
        indices: Record indices to expose, or ``None`` for every record.
        vocab: Vocabulary used to encode captions. The dataset never builds one.
        transform: Image transform producing a float tensor in ``[0, 1]``.
            ``None`` uses the Phase 1 evaluation transform.
        mode: ``"train"`` or ``"eval"``.
        max_len: Maximum caption length including ``<START>``/``<END>``.
            ``None`` uses ``vocab.max_len``.
    """

    def __init__(
        self,
        hf_dataset: Any,
        indices: Iterable[int] | None,
        vocab: Vocabulary,
        transform: Callable[[Any], Any] | None = None,
        mode: str = "train",
        max_len: int | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if not isinstance(vocab, Vocabulary):
            raise TypeError("vocab must be a Vocabulary instance.")

        dataset_length = len(hf_dataset)
        if indices is None:
            indices = range(dataset_length)
        self.indices = list(indices)
        _validate_index_range(self.indices, "Caption dataset", dataset_length)

        if max_len is None:
            max_len = vocab.max_len
        if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 2:
            raise ValueError("max_len must be an int of at least 2.")

        self.dataset = hf_dataset
        self.vocab = vocab
        self.transform = transform if transform is not None else get_image_transforms(training=False)
        self.mode = mode
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        source_index = self.indices[index]
        record = self.dataset[source_index]

        references = [caption.strip() for caption in split_captions(record["description"])]
        if not references:
            raise ValueError(f"Record {source_index} has no non-empty captions.")

        if self.mode == "train":
            choice = int(torch.randint(len(references), (1,)).item())
        else:
            choice = 0
        caption_ids = torch.tensor(
            self.vocab.encode(references[choice], max_len=self.max_len),
            dtype=torch.long,
        )

        image = self.transform(record["image"].convert("RGB"))
        _validate_image(image, source_index)

        return {
            "image": image,
            "caption_ids": caption_ids,
            "references": references,
            "image_id": source_index,
        }


# ---------------------------------------------------------------------------
# Collation.
# ---------------------------------------------------------------------------


def collate_captions(batch: Sequence[Mapping[str, Any]], pad_id: int = PAD_ID) -> dict[str, Any]:
    """Stack images and right-pad caption IDs to the longest caption in the batch.

    Args:
        batch: Samples produced by :class:`CaptionDataset`.
        pad_id: Padding ID. Must match the vocabulary's ``<PAD>`` ID.

    Returns:
        A dict with keys ``image``, ``captions``, ``lengths``,
        ``padding_mask``, ``references``, ``image_ids`` (see module docstring).
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    caption_ids = [item["caption_ids"] for item in batch]
    captions = pad_sequence(caption_ids, batch_first=True, padding_value=pad_id)
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "captions": captions,
        "lengths": torch.tensor([len(ids) for ids in caption_ids], dtype=torch.long),
        "padding_mask": captions == pad_id,
        "references": [list(item["references"]) for item in batch],
        "image_ids": [item["image_id"] for item in batch],
    }


# ---------------------------------------------------------------------------
# Vocabulary from the training split.
# ---------------------------------------------------------------------------


def _descriptions_for(hf_dataset: Any, indices: Sequence[int]) -> list[str]:
    """Return ``description`` values for ``indices`` without decoding images if possible."""
    if "description" in getattr(hf_dataset, "column_names", ()):
        column = list(hf_dataset["description"])
        return [column[index] for index in indices]
    return [hf_dataset[index]["description"] for index in indices]


def build_vocabulary_from_train(
    hf_train: Any,
    train_indices: Sequence[int],
    min_freq: int = DEFAULT_MIN_FREQ,
    max_len: int = DEFAULT_MAX_LEN,
) -> Vocabulary:
    """Build a vocabulary from the captions of the training images only.

    Args:
        hf_train: The ``CUB_train`` dataset.
        train_indices: Training record indices from ``split_indices.json``.
        min_freq: Minimum token count to enter the vocabulary.
        max_len: Default maximum caption length stored with the vocabulary.
    """
    indices = list(train_indices)
    if not indices:
        raise ValueError("train_indices must not be empty.")
    _validate_index_range(indices, "Training", len(hf_train))

    captions = [
        caption
        for description in _descriptions_for(hf_train, indices)
        for caption in split_captions(description)
    ]
    return Vocabulary.build(captions, min_freq=min_freq, max_len=max_len)


# ---------------------------------------------------------------------------
# Configuration and DataLoaders.
# ---------------------------------------------------------------------------


def _resolve_path(path: str | Path) -> Path:
    """Resolve a relative path against the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_captioning_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read the captioning YAML config. Relative paths resolve from the project root."""
    import yaml

    config_path = _resolve_path(path)
    with config_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Captioning config must be a mapping: {config_path}")
    return data


def _resolve_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge ``config`` over the defaults and validate it."""
    config = dict(config or {})
    unknown = set(config).difference(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown captioning config key(s): {', '.join(sorted(unknown))}")
    resolved = {**DEFAULT_CONFIG, **config}

    for key in ("min_freq", "max_len", "batch_size", "num_workers", "seed", "image_size"):
        value = resolved[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Config '{key}' must be an int, got {value!r}.")
    if resolved["batch_size"] <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if resolved["num_workers"] < 0:
        raise ValueError("num_workers cannot be negative.")
    if resolved["image_size"] != SUPPORTED_IMAGE_SIZE:
        raise ValueError(
            f"image_size must be {SUPPORTED_IMAGE_SIZE}: the shared Phase 1 transforms "
            f"(src/data/transforms.py) resize to {SUPPORTED_IMAGE_SIZE} x {SUPPORTED_IMAGE_SIZE}."
        )
    return resolved


def _load_or_build_vocabulary(
    config: Mapping[str, Any], hf_train: Any, train_indices: Sequence[int]
) -> Vocabulary:
    """Load the saved vocabulary, or build it from training captions and save it."""
    vocab_path = _resolve_path(config["vocab_path"])
    if vocab_path.is_file():
        vocab = Vocabulary.load(vocab_path)
        if (vocab.min_freq, vocab.max_len) != (config["min_freq"], config["max_len"]):
            raise ValueError(
                f"Saved vocabulary {vocab_path} has min_freq={vocab.min_freq}, "
                f"max_len={vocab.max_len}, but the config has "
                f"min_freq={config['min_freq']}, max_len={config['max_len']}. "
                f"Delete the file to rebuild it, or fix the config."
            )
        return vocab

    vocab = build_vocabulary_from_train(
        hf_train, train_indices, min_freq=config["min_freq"], max_len=config["max_len"]
    )
    vocab.save(vocab_path)
    return vocab


def create_captioning_loaders(
    config: Mapping[str, Any] | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, Vocabulary]:
    """Create the captioning train, validation, and test DataLoaders.

    The vocabulary is loaded from ``vocab_path`` if it exists. Otherwise it is
    built from training captions only and saved there. Validation and test
    data never influence it.

    Args:
        config: Settings as in ``configs/captioning.yaml`` (see
            :func:`load_captioning_config`). Missing keys use ``DEFAULT_CONFIG``.

    Returns:
        ``(train_loader, val_loader, test_loader, vocab)``. Only the training
        loader shuffles, using a ``torch.Generator`` seeded with ``seed``.
    """
    config = _resolve_config(config)

    train_indices, val_indices = _read_split_indices(_resolve_path(config["split_file"]))

    hf_train = load_dataset(config["train_dataset"], split="train")
    _validate_index_range(train_indices, "Training", len(hf_train))
    _validate_index_range(val_indices, "Validation", len(hf_train))

    vocab = _load_or_build_vocabulary(config, hf_train, train_indices)

    hf_test = load_dataset(config["test_dataset"], split="test")

    max_len = config["max_len"]
    train_dataset = CaptionDataset(
        hf_train, train_indices, vocab,
        transform=get_image_transforms(training=True), mode="train", max_len=max_len,
    )
    val_dataset = CaptionDataset(
        hf_train, val_indices, vocab,
        transform=get_image_transforms(training=False), mode="eval", max_len=max_len,
    )
    test_dataset = CaptionDataset(
        hf_test, None, vocab,
        transform=get_image_transforms(training=False), mode="eval", max_len=max_len,
    )

    generator = torch.Generator()
    generator.manual_seed(config["seed"])
    loader_options = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "collate_fn": collate_captions,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
    return train_loader, val_loader, test_loader, vocab
