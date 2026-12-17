"""Grayscale/RGB pair Dataset and DataLoaders for image colorization.

Data sources:

* Training and validation images come from ``Multimodal-Fatima/CUB_train``,
  split by the shared Phase 1 file ``outputs/eda/split_indices.json``
  (4,795 train / 1,198 validation; the duplicate record excluded there stays
  excluded).
* Test images are every record of ``Multimodal-Fatima/CUB_test``.

Pairing strategy: the transform runs once on the RGB image, and the grayscale
input is computed from the *transformed* RGB tensor. Both tensors therefore
always share the same flip/resize, with no RNG synchronization needed.

Grayscale formula (ITU-R BT.601 luma, applied to ``[0, 1]`` float RGB)::

    gray = 0.299 * R + 0.587 * G + 0.114 * B

This is not bit-identical to ``PIL.Image.convert("L")``, which rounds to
8-bit integers; the tests check against the formula above.

Sample contract (``docs/Milestone_2/interface_contracts.md`` section 3.1)::

    {
        "grayscale": FloatTensor [1, H, W], values in [0, 1]   (model input)
        "rgb":       FloatTensor [3, H, W], values in [0, 1]   (target)
    }

Batches from the DataLoaders are ``{"grayscale": [B, 1, H, W], "rgb":
[B, 3, H, W]}``. No ImageNet normalization is applied anywhere here:
``VisualEncoder`` normalizes its input internally, and the RGB target must
stay in ``[0, 1]``. This module does not import or load the encoder.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.data_loader import (
    DATASET_NAME as TRAIN_DATASET_NAME,
    _read_split_indices,
    _validate_index_range,
)

TEST_DATASET_NAME = "Multimodal-Fatima/CUB_test"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHARED_CONFIG_PATH = PROJECT_ROOT / "configs" / "milestone_2.yaml"
DEFAULT_SPLIT_FILE = "outputs/eda/split_indices.json"

# BT.601 luma weights; they sum to 1, so [0, 1] RGB maps to [0, 1] gray.
GRAYSCALE_WEIGHTS = (0.299, 0.587, 0.114)


# ---------------------------------------------------------------------------
# Transforms and grayscale conversion.
# ---------------------------------------------------------------------------


def get_colorization_transforms(training: bool, image_size: int) -> Callable[[Any], torch.Tensor]:
    """Return the RGB transform: PIL image -> float32 ``[3, S, S]`` in ``[0, 1]``.

    Training adds a random horizontal flip only. Rotation is left out because
    its black fill corners would become part of the colour target, and colour
    jitter is left out because it would change the ground truth.
    """
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
        raise ValueError(f"image_size must be a positive int, got {image_size!r}.")

    steps: list[Any] = []
    if training:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    steps.extend([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    return transforms.Compose(steps)


def rgb_to_grayscale(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB in ``[0, 1]`` to single-channel luma with the BT.601 weights.

    Accepts ``[3, H, W]`` or ``[B, 3, H, W]`` and returns ``[1, H, W]`` or
    ``[B, 1, H, W]`` with the same dtype, clamped to ``[0, 1]``.
    """
    if rgb.ndim not in (3, 4) or rgb.shape[-3] != 3:
        raise ValueError(f"Expected [3, H, W] or [B, 3, H, W], got {list(rgb.shape)}.")
    weights = torch.tensor(GRAYSCALE_WEIGHTS, dtype=rgb.dtype, device=rgb.device)
    gray = torch.tensordot(rgb, weights, dims=([rgb.ndim - 3], [0])).unsqueeze(-3)
    return gray.clamp_(0.0, 1.0)


def _check_rgb(rgb: Any, source_index: int) -> None:
    """Check the transformed image is a float32 ``[3, H, W]`` tensor in ``[0, 1]``."""
    if not isinstance(rgb, torch.Tensor):
        raise TypeError(
            f"Image for record {source_index} must be a torch.Tensor after the "
            f"transform, got {type(rgb).__name__}. Use a transform that ends with ToTensor()."
        )
    if rgb.dtype != torch.float32:
        raise TypeError(f"Image for record {source_index} must be torch.float32, got {rgb.dtype}.")
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(
            f"Image for record {source_index} must have shape [3, H, W], got {list(rgb.shape)}."
        )
    low, high = rgb.min().item(), rgb.max().item()
    if low < 0.0 or high > 1.0:
        raise ValueError(
            f"Image for record {source_index} must have values in [0, 1], got "
            f"[{low:.4f}, {high:.4f}]. Do not apply ImageNet normalization in the dataset."
        )


# ---------------------------------------------------------------------------
# Dataset.
# ---------------------------------------------------------------------------


class ColorizationDataset(Dataset):
    """CUB images as ``{"grayscale": [1, H, W], "rgb": [3, H, W]}`` pairs.

    Args:
        hf_dataset: Indexable dataset whose records have an ``"image"`` PIL image.
        indices: Record indices to expose, or ``None`` for every record.
        transform: RGB transform producing float32 ``[3, H, W]`` in ``[0, 1]``.
            ``None`` uses the deterministic evaluation transform at 224 x 224.
    """

    def __init__(
        self,
        hf_dataset: Any,
        indices: Iterable[int] | None = None,
        transform: Callable[[Any], torch.Tensor] | None = None,
    ) -> None:
        dataset_length = len(hf_dataset)
        self.indices = list(range(dataset_length) if indices is None else indices)
        _validate_index_range(self.indices, "Colorization dataset", dataset_length)

        self.dataset = hf_dataset
        self.transform = (
            transform if transform is not None
            else get_colorization_transforms(training=False, image_size=224)
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        source_index = self.indices[index]
        image = self.dataset[source_index]["image"].convert("RGB")

        rgb = self.transform(image)
        _check_rgb(rgb, source_index)
        return {"grayscale": rgb_to_grayscale(rgb), "rgb": rgb}


def find_grayscale_records(
    hf_dataset: Any,
    indices: Iterable[int] | None = None,
    tolerance: int = 0,
) -> list[int]:
    """Return record indices whose original image carries no colour.

    A record counts as grayscale if its source mode is ``"L"``/``"LA"``/``"1"``
    or, after ``convert("RGB")``, every pixel has
    ``max(R, G, B) - min(R, G, B) <= tolerance``. Such images give a colourless
    target. They are reported for inspection only; the dataset keeps them so
    the shared split is unchanged.
    """
    import numpy as np

    found = []
    for index in range(len(hf_dataset)) if indices is None else indices:
        image = hf_dataset[index]["image"]
        if image.mode in ("L", "LA", "1"):
            found.append(index)
            continue
        pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
        if int((pixels.max(axis=2) - pixels.min(axis=2)).max()) <= tolerance:
            found.append(index)
    return found


# ---------------------------------------------------------------------------
# Configuration and DataLoaders.
# ---------------------------------------------------------------------------


def _resolve_path(path: str | Path) -> Path:
    """Resolve a relative path against the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_input_size(config_path: str | Path = SHARED_CONFIG_PATH) -> int:
    """Read ``encoder.input_size`` from the shared Milestone 2 config."""
    import yaml

    config_path = _resolve_path(config_path)
    with config_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    try:
        size = data["encoder"]["input_size"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{config_path} has no 'encoder.input_size' setting.") from error
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"'encoder.input_size' must be a positive int, got {size!r}.")
    return size


def create_colorization_loaders(
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int | None = None,
    split_file: str | Path = DEFAULT_SPLIT_FILE,
    config_path: str | Path = SHARED_CONFIG_PATH,
    seed: int = 42,
    include_test: bool = True,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """Create the colorization train, validation, and test DataLoaders.

    Args:
        batch_size: Images per batch.
        num_workers: DataLoader worker processes.
        image_size: Square side length. ``None`` reads ``encoder.input_size``
            from ``config_path`` (``configs/milestone_2.yaml``).
        split_file: Phase 1 train/validation split, relative to the project root.
        config_path: Shared Milestone 2 config.
        seed: Seeds the training loader's shuffle generator.
        include_test: Load ``CUB_test`` for the test loader. When ``False`` the
            third return value is ``None`` and the test set is not downloaded.
        pin_memory: Passed to every DataLoader (useful on a CUDA machine).

    Returns:
        ``(train_loader, val_loader, test_loader)``. Only the training loader
        shuffles and flips; validation and test are deterministic.
    """
    from datasets import load_dataset

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive int.")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative int.")
    if image_size is None:
        image_size = load_input_size(config_path)

    train_indices, val_indices = _read_split_indices(_resolve_path(split_file))

    hf_train = load_dataset(TRAIN_DATASET_NAME, split="train")
    _validate_index_range(train_indices, "Training", len(hf_train))
    _validate_index_range(val_indices, "Validation", len(hf_train))

    eval_transform = get_colorization_transforms(training=False, image_size=image_size)
    train_dataset = ColorizationDataset(
        hf_train, train_indices,
        transform=get_colorization_transforms(training=True, image_size=image_size),
    )
    val_dataset = ColorizationDataset(hf_train, val_indices, transform=eval_transform)

    generator = torch.Generator()
    generator.manual_seed(seed)
    options = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": pin_memory}

    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **options)
    val_loader = DataLoader(val_dataset, shuffle=False, **options)

    test_loader = None
    if include_test:
        hf_test = load_dataset(TEST_DATASET_NAME, split="test")
        test_dataset = ColorizationDataset(hf_test, None, transform=eval_transform)
        test_loader = DataLoader(test_dataset, shuffle=False, **options)

    return train_loader, val_loader, test_loader
