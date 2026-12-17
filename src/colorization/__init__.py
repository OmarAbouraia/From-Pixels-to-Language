"""Milestone 2 image colorization package.

Names are loaded lazily on first access, so importing the package does not
import torch, torchvision, datasets, or matplotlib until they are needed.
"""

from importlib import import_module
from typing import Any

_DATASET_EXPORTS = (
    "ColorizationDataset",
    "GRAYSCALE_WEIGHTS",
    "TEST_DATASET_NAME",
    "create_colorization_loaders",
    "find_grayscale_records",
    "get_colorization_transforms",
    "load_input_size",
    "rgb_to_grayscale",
)

_EVALUATE_EXPORTS = (
    "evaluate_colorization",
    "mae",
    "psnr",
    "save_comparison_grid",
)

_LAZY_MODULES = {
    **{name: ".dataset" for name in _DATASET_EXPORTS},
    **{name: ".evaluate" for name in _EVALUATE_EXPORTS},
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MODULES:
        return getattr(import_module(_LAZY_MODULES[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [*_DATASET_EXPORTS, *_EVALUATE_EXPORTS]
