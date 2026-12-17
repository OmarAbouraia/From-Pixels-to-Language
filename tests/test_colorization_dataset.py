"""Tests for src/colorization/dataset.py with a mocked Hugging Face dataset (no downloads)."""

import json
from unittest.mock import patch

import pytest
import torch
from PIL import Image

from src.colorization import dataset as color_data
from src.colorization.dataset import (
    GRAYSCALE_WEIGHTS,
    TEST_DATASET_NAME,
    TRAIN_DATASET_NAME,
    ColorizationDataset,
    create_colorization_loaders,
    find_grayscale_records,
    get_colorization_transforms,
    load_input_size,
    rgb_to_grayscale,
)


def _asymmetric_image(index, size=(20, 16)):
    """RGB image whose left and right halves differ, so a flip is detectable."""
    image = Image.new("RGB", size, ((index * 40) % 256, 30, 200))
    for x in range(size[0] // 2):
        for y in range(size[1]):
            image.putpixel((x, y), (250, (index * 25) % 256, 10))
    return image


class FakeHFDataset:
    """Minimal stand-in for a Hugging Face CUB split."""

    def __init__(self, length, grayscale_indices=()):
        self.length = length
        self.grayscale_indices = set(grayscale_indices)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if index in self.grayscale_indices:
            image = Image.new("L", (20, 16), 120)
        else:
            image = _asymmetric_image(index)
        return {"image": image, "label": index % 200, "description": "a bird"}


@pytest.fixture
def split_file(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train_indices": [0, 1, 2, 3], "val_indices": [4, 5]}))
    return path


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "milestone_2.yaml"
    path.write_text("encoder:\n  checkpoint_path: x.pth\n  input_size: 32\n")
    return path


# ---------------------------------------------------------------------------
# Grayscale conversion.
# ---------------------------------------------------------------------------


def test_grayscale_weights_sum_to_one():
    assert sum(GRAYSCALE_WEIGHTS) == pytest.approx(1.0)


def test_rgb_to_grayscale_matches_formula_single_and_batched():
    rgb = torch.rand(2, 3, 5, 7)
    expected = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).unsqueeze(1)

    batched = rgb_to_grayscale(rgb)
    single = rgb_to_grayscale(rgb[0])

    assert batched.shape == (2, 1, 5, 7)
    assert single.shape == (1, 5, 7)
    assert torch.allclose(batched, expected, atol=1e-6)
    assert torch.allclose(single, expected[0], atol=1e-6)


def test_rgb_to_grayscale_keeps_range_and_pure_colours():
    assert torch.allclose(rgb_to_grayscale(torch.ones(3, 2, 2)), torch.ones(1, 2, 2))
    assert torch.equal(rgb_to_grayscale(torch.zeros(3, 2, 2)), torch.zeros(1, 2, 2))
    red = torch.zeros(3, 1, 1)
    red[0] = 1.0
    assert rgb_to_grayscale(red).item() == pytest.approx(0.299)


def test_rgb_to_grayscale_rejects_wrong_channels():
    with pytest.raises(ValueError):
        rgb_to_grayscale(torch.rand(1, 4, 4))


# ---------------------------------------------------------------------------
# Transforms.
# ---------------------------------------------------------------------------


def test_eval_transform_is_deterministic_resize_to_tensor():
    transform = get_colorization_transforms(training=False, image_size=32)
    image = _asymmetric_image(1)
    first, second = transform(image), transform(image)
    assert first.shape == (3, 32, 32)
    assert first.dtype == torch.float32
    assert torch.equal(first, second)


def test_train_transform_only_flips():
    transform = get_colorization_transforms(training=True, image_size=32)
    reference = get_colorization_transforms(training=False, image_size=32)(_asymmetric_image(2))
    seen = set()
    torch.manual_seed(0)
    for _ in range(40):
        out = transform(_asymmetric_image(2))
        if torch.equal(out, reference):
            seen.add("plain")
        elif torch.equal(out, reference.flip(-1)):
            seen.add("flipped")
        else:
            pytest.fail("Training transform changed the image beyond a horizontal flip.")
    assert seen == {"plain", "flipped"}


@pytest.mark.parametrize("bad_size", [0, -1, 2.5, True, None])
def test_transforms_reject_bad_size(bad_size):
    with pytest.raises(ValueError):
        get_colorization_transforms(training=False, image_size=bad_size)


# ---------------------------------------------------------------------------
# Dataset.
# ---------------------------------------------------------------------------


def test_sample_follows_contract():
    dataset = ColorizationDataset(
        FakeHFDataset(3), [0, 2], get_colorization_transforms(training=False, image_size=24)
    )
    sample = dataset[1]

    assert len(dataset) == 2
    assert set(sample) == {"grayscale", "rgb"}
    assert sample["grayscale"].shape == (1, 24, 24)
    assert sample["rgb"].shape == (3, 24, 24)
    for tensor in sample.values():
        assert tensor.dtype == torch.float32
        assert tensor.min() >= 0.0 and tensor.max() <= 1.0


def test_pairs_stay_aligned_under_random_flip():
    dataset = ColorizationDataset(
        FakeHFDataset(4), None, get_colorization_transforms(training=True, image_size=16)
    )
    torch.manual_seed(1)
    for _ in range(10):
        for index in range(len(dataset)):
            sample = dataset[index]
            assert torch.allclose(sample["grayscale"], rgb_to_grayscale(sample["rgb"]))


def test_default_transform_is_224_eval():
    sample = ColorizationDataset(FakeHFDataset(1))[0]
    assert sample["rgb"].shape == (3, 224, 224)


def test_grayscale_source_images_become_three_channel_targets():
    dataset = ColorizationDataset(
        FakeHFDataset(2, grayscale_indices={1}),
        transform=get_colorization_transforms(training=False, image_size=8),
    )
    rgb = dataset[1]["rgb"]
    assert rgb.shape == (3, 8, 8)
    assert torch.equal(rgb[0], rgb[1]) and torch.equal(rgb[1], rgb[2])


def test_dataset_rejects_out_of_range_indices():
    with pytest.raises(ValueError):
        ColorizationDataset(FakeHFDataset(3), [0, 3])


def test_dataset_rejects_normalized_transform():
    def normalized(image):
        return get_colorization_transforms(training=False, image_size=8)(image) - 0.5

    with pytest.raises(ValueError, match="ImageNet"):
        ColorizationDataset(FakeHFDataset(1), transform=normalized)[0]


def test_dataset_rejects_non_tensor_transform():
    with pytest.raises(TypeError):
        ColorizationDataset(FakeHFDataset(1), transform=lambda image: image)[0]


def test_find_grayscale_records():
    hf = FakeHFDataset(5, grayscale_indices={1, 3})
    assert find_grayscale_records(hf) == [1, 3]
    assert find_grayscale_records(hf, [0, 1, 2]) == [1]


# ---------------------------------------------------------------------------
# Config and DataLoaders.
# ---------------------------------------------------------------------------


def test_load_input_size_reads_shared_config(config_file):
    assert load_input_size(config_file) == 32


def test_repo_shared_config_uses_224():
    assert load_input_size() == 224


def test_load_input_size_rejects_missing_key(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("encoder:\n  checkpoint_path: x.pth\n")
    with pytest.raises(ValueError):
        load_input_size(path)


def _fake_load_dataset(name, split):
    if name == TRAIN_DATASET_NAME and split == "train":
        return FakeHFDataset(6)
    if name == TEST_DATASET_NAME and split == "test":
        return FakeHFDataset(3)
    raise AssertionError(f"Unexpected dataset request: {name}/{split}")


def test_create_loaders_builds_three_splits(split_file, config_file):
    with patch("datasets.load_dataset", side_effect=_fake_load_dataset) as loader_mock:
        train, val, test = create_colorization_loaders(
            batch_size=2, split_file=split_file, config_path=config_file
        )

    assert loader_mock.call_count == 2
    assert train.dataset.indices == [0, 1, 2, 3]
    assert val.dataset.indices == [4, 5]
    assert len(test.dataset) == 3

    batch = next(iter(train))
    assert set(batch) == {"grayscale", "rgb"}
    assert batch["grayscale"].shape == (2, 1, 32, 32)
    assert batch["rgb"].shape == (2, 3, 32, 32)
    assert torch.allclose(batch["grayscale"], rgb_to_grayscale(batch["rgb"]))

    val_batches = [b["rgb"] for b in val]
    assert torch.equal(torch.cat(val_batches), torch.cat([b["rgb"] for b in val]))


def test_create_loaders_without_test_skips_download(split_file, config_file):
    with patch("datasets.load_dataset", side_effect=_fake_load_dataset) as loader_mock:
        _, _, test = create_colorization_loaders(
            split_file=split_file, config_path=config_file, include_test=False
        )
    assert test is None
    loader_mock.assert_called_once_with(TRAIN_DATASET_NAME, split="train")


def test_create_loaders_explicit_image_size_overrides_config(split_file, config_file):
    with patch("datasets.load_dataset", side_effect=_fake_load_dataset):
        train, _, _ = create_colorization_loaders(
            batch_size=1, image_size=16, split_file=split_file,
            config_path=config_file, include_test=False,
        )
    assert next(iter(train))["rgb"].shape == (1, 3, 16, 16)


def test_create_loaders_shuffle_is_seeded(split_file, config_file):
    def first_order(seed):
        with patch("datasets.load_dataset", side_effect=_fake_load_dataset):
            train, _, _ = create_colorization_loaders(
                batch_size=4, split_file=split_file, config_path=config_file,
                include_test=False, seed=seed,
            )
        return list(train.sampler)

    assert first_order(7) == first_order(7)


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"num_workers": -1}, {"batch_size": True}])
def test_create_loaders_rejects_bad_arguments(kwargs, split_file, config_file):
    with pytest.raises(ValueError):
        create_colorization_loaders(split_file=split_file, config_path=config_file, **kwargs)


def test_real_split_file_keeps_duplicate_excluded():
    train_indices, val_indices = color_data._read_split_indices(
        color_data._resolve_path(color_data.DEFAULT_SPLIT_FILE)
    )
    assert (len(train_indices), len(val_indices)) == (4795, 1198)
    assert not set(train_indices) & set(val_indices)
