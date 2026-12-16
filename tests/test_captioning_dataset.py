"""Tests for src/captioning/dataset.py with a mocked Hugging Face dataset (no downloads)."""

import json
from unittest.mock import call, patch

import pytest
import torch
from PIL import Image

from src.captioning import dataset as caption_data
from src.captioning.dataset import (
    DEFAULT_CONFIG,
    TEST_DATASET_NAME,
    TRAIN_DATASET_NAME,
    CaptionDataset,
    build_vocabulary_from_train,
    collate_captions,
    create_captioning_loaders,
    load_captioning_config,
)
from src.captioning.vocabulary import END_ID, PAD_ID, START_ID, UNK_ID, Vocabulary
from src.data.transforms import get_image_transforms

COLORS = ["red", "blue", "green", "yellow", "black", "white", "brown", "grey", "orange", "purple"]
LONG_CAPTION = "a bird with " + "very " * 20 + "long tail"

# Records 0-3 are training images, 4-5 validation images (see split_file fixture).
TRAIN_SOURCE_CAPTIONS = [
    [f"a bird with {color} wings." for color in COLORS],   # 10 distinct captions
    ["A small bird.", "  ", "this bird has a long beak"],  # includes a blank line
    ["  The bird is red.  ", "a red bird"],
    [LONG_CAPTION, "a bird"],
]
VAL_ONLY_WORD = "zebraword"
TEST_ONLY_WORD = "testonlyword"
VAL_CAPTIONS = [[f"a {VAL_ONLY_WORD} bird.", "a bird"], ["a bird with red wings"]]
TEST_SOURCE_CAPTIONS = [[f"a {TEST_ONLY_WORD} bird", "a bird"]] * 3

TRAIN_INDICES = [0, 1, 2, 3]
VAL_INDICES = [4, 5]


class FakeHFDataset:
    """Minimal stand-in for a Hugging Face CUB split."""

    column_names = ["image", "description", "label"]

    def __init__(self, caption_lists):
        self.caption_lists = caption_lists

    def __len__(self):
        return len(self.caption_lists)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [self[index][key] for index in range(len(self))]
        return {
            "image": Image.new("RGB", (16, 16), ((key * 40) % 256, 64, 128)),
            "description": "\n".join(self.caption_lists[key]),
            "label": key % 200,
        }


@pytest.fixture
def hf_train():
    return FakeHFDataset(TRAIN_SOURCE_CAPTIONS + VAL_CAPTIONS)


@pytest.fixture
def hf_test():
    return FakeHFDataset(TEST_SOURCE_CAPTIONS)


@pytest.fixture
def vocab(hf_train):
    return build_vocabulary_from_train(hf_train, TRAIN_INDICES, min_freq=1, max_len=40)


@pytest.fixture
def config(tmp_path):
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"train_indices": TRAIN_INDICES, "val_indices": VAL_INDICES}),
        encoding="utf-8",
    )
    return {
        "split_file": str(split_path),
        "vocab_path": str(tmp_path / "captioning" / "vocab.json"),
        "min_freq": 1,
        "max_len": 40,
        "batch_size": 2,
        "num_workers": 0,
        "seed": 7,
    }


@pytest.fixture
def fake_load_dataset(hf_train, hf_test):
    sources = {TRAIN_DATASET_NAME: hf_train, TEST_DATASET_NAME: hf_test}

    def load(name, split):
        return sources[name]

    with patch.object(caption_data, "load_dataset", side_effect=load) as mock:
        yield mock


def eval_dataset(hf, indices, vocab, max_len=None):
    return CaptionDataset(
        hf, indices, vocab, transform=get_image_transforms(training=False),
        mode="eval", max_len=max_len,
    )


def assert_valid_caption_batch(batch, max_len):
    captions = batch["captions"]
    assert captions.dtype == torch.long
    assert captions.ndim == 2
    assert captions.shape[1] <= max_len
    assert captions.shape[1] == batch["lengths"].max().item()
    assert batch["lengths"].dtype == torch.long
    assert torch.equal(batch["lengths"], (captions != PAD_ID).sum(dim=1))
    assert batch["padding_mask"].dtype == torch.bool
    assert torch.equal(batch["padding_mask"], captions == PAD_ID)
    assert torch.all(captions[:, 0] == START_ID)
    for row, length in zip(captions, batch["lengths"].tolist()):
        assert (row == END_ID).sum().item() == 1
        assert row[length - 1].item() == END_ID
        assert torch.all(row[length:] == PAD_ID)


# --- samples ----------------------------------------------------------------


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_sample_keys_dtypes_and_shapes(hf_train, vocab, mode):
    dataset = CaptionDataset(
        hf_train, TRAIN_INDICES, vocab,
        transform=get_image_transforms(training=mode == "train"), mode=mode,
    )
    sample = dataset[1]

    assert set(sample) == {"image", "caption_ids", "references", "image_id"}
    assert sample["image"].dtype == torch.float32
    assert sample["image"].shape == (3, 224, 224)
    assert 0.0 <= sample["image"].min().item() <= sample["image"].max().item() <= 1.0
    assert sample["caption_ids"].dtype == torch.long
    assert sample["caption_ids"].ndim == 1
    assert sample["caption_ids"][0].item() == START_ID
    assert sample["caption_ids"][-1].item() == END_ID
    assert all(isinstance(reference, str) for reference in sample["references"])
    assert sample["image_id"] == TRAIN_INDICES[1]


def test_indices_none_uses_every_record(hf_test, vocab):
    dataset = eval_dataset(hf_test, None, vocab)
    assert len(dataset) == len(hf_test)
    assert [dataset[i]["image_id"] for i in range(len(dataset))] == [0, 1, 2]


def test_rejects_invalid_mode_and_out_of_range_indices(hf_train, vocab):
    with pytest.raises(ValueError, match="mode"):
        CaptionDataset(hf_train, TRAIN_INDICES, vocab, mode="test")
    with pytest.raises(ValueError, match="outside"):
        CaptionDataset(hf_train, [len(hf_train)], vocab)


def test_train_mode_samples_vary_and_are_reproducible_with_seed(hf_train, vocab):
    dataset = CaptionDataset(
        hf_train, TRAIN_INDICES, vocab,
        transform=get_image_transforms(training=False), mode="train",
    )

    torch.manual_seed(123)
    first_run = [tuple(dataset[0]["caption_ids"].tolist()) for _ in range(30)]
    torch.manual_seed(123)
    second_run = [tuple(dataset[0]["caption_ids"].tolist()) for _ in range(30)]

    assert first_run == second_run
    assert len(set(first_run)) > 1
    allowed = {tuple(vocab.encode(caption)) for caption in TRAIN_SOURCE_CAPTIONS[0]}
    assert set(first_run) <= allowed


def test_train_mode_still_returns_all_references(hf_train, vocab):
    dataset = CaptionDataset(hf_train, TRAIN_INDICES, vocab, mode="train")
    assert dataset[0]["references"] == TRAIN_SOURCE_CAPTIONS[0]


def test_eval_mode_encodes_first_caption_and_returns_all_references(hf_train, vocab):
    dataset = eval_dataset(hf_train, TRAIN_INDICES, vocab)
    samples = [dataset[0] for _ in range(5)]

    assert all(sample["references"] == TRAIN_SOURCE_CAPTIONS[0] for sample in samples)
    assert len(samples[0]["references"]) == 10
    expected = vocab.encode(TRAIN_SOURCE_CAPTIONS[0][0])
    assert all(sample["caption_ids"].tolist() == expected for sample in samples)


def test_references_drop_blank_lines_and_trim_whitespace(hf_train, vocab):
    dataset = eval_dataset(hf_train, TRAIN_INDICES, vocab)
    assert dataset[1]["references"] == ["A small bird.", "this bird has a long beak"]
    assert dataset[2]["references"] == ["The bird is red.", "a red bird"]


@pytest.mark.parametrize(
    "bad_transform, error",
    [
        (lambda image: image, TypeError),                                  # still a PIL image
        (lambda image: torch.full((3, 8, 8), 200, dtype=torch.uint8), TypeError),
        (lambda image: torch.full((3, 8, 8), 255.0), ValueError),          # 0-255 range
        (lambda image: torch.full((3, 8, 8), -1.5), ValueError),           # ImageNet-normalized
        (lambda image: torch.zeros(1, 8, 8), ValueError),                  # wrong channels
    ],
)
def test_image_contract_is_validated(hf_train, vocab, bad_transform, error):
    dataset = CaptionDataset(hf_train, TRAIN_INDICES, vocab, transform=bad_transform, mode="eval")
    with pytest.raises(error):
        dataset[0]


# --- collation --------------------------------------------------------------


def test_collate_pads_with_pad_id_and_builds_lengths_and_mask(hf_train, vocab):
    dataset = eval_dataset(hf_train, TRAIN_INDICES, vocab)
    items = [dataset[i] for i in range(len(dataset))]
    batch = collate_captions(items)

    assert set(batch) == {"image", "captions", "lengths", "padding_mask", "references", "image_ids"}
    assert batch["image"].shape == (4, 3, 224, 224)
    assert batch["image"].dtype == torch.float32
    assert batch["lengths"].tolist() == [len(item["caption_ids"]) for item in items]
    assert batch["image_ids"] == TRAIN_INDICES
    assert batch["references"] == [item["references"] for item in items]
    shortest = batch["lengths"].argmin().item()
    assert batch["captions"][shortest, -1].item() == PAD_ID
    assert_valid_caption_batch(batch, max_len=40)


def test_truncated_captions_keep_single_end_and_respect_max_len(hf_train, vocab):
    max_len = 6
    dataset = eval_dataset(hf_train, TRAIN_INDICES, vocab, max_len=max_len)
    batch = collate_captions([dataset[i] for i in range(len(dataset))])

    assert batch["lengths"][3].item() == max_len  # LONG_CAPTION is truncated
    assert_valid_caption_batch(batch, max_len=max_len)


def test_collate_rejects_empty_batch():
    with pytest.raises(ValueError):
        collate_captions([])


# --- vocabulary from train only ----------------------------------------------


def test_vocabulary_uses_train_indices_only(hf_train, vocab):
    assert "wings" in vocab
    assert VAL_ONLY_WORD not in vocab

    val_dataset = eval_dataset(hf_train, VAL_INDICES, vocab)
    caption_ids = val_dataset[0]["caption_ids"].tolist()
    assert caption_ids == [START_ID, vocab.stoi["a"], UNK_ID, vocab.stoi["bird"], vocab.stoi["."], END_ID]


def test_build_vocabulary_rejects_empty_or_out_of_range_indices(hf_train):
    with pytest.raises(ValueError):
        build_vocabulary_from_train(hf_train, [], min_freq=1)
    with pytest.raises(ValueError, match="outside"):
        build_vocabulary_from_train(hf_train, [len(hf_train)], min_freq=1)


# --- loaders ----------------------------------------------------------------


def test_loaders_build_vocab_from_train_only_and_save_it(config, fake_load_dataset, tmp_path):
    with patch.object(Vocabulary, "build", wraps=Vocabulary.build) as build:
        train_loader, val_loader, test_loader, vocab = create_captioning_loaders(config)
        for loader in (train_loader, val_loader, test_loader):
            for _ in loader:
                pass

    build.assert_called_once()
    built_from = build.call_args.args[0]
    expected = [c for captions in TRAIN_SOURCE_CAPTIONS for c in captions if c.strip()]
    assert built_from == expected
    assert VAL_ONLY_WORD not in vocab
    assert TEST_ONLY_WORD not in vocab

    vocab_path = tmp_path / "captioning" / "vocab.json"
    assert vocab_path.is_file()
    assert Vocabulary.load(vocab_path) == vocab


def test_existing_vocab_is_loaded_and_never_rebuilt(config, fake_load_dataset, hf_train, vocab):
    vocab.save(config["vocab_path"])

    with patch.object(Vocabulary, "build", wraps=Vocabulary.build) as build:
        loaders = create_captioning_loaders(config)
        for loader in loaders[:3]:
            for _ in loader:
                pass

    build.assert_not_called()
    assert loaders[3] == vocab


def test_saved_vocab_with_different_settings_is_rejected(config, fake_load_dataset, vocab):
    vocab.save(config["vocab_path"])  # min_freq=1
    with pytest.raises(ValueError, match="min_freq"):
        create_captioning_loaders({**config, "min_freq": 5})


def test_loader_sources_modes_order_and_batch_contract(config, fake_load_dataset, hf_test):
    train_loader, val_loader, test_loader, vocab = create_captioning_loaders(config)

    assert fake_load_dataset.call_args_list == [
        call(TRAIN_DATASET_NAME, split="train"),
        call(TEST_DATASET_NAME, split="test"),
    ]
    assert train_loader.dataset.mode == "train"
    assert val_loader.dataset.mode == test_loader.dataset.mode == "eval"
    assert train_loader.dataset.indices == TRAIN_INDICES
    assert val_loader.dataset.indices == VAL_INDICES
    assert test_loader.dataset.indices == list(range(len(hf_test)))

    val_ids = [image_id for batch in val_loader for image_id in batch["image_ids"]]
    test_ids = [image_id for batch in test_loader for image_id in batch["image_ids"]]
    assert val_ids == VAL_INDICES
    assert test_ids == [0, 1, 2]

    val_batch = next(iter(val_loader))
    assert UNK_ID in val_batch["captions"][0].tolist()  # val-only word is unknown
    for loader in (train_loader, val_loader, test_loader):
        for batch in loader:
            assert batch["image"].dtype == torch.float32
            assert batch["image"].shape[1:] == (3, 224, 224)
            assert_valid_caption_batch(batch, max_len=config["max_len"])


def test_train_loader_is_reproducible_with_fixed_seed(config, fake_load_dataset):
    def first_epoch():
        torch.manual_seed(0)  # caption choice in the main process (num_workers=0)
        train_loader = create_captioning_loaders(config)[0]
        return [
            (batch["image_ids"], batch["captions"].tolist()) for batch in train_loader
        ]

    assert first_epoch() == first_epoch()

    orders = set()
    for seed in range(10):
        train_loader = create_captioning_loaders({**config, "seed": seed})[0]
        orders.add(tuple(i for batch in train_loader for i in batch["image_ids"]))
    assert len(orders) > 1  # the seed controls shuffling


# --- configuration ----------------------------------------------------------


def test_invalid_config_fails_before_loading_data(config, fake_load_dataset):
    with pytest.raises(ValueError, match="Unknown"):
        create_captioning_loaders({**config, "min_frq": 5})
    with pytest.raises(ValueError, match="image_size"):
        create_captioning_loaders({**config, "image_size": 256})
    with pytest.raises(ValueError, match="batch_size"):
        create_captioning_loaders({**config, "batch_size": 0})
    fake_load_dataset.assert_not_called()


def test_yaml_config_matches_code_defaults():
    assert load_captioning_config() == DEFAULT_CONFIG


def test_dataset_names_are_exported_from_package():
    import src.captioning as captioning

    assert captioning.CaptionDataset is CaptionDataset
    assert captioning.collate_captions is collate_captions
    assert captioning.create_captioning_loaders is create_captioning_loaders
    assert captioning.build_vocabulary_from_train is build_vocabulary_from_train
