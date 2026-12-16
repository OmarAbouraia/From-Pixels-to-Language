"""Tests for src/captioning/vocabulary.py using small hand-written captions."""

import json
import random

import pytest

from src.captioning.vocabulary import (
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

# Token counts with min_freq=1:
#   a=4, bird=4, .=3, red=3, with=2, ,=1, beak=1, belly=1, small=1, the=1, wings=1
FAKE_CAPTIONS = [
    "A bird with a red beak.",
    "a small bird with a RED belly.",
    "The bird",
    "bird, red wings.",
]


@pytest.fixture
def vocab():
    return Vocabulary.build(FAKE_CAPTIONS, min_freq=1, max_len=40)


# --- special tokens ---------------------------------------------------------


def test_special_token_ids_are_fixed():
    assert (PAD_ID, UNK_ID, START_ID, END_ID) == (0, 1, 2, 3)
    assert SPECIAL_TOKENS == (PAD_TOKEN, UNK_TOKEN, START_TOKEN, END_TOKEN)
    assert SPECIAL_TOKENS == ("<PAD>", "<UNK>", "<START>", "<END>")


@pytest.mark.parametrize("min_freq", [1, 2, 100])
def test_special_tokens_occupy_first_ids_for_any_vocabulary(min_freq):
    vocab = Vocabulary.build(FAKE_CAPTIONS, min_freq=min_freq)
    assert vocab.itos[:4] == SPECIAL_TOKENS
    for index, token in enumerate(SPECIAL_TOKENS):
        assert vocab.stoi[token] == index
    assert (vocab.pad_id, vocab.unk_id, vocab.start_id, vocab.end_id) == (0, 1, 2, 3)


def test_empty_vocabulary_contains_only_special_tokens():
    vocab = Vocabulary.build([], min_freq=1)
    assert len(vocab) == 4
    assert vocab.encode("anything at all") == [START_ID, UNK_ID, UNK_ID, UNK_ID, END_ID]


def test_caption_text_cannot_produce_special_tokens(vocab):
    assert tokenize("<PAD> <END>") == ["<", "pad", ">", "<", "end", ">"]
    assert PAD_ID not in vocab.encode("<PAD>")[1:-1]


# --- text processing --------------------------------------------------------


def test_split_captions_drops_empty_lines_and_keeps_order():
    description = "first caption.\n\n   \nSecond  Caption\r\nthird\n"
    assert split_captions(description) == ["first caption.", "Second  Caption", "third"]


def test_split_captions_rejects_non_string():
    with pytest.raises(TypeError):
        split_captions(None)


def test_normalize_caption_lowercases_and_collapses_whitespace():
    assert normalize_caption("  A   bird's beak\tis RED! \n") == "a bird's beak is red!"


def test_tokenize_matches_notebook_candidate_a():
    # Expected outputs copied from the exploration notebook (cell 11).
    assert tokenize("A bird's red-blue beak!") == [
        "a", "bird's", "red", "-", "blue", "beak", "!",
    ]
    assert tokenize("The bird isn't blue, but it has a black-and-white tail.") == [
        "the", "bird", "isn't", "blue", ",", "but", "it", "has", "a",
        "black", "-", "and", "-", "white", "tail", ".",
    ]


def test_curly_and_straight_apostrophes_tokenize_identically():
    assert tokenize("bird’s") == tokenize("bird's") == ["bird's"]
    assert tokenize("The bird’s beak isn’t red") == [
        "the", "bird's", "beak", "isn't", "red",
    ]


def test_normalize_caption_maps_curly_apostrophe():
    assert normalize_caption("Bird’s") == "bird's"


def test_curly_apostrophe_shares_vocabulary_entry():
    vocab = Vocabulary.build(["bird's", "bird’s"], min_freq=2)
    assert vocab.itos[4:] == ("bird's",)
    assert vocab.encode("bird’s") == vocab.encode("bird's")


def test_tokenize_empty_caption():
    assert tokenize("   ") == []


# --- building ---------------------------------------------------------------


def test_build_orders_by_frequency_then_alphabetically(vocab):
    assert vocab.itos[4:] == (
        "a", "bird",                  # count 4
        ".", "red",                   # count 3
        "with",                       # count 2
        ",", "beak", "belly", "small", "the", "wings",  # count 1
    )


def test_build_is_deterministic_regardless_of_caption_order():
    shuffled = list(FAKE_CAPTIONS)
    random.Random(0).shuffle(shuffled)
    assert Vocabulary.build(shuffled, min_freq=1) == Vocabulary.build(FAKE_CAPTIONS, min_freq=1)
    assert (
        Vocabulary.build(FAKE_CAPTIONS, min_freq=1).itos
        == Vocabulary.build(FAKE_CAPTIONS, min_freq=1).itos
    )


def test_min_freq_filters_rare_tokens():
    vocab = Vocabulary.build(FAKE_CAPTIONS, min_freq=3)
    assert vocab.itos[4:] == ("a", "bird", ".", "red")
    assert "with" not in vocab
    assert "beak" not in vocab
    assert vocab.min_freq == 3


def test_build_rejects_invalid_min_freq():
    with pytest.raises(ValueError):
        Vocabulary.build(FAKE_CAPTIONS, min_freq=0)


def test_stoi_and_itos_are_consistent(vocab):
    assert len(vocab.stoi) == len(vocab.itos) == len(vocab)
    for index, token in enumerate(vocab.itos):
        assert vocab.stoi[token] == index


def test_stoi_is_read_only(vocab):
    with pytest.raises(TypeError):
        vocab.stoi["new"] = 99


def test_constructor_rejects_duplicates_and_special_tokens():
    with pytest.raises(ValueError):
        Vocabulary(["bird", "bird"])
    with pytest.raises(ValueError):
        Vocabulary(["bird", END_TOKEN])


# --- encoding ---------------------------------------------------------------


def test_encode_adds_start_and_end(vocab):
    ids = vocab.encode("A red bird.")
    assert ids == [
        START_ID, vocab.stoi["a"], vocab.stoi["red"], vocab.stoi["bird"], vocab.stoi["."], END_ID,
    ]


def test_encode_decode_round_trip(vocab):
    caption = "A  small bird, with RED wings."
    assert vocab.decode(vocab.encode(caption)) == " ".join(tokenize(caption))
    assert vocab.decode(vocab.encode(caption)) == "a small bird , with red wings ."


def test_unknown_tokens_map_to_unk(vocab):
    ids = vocab.encode("a purple bird")
    assert ids == [START_ID, vocab.stoi["a"], UNK_ID, vocab.stoi["bird"], END_ID]
    assert vocab.decode(ids) == "a <UNK> bird"


def test_tokens_below_min_freq_encode_as_unk():
    vocab = Vocabulary.build(FAKE_CAPTIONS, min_freq=3)
    assert vocab.encode("red beak") == [START_ID, vocab.stoi["red"], UNK_ID, END_ID]


def test_encode_does_not_pad(vocab):
    assert vocab.encode("bird") == [START_ID, vocab.stoi["bird"], END_ID]
    assert vocab.encode("") == [START_ID, END_ID]


def test_truncation_keeps_start_and_end(vocab):
    caption = "a bird with a red beak and a small red belly"  # 11 tokens
    ids = vocab.encode(caption, max_len=6)
    assert len(ids) == 6
    assert ids[0] == START_ID
    assert ids[-1] == END_ID
    expected_words = [vocab.stoi.get(token, UNK_ID) for token in tokenize(caption)[:4]]
    assert ids[1:-1] == expected_words


def test_caption_exactly_at_max_len_is_not_truncated(vocab):
    ids = vocab.encode("a red bird", max_len=5)
    assert ids == [START_ID, vocab.stoi["a"], vocab.stoi["red"], vocab.stoi["bird"], END_ID]


def test_encode_uses_stored_max_len_by_default():
    vocab = Vocabulary.build(FAKE_CAPTIONS, min_freq=1, max_len=4)
    ids = vocab.encode("a bird with a red beak")
    assert ids == [START_ID, vocab.stoi["a"], vocab.stoi["bird"], END_ID]


def test_minimum_max_len_keeps_only_start_and_end(vocab):
    assert vocab.encode("a red bird", max_len=2) == [START_ID, END_ID]
    with pytest.raises(ValueError):
        vocab.encode("a red bird", max_len=1)


# --- decoding ---------------------------------------------------------------


def test_decode_stops_at_end_and_strips_special(vocab):
    a, bird = vocab.stoi["a"], vocab.stoi["bird"]
    ids = [START_ID, a, bird, END_ID, a, PAD_ID, PAD_ID]
    assert vocab.decode(ids) == "a bird"
    assert vocab.decode(ids, strip_special=False) == "<START> a bird <END>"


def test_decode_skips_padding_without_end(vocab):
    a = vocab.stoi["a"]
    assert vocab.decode([START_ID, a, PAD_ID, PAD_ID]) == "a"
    assert vocab.decode([START_ID, a, PAD_ID], strip_special=False) == "<START> a <PAD>"


def test_decode_rejects_out_of_range_ids(vocab):
    with pytest.raises(ValueError):
        vocab.decode([START_ID, len(vocab), END_ID])


# --- persistence ------------------------------------------------------------


def test_save_load_round_trip(vocab, tmp_path):
    path = tmp_path / "nested" / "vocab.json"
    vocab.save(path)
    loaded = Vocabulary.load(path)

    assert loaded == vocab
    assert loaded.itos == vocab.itos
    assert dict(loaded.stoi) == dict(vocab.stoi)
    assert (loaded.min_freq, loaded.max_len) == (vocab.min_freq, vocab.max_len)
    caption = "A small bird with a purple belly."
    assert loaded.encode(caption) == vocab.encode(caption)


def test_saved_json_contains_metadata(vocab, tmp_path):
    path = tmp_path / "vocab.json"
    vocab.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["min_freq"] == 1
    assert data["max_len"] == 40
    assert data["tokenizer_version"] == TOKENIZER_VERSION
    assert data["vocab_size"] == len(vocab) == len(data["itos"])
    assert data["special_tokens"] == {"<PAD>": 0, "<UNK>": 1, "<START>": 2, "<END>": 3}


def test_load_rejects_mismatched_tokenizer_version(vocab, tmp_path):
    data = vocab.to_dict()
    data["tokenizer_version"] = "something_else"
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer"):
        Vocabulary.load(path)


def test_load_rejects_changed_special_token_ids(vocab, tmp_path):
    data = vocab.to_dict()
    data["special_tokens"] = {"<PAD>": 1, "<UNK>": 0, "<START>": 2, "<END>": 3}
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Special tokens"):
        Vocabulary.load(path)


def test_load_rejects_wrong_vocab_size(vocab, tmp_path):
    data = vocab.to_dict()
    data["vocab_size"] += 1
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="vocab_size"):
        Vocabulary.load(path)
