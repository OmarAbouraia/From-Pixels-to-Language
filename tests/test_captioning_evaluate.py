"""Tests for src/captioning/evaluate.py with hand-made captions."""

import json

import pytest
import torch

from src.captioning.evaluate import (
    METRIC_CONFIG,
    compute_bleu,
    compute_cider,
    compute_diversity,
    compute_grounding_gap,
    compute_rouge_l,
    evaluate_captions,
    evaluate_loader,
    normalize_for_metrics,
    save_examples,
)
from src.captioning.vocabulary import PAD_ID, Vocabulary

CAPTION = "a small bird with a red belly and black wings."
DIVERSITY_KEYS = {
    "distinct_captions", "distinct_captions_ratio", "distinct_1", "distinct_2", "vocab_used", "avg_length",
}
METRIC_KEYS = {"bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_l", "cider", "n_samples"} | DIVERSITY_KEYS


# --- normalization ----------------------------------------------------------


def test_normalize_drops_punctuation_and_lowercases():
    assert normalize_for_metrics("The Bird's beak, isn't RED!") == ["the", "bird's", "beak", "isn't", "red"]
    assert normalize_for_metrics("black-and-white tail.") == ["black", "and", "white", "tail"]
    assert normalize_for_metrics("bird’s") == ["bird's"]


def test_normalize_drops_pad_start_end_but_keeps_unk():
    text = "<START> a <UNK> bird . <END> <PAD> <PAD>"
    assert normalize_for_metrics(text) == ["a", "<UNK>", "bird"]
    assert normalize_for_metrics("a<UNK>bird") == ["a", "<UNK>", "bird"]


def test_normalize_rejects_non_string():
    with pytest.raises(TypeError):
        normalize_for_metrics(None)


# --- scores -----------------------------------------------------------------


def test_identical_caption_scores_one():
    scores = evaluate_captions([CAPTION], [[CAPTION]])
    assert set(scores) == METRIC_KEYS
    for n in (1, 2, 3, 4):
        assert scores[f"bleu_{n}"] == pytest.approx(1.0)
    assert scores["rouge_l"] == pytest.approx(1.0)
    assert scores["n_samples"] == 1


def test_completely_different_caption_scores_zero():
    scores = evaluate_captions(["zebra elephant giraffe lion tiger"], [[CAPTION]])
    for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_l"):
        assert scores[key] == pytest.approx(0.0, abs=1e-9)


def test_punctuation_and_case_do_not_change_scores():
    reference = "a small bird with a red belly and black wings"
    variants = [
        "A small bird, with a red belly and black wings!",
        "a small bird with a red belly and black wings .",
        "<START> a small bird with a red belly and black wings <END> <PAD>",
    ]
    for hypothesis in variants:
        scores = evaluate_captions([hypothesis], [[reference]])
        assert scores["bleu_4"] == pytest.approx(1.0)
        assert scores["rouge_l"] == pytest.approx(1.0)


def test_matching_any_one_of_several_references_scores_high():
    references = [
        "this bird is entirely blue with a short beak",
        "a large grey bird standing on a rock",
        CAPTION,
        "the water bird has webbed feet",
    ]
    scores = evaluate_captions([CAPTION], [references])
    assert scores["bleu_4"] == pytest.approx(1.0)
    assert scores["rouge_l"] == pytest.approx(1.0)

    unrelated_only = evaluate_captions([CAPTION], [[references[0], references[1]]])
    assert unrelated_only["bleu_4"] < 0.5
    assert unrelated_only["rouge_l"] < scores["rouge_l"]


def test_partial_match_is_between_zero_and_one():
    scores = evaluate_captions(["a small bird with a blue belly"], [[CAPTION]])
    assert 0.0 < scores["bleu_1"] < 1.0
    assert 0.0 < scores["rouge_l"] < 1.0
    assert scores["bleu_1"] >= scores["bleu_2"] >= scores["bleu_3"] >= scores["bleu_4"]


def test_unk_never_matches_a_reference_word():
    with_unk = evaluate_captions(["a <UNK> bird with red wings"], [["a purple bird with red wings"]])
    exact = evaluate_captions(["a purple bird with red wings"], [["a purple bird with red wings"]])
    assert with_unk["rouge_l"] < exact["rouge_l"] == pytest.approx(1.0)
    assert with_unk["bleu_1"] < 1.0


def test_rouge_uses_same_tokens_as_bleu():
    # rouge-score's default tokenizer would split "bird's" into "bird s"
    # and give 1.0 here; our tokens keep "bird's" whole.
    score = compute_rouge_l(["the bird's beak"], [["the bird s beak"]])["rouge_l"]
    assert score == pytest.approx(2 * (2 / 3) * (2 / 4) / ((2 / 3) + (2 / 4)))


def test_rouge_l_is_mean_of_per_hypothesis_best():
    scores = compute_rouge_l([CAPTION, "zebra elephant"], [[CAPTION], [CAPTION]])
    assert scores["rouge_l"] == pytest.approx(0.5)


def test_bleu_is_corpus_level_not_mean_of_sentences():
    hyps = [CAPTION, "zebra elephant giraffe lion tiger"]
    refs = [[CAPTION], [CAPTION]]
    corpus = compute_bleu(hyps, refs)["bleu_1"]
    sentence_mean = (compute_bleu(hyps[:1], refs[:1])["bleu_1"] + compute_bleu(hyps[1:], refs[1:])["bleu_1"]) / 2
    assert corpus != pytest.approx(sentence_mean)


def test_optional_smoothing():
    hyps, refs = ["a red bird flies"], [["a red bird sits here"]]
    # Without smoothing NLTK replaces the zero 4-gram precision by the smallest
    # float, so BLEU-4 is ~1e-78 rather than exactly 0.
    unsmoothed = compute_bleu(hyps, refs)["bleu_4"]
    assert unsmoothed == pytest.approx(0.0, abs=1e-12)
    assert compute_bleu(hyps, refs, smoothing="method1")["bleu_4"] > 1e-3
    with pytest.raises(ValueError):
        compute_bleu(hyps, refs, smoothing="not_a_method")
    with pytest.raises(ValueError):
        compute_bleu(hyps, refs, smoothing=3)


def test_empty_hypothesis_scores_zero():
    scores = evaluate_captions([""], [[CAPTION]])
    assert scores["bleu_1"] == 0.0
    assert scores["rouge_l"] == 0.0


# --- validation -------------------------------------------------------------


@pytest.mark.parametrize("func", [compute_bleu, compute_rouge_l, evaluate_captions])
def test_length_mismatch_raises(func):
    with pytest.raises(ValueError, match="hypotheses"):
        func([CAPTION, CAPTION], [[CAPTION]])


@pytest.mark.parametrize("func", [compute_bleu, compute_rouge_l, evaluate_captions])
def test_invalid_inputs_raise(func):
    with pytest.raises(ValueError):
        func([], [])
    with pytest.raises(ValueError, match="empty"):
        func([CAPTION], [[]])
    with pytest.raises(TypeError):
        func([CAPTION], [CAPTION])  # references must be lists of strings
    with pytest.raises(TypeError):
        func(CAPTION, [[CAPTION]])


# --- evaluate_loader / save_examples ---------------------------------------

REFERENCES = [
    ["a red bird.", "a small red bird"],
    ["a blue bird with long wings", "blue wings"],
    ["a black bird", "a dark bird"],
]


@pytest.fixture
def vocab():
    return Vocabulary.build([c for refs in REFERENCES for c in refs], min_freq=1)


@pytest.fixture
def loader():
    batches = []
    for start in (0, 2):
        ids = list(range(start, min(start + 2, len(REFERENCES))))
        batches.append({
            "image": torch.rand(len(ids), 3, 8, 8),
            "image_ids": [100 + i for i in ids],
            "references": [REFERENCES[i] for i in ids],
        })
    return batches


def perfect_generator(vocab, loader):
    """Fake model: returns the first reference of each image, padded as a tensor."""
    queue = [vocab.encode(refs[0]) for batch in loader for refs in batch["references"]]
    calls = {"grad_enabled": []}

    def generate(images):
        calls["grad_enabled"].append(torch.is_grad_enabled())
        rows = [queue.pop(0) for _ in range(images.shape[0])]
        width = max(map(len, rows)) + 2
        return torch.tensor([row + [PAD_ID] * (width - len(row)) for row in rows])

    return generate, calls


def test_evaluate_loader_decodes_and_scores(vocab, loader):
    generate, calls = perfect_generator(vocab, loader)
    metrics, records = evaluate_loader(generate, loader, vocab)

    assert calls["grad_enabled"] == [False, False]
    assert set(metrics) == METRIC_KEYS
    assert metrics["n_samples"] == 3
    assert metrics["bleu_1"] == pytest.approx(1.0)
    assert metrics["rouge_l"] == pytest.approx(1.0)
    assert [r["image_id"] for r in records] == [100, 101, 102]
    assert records[0] == {"image_id": 100, "generated": "a red bird .", "references": REFERENCES[0]}


def test_evaluate_loader_respects_max_batches(vocab, loader):
    generate, calls = perfect_generator(vocab, loader)
    metrics, records = evaluate_loader(generate, loader, vocab, max_batches=1)
    assert len(calls["grad_enabled"]) == 1
    assert metrics["n_samples"] == len(records) == 2


def test_evaluate_loader_accepts_list_outputs(vocab, loader):
    def generate(images):
        return [[vocab.start_id, vocab.stoi["bird"], vocab.end_id]] * images.shape[0]

    metrics, records = evaluate_loader(generate, loader, vocab)
    assert all(r["generated"] == "bird" for r in records)
    assert 0.0 < metrics["rouge_l"] < 1.0


def test_evaluate_loader_rejects_wrong_output_count_and_bad_args(vocab, loader):
    with pytest.raises(ValueError, match="returned 1"):
        evaluate_loader(lambda images: [[vocab.end_id]], loader, vocab)
    with pytest.raises(ValueError, match="max_batches"):
        evaluate_loader(lambda images: [], loader, vocab, max_batches=0)
    with pytest.raises(ValueError, match="no batches"):
        evaluate_loader(lambda images: [], [], vocab)


def test_save_examples_is_reproducible(tmp_path):
    records = [{"image_id": i, "generated": f"bird {i}", "references": [f"ref {i}"]} for i in range(10)]
    first = save_examples(records, tmp_path / "a" / "examples.json", n=3, seed=1)
    second = save_examples(records, tmp_path / "b.json", n=3, seed=1)
    assert first == second
    assert len(first) == 3

    data = json.loads((tmp_path / "a" / "examples.json").read_text(encoding="utf-8"))
    assert data["seed"] == 1
    assert data["n_examples"] == 3
    assert data["examples"] == first
    assert data["metric_config"] == METRIC_CONFIG

    assert len(save_examples(records, tmp_path / "all.json", n=50)) == 10
    with pytest.raises(ValueError):
        save_examples(records, tmp_path / "none.json", n=0)


def test_evaluate_names_are_exported_from_package():
    import src.captioning as captioning

    assert captioning.evaluate_captions is evaluate_captions
    assert captioning.evaluate_loader is evaluate_loader
    assert captioning.METRIC_CONFIG is METRIC_CONFIG


# --- CIDEr-D ----------------------------------------------------------------

THREE_CAPTIONS = [
    "a red bird with black wings",
    "a small blue bird with a short beak",
    "a large white sea bird",
]


def test_cider_identical_is_positive_and_above_mismatched():
    references = [[caption] for caption in THREE_CAPTIONS]
    identical = compute_cider(THREE_CAPTIONS, references)["cider"]
    rotated = compute_cider(THREE_CAPTIONS[1:] + THREE_CAPTIONS[:1], references)["cider"]
    assert identical > 0.0
    assert identical > rotated


def test_cider_uses_metric_normalization():
    references = [[caption] for caption in THREE_CAPTIONS]
    variants = ["A red bird, with black wings!", "<START> a small blue bird with a short beak . <END>", "A LARGE white sea-bird"]
    expected = compute_cider(THREE_CAPTIONS, references)["cider"]
    # "sea-bird" splits into "sea bird" like the reference "sea bird".
    assert compute_cider(variants, references)["cider"] == pytest.approx(expected)


def test_cider_single_image_is_zero_because_idf_comes_from_the_split():
    assert compute_cider([CAPTION], [[CAPTION]])["cider"] == 0.0


def test_cider_validates_inputs():
    with pytest.raises(ValueError, match="hypotheses"):
        compute_cider([CAPTION, CAPTION], [[CAPTION]])
    with pytest.raises(ValueError, match="empty"):
        compute_cider([CAPTION], [[]])


# --- diversity --------------------------------------------------------------


def test_constant_caption_has_one_distinct_caption():
    hypotheses = ["this bird has a white belly."] * 4
    scores = compute_diversity(hypotheses)
    assert scores["distinct_captions"] == 1
    assert scores["distinct_captions_ratio"] == pytest.approx(1 / 4)
    assert scores["distinct_1"] == pytest.approx(6 / 24)
    assert scores["distinct_2"] == pytest.approx(5 / 20)
    assert scores["vocab_used"] == 6
    assert scores["avg_length"] == pytest.approx(6.0)
    assert "novelty" not in scores


def test_diversity_hand_computed_values():
    scores = compute_diversity(["a red bird", "a blue bird ."])
    assert scores == {
        "distinct_captions": 2,
        "distinct_captions_ratio": 1.0,
        "distinct_1": pytest.approx(4 / 6),
        "distinct_2": 1.0,
        "vocab_used": 4,
        "avg_length": 3.0,
    }


def test_vocab_used_excludes_unk_and_empty_captions_are_handled():
    assert compute_diversity(["a <UNK> bird"])["vocab_used"] == 2
    empty = compute_diversity(["", "<START> <END>"])
    assert empty["distinct_1"] == empty["distinct_2"] == empty["avg_length"] == 0.0
    assert empty["distinct_captions"] == 1


def test_novelty_zero_when_copying_training_captions():
    train = ["This bird has a white belly.", "a red bird"]
    assert compute_diversity(["this bird has a white belly", "A RED bird!"], train)["novelty"] == 0.0
    assert compute_diversity(["a purple bird", "a red bird"], train)["novelty"] == pytest.approx(0.5)
    assert compute_diversity(["a purple bird"], iter(train))["novelty"] == 1.0


def test_diversity_validates_inputs():
    with pytest.raises(ValueError):
        compute_diversity([])
    with pytest.raises(TypeError):
        compute_diversity("a red bird")
    with pytest.raises(TypeError):
        compute_diversity(["a red bird"], train_captions="a red bird")


def test_evaluate_captions_includes_cider_diversity_and_optional_novelty():
    references = [[caption] for caption in THREE_CAPTIONS]
    without = evaluate_captions(THREE_CAPTIONS, references)
    assert set(without) == METRIC_KEYS
    assert without["cider"] == pytest.approx(compute_cider(THREE_CAPTIONS, references)["cider"])

    with_train = evaluate_captions(THREE_CAPTIONS, references, train_captions=THREE_CAPTIONS[:1])
    assert set(with_train) == METRIC_KEYS | {"novelty"}
    assert with_train["novelty"] == pytest.approx(2 / 3)


def test_evaluate_loader_passes_train_captions(vocab, loader):
    generate, _ = perfect_generator(vocab, loader)
    train_captions = [c for refs in REFERENCES for c in refs]
    metrics, _ = evaluate_loader(generate, loader, vocab, train_captions=train_captions)
    assert metrics["novelty"] == 0.0
    assert metrics["distinct_captions"] == 3
    assert metrics["cider"] > 0.0


def test_new_metric_names_are_exported_from_package():
    import src.captioning as captioning

    assert captioning.compute_cider is compute_cider
    assert captioning.compute_diversity is compute_diversity
    assert set(METRIC_CONFIG) == {"normalization", "bleu", "rouge_l", "cider", "diversity"}


# --- grounding gap ----------------------------------------------------------


def test_grounding_gap_positive_for_identical_captions():
    references = [[caption] for caption in THREE_CAPTIONS]
    result = compute_grounding_gap(THREE_CAPTIONS, references, seed=42)
    assert set(result) == {"cider_matched", "cider_shuffled", "grounding_gap"}
    assert result["cider_matched"] == pytest.approx(compute_cider(THREE_CAPTIONS, references)["cider"])
    assert result["grounding_gap"] == pytest.approx(result["cider_matched"] - result["cider_shuffled"])
    assert result["grounding_gap"] > 0.0
    assert compute_grounding_gap(THREE_CAPTIONS, references, seed=42) == result  # seeded


def test_grounding_gap_about_zero_for_constant_caption():
    references = [[caption] for caption in THREE_CAPTIONS]
    constant = ["a small bird with black wings"] * len(THREE_CAPTIONS)
    result = compute_grounding_gap(constant, references, seed=42)
    assert result["cider_matched"] > 0.0
    assert result["grounding_gap"] <= 1e-9
    assert result["grounding_gap"] == pytest.approx(0.0, abs=1e-9)
