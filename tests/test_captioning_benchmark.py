"""Tests for the captioning benchmark helpers (no model download needed)."""

import json

import pytest

from src.captioning import benchmark
from src.captioning.evaluate import compute_cider


class _FakeHF:
    def __init__(self, descriptions):
        self._descriptions = descriptions

    def __getitem__(self, key):
        if key == "description":
            return list(self._descriptions)
        raise KeyError(key)


def test_test_references_splits_and_strips_lines():
    hf = _FakeHF(["a red bird.\n  small bird  \n\n", "one\ntwo"])
    assert benchmark.test_references(hf, [1, 0]) == [["one", "two"], ["a red bird.", "small bird"]]


def test_read_done_resumes_from_jsonl(tmp_path):
    path = tmp_path / "captions.jsonl"
    path.write_text(
        json.dumps({"image_id": 3, "generated": "a bird"}) + "\n\n"
        + json.dumps({"image_id": 7, "generated": "this bird has wings"}) + "\n",
        encoding="utf8",
    )
    assert benchmark._read_done(path) == {3: "a bird", 7: "this bird has wings"}
    assert benchmark._read_done(tmp_path / "missing.jsonl") == {}


def test_generate_variant_skips_done_images(tmp_path, monkeypatch):
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps({"image_id": 0, "generated": "cached"}) + "\n", encoding="utf8")
    calls = []

    class _Img:
        def convert(self, mode):
            return self

    class _HF:
        def __getitem__(self, i):
            return {"image": _Img()}

    def fake_captions(processor, model, images, prompt):
        calls.append(len(images))
        return [f"new {prompt}"] * len(images)

    monkeypatch.setattr(benchmark, "blip_captions", fake_captions)
    out = benchmark.generate_variant(_HF(), [0, 1, 2], None, None, "p", path, batch_size=8)
    assert out == ["cached", "new p", "new p"]
    assert calls == [2]  # only the two missing images were generated
    assert benchmark._read_done(path) == {0: "cached", 1: "new p", 2: "new p"}


def test_score_adds_grounding_gap():
    hyps = ["a red bird with black wings", "a small yellow bird", "a large white bird"]
    refs = [["a red bird with black wings"], ["a small yellow bird"], ["a large white bird"]]
    metrics = benchmark.score(hyps, refs, train=None)
    assert metrics["cider"] == pytest.approx(compute_cider(hyps, refs)["cider"])
    assert metrics["grounding_gap"] == pytest.approx(metrics["cider"] - metrics["cider_shuffled"])
    assert metrics["grounding_gap"] > 0
    assert metrics["n_samples"] == 3


def test_team_reported_table_is_complete():
    keys = {"bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_l", "cider", "grounding_gap"}
    for name, values in benchmark.TEAM_REPORTED.items():
        assert keys <= values.keys(), name
    assert set(benchmark.VARIANTS) == {"blip_base", "blip_base_prompted"}
