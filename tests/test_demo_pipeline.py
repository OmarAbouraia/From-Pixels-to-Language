import pytest
import torch

from PIL import Image
from unittest.mock import Mock

from src.demo.pipeline import UnifiedDemoPipeline


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def create_pipeline():
    """
    Create a pipeline instance without loading real models.
    This keeps unit tests fast.
    """
    pipeline = UnifiedDemoPipeline.__new__(UnifiedDemoPipeline)

    pipeline.device = torch.device("cpu")
    pipeline.top_k = 5
    pipeline.beam_size = 3

    pipeline.classifier = Mock()
    pipeline.class_names = [
        f"Bird Species {i}" for i in range(200)
    ]

    pipeline.classification_transform = Mock(
        return_value=torch.randn(3, 224, 224)
    )

    pipeline.colorizer = Mock(
        side_effect=lambda x: x.repeat(1, 3, 1, 1)
    )

    pipeline.colorization_transform = Mock(
        return_value=torch.rand(3, 224, 224)
    )

    pipeline.to_pil = Mock(
        side_effect=lambda x: Image.new("RGB", (224, 224))
    )

    pipeline.show_tell_model = Mock()
    pipeline.show_tell_vocab = Mock()

    pipeline.attention_model = Mock()
    pipeline.attention_vocab = Mock()

    pipeline.transformer_model = Mock()
    pipeline.transformer_vocab = Mock()

    return pipeline


def create_sample_image():
    return Image.new("RGB", (300, 200), color="white")


# --------------------------------------------------
# 1. Image Loading Tests
# --------------------------------------------------

def test_load_image_from_pil():
    image = create_sample_image()

    loaded = UnifiedDemoPipeline._load_image(image)

    assert isinstance(loaded, Image.Image)
    assert loaded.mode == "RGB"
    assert loaded.size == image.size


def test_load_image_from_path(tmp_path):
    image_path = tmp_path / "sample.jpg"

    create_sample_image().save(image_path)

    loaded = UnifiedDemoPipeline._load_image(image_path)

    assert isinstance(loaded, Image.Image)
    assert loaded.mode == "RGB"


def test_load_image_invalid_path():
    with pytest.raises(FileNotFoundError):
        UnifiedDemoPipeline._load_image("invalid_image.jpg")


# --------------------------------------------------
# 2. Classification Tests
# --------------------------------------------------

def test_classification_returns_top_k_predictions(monkeypatch):
    pipeline = create_pipeline()

    expected_predictions = [
        (0, 0.95),
        (1, 0.03),
        (2, 0.01),
        (3, 0.005),
        (4, 0.005),
    ]

    monkeypatch.setattr(
        "src.demo.pipeline.predict_tensor",
        lambda **kwargs: expected_predictions,
    )

    results = pipeline.predict_classification(create_sample_image())

    assert len(results) == 5

    assert results[0]["rank"] == 1
    assert results[0]["class_index"] == 0
    assert results[0]["species"] == "Bird Species 0"
    assert results[0]["probability"] == 0.95

    assert results[-1]["rank"] == 5


def test_classification_uses_configured_top_k(monkeypatch):
    pipeline = create_pipeline()
    pipeline.top_k = 3

    captured = {}

    def fake_predict_tensor(**kwargs):
        captured.update(kwargs)
        return [(0, 0.8), (1, 0.15), (2, 0.05)]

    monkeypatch.setattr(
        "src.demo.pipeline.predict_tensor",
        fake_predict_tensor,
    )

    results = pipeline.predict_classification(create_sample_image())

    assert len(results) == 3
    assert captured["top_k"] == 3


# --------------------------------------------------
# 3. Colorization Tests
# --------------------------------------------------

def test_colorization_returns_rgb_image():
    pipeline = create_pipeline()

    result = pipeline.predict_colorization(create_sample_image())

    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"


def test_colorization_output_dimensions():
    pipeline = create_pipeline()

    result = pipeline.predict_colorization(create_sample_image())

    assert result.size == (224, 224)


# --------------------------------------------------
# 4. Captioning Tests
# --------------------------------------------------

def test_captioning_generates_three_captions(monkeypatch):
    pipeline = create_pipeline()

    captions_by_model = {
        "show_tell": "A brown bird.",
        "attention": "A bird with a long beak.",
        "transformer": "A brown bird with a long beak.",
    }

    def fake_caption_image(model, vocab, image, beam_size):
        if model is pipeline.show_tell_model:
            return captions_by_model["show_tell"]

        if model is pipeline.attention_model:
            return captions_by_model["attention"]

        if model is pipeline.transformer_model:
            return captions_by_model["transformer"]

        raise ValueError("Unexpected model")

    monkeypatch.setattr(
        "src.demo.pipeline.caption_image",
        fake_caption_image,
    )

    results = pipeline.predict_captions(create_sample_image())

    assert results["show_tell"] == captions_by_model["show_tell"]
    assert results["attention"] == captions_by_model["attention"]
    assert results["transformer"] == captions_by_model["transformer"]


def test_transformer_is_default_captioning_model(monkeypatch):
    pipeline = create_pipeline()

    monkeypatch.setattr(
        "src.demo.pipeline.caption_image",
        lambda *args, **kwargs: "Generated caption",
    )

    results = pipeline.predict_captions(create_sample_image())

    assert results["default_model"] == "transformer"
    assert results["default_caption"] == results["transformer"]


# --------------------------------------------------
# 5. Unified Pipeline Tests
# --------------------------------------------------

def test_run_returns_all_expected_components(monkeypatch):
    pipeline = create_pipeline()

    expected_classification = [
        {
            "rank": 1,
            "class_index": 0,
            "species": "Black footed Albatross",
            "probability": 0.95,
        }
    ]

    expected_colorized = Image.new("RGB", (224, 224))

    expected_captions = {
        "show_tell": "Show-Tell caption",
        "attention": "Attention caption",
        "transformer": "Transformer caption",
        "default_model": "transformer",
        "default_caption": "Transformer caption",
    }

    monkeypatch.setattr(
        pipeline,
        "predict_classification",
        lambda image: expected_classification,
    )

    monkeypatch.setattr(
        pipeline,
        "predict_colorization",
        lambda image: expected_colorized,
    )

    monkeypatch.setattr(
        pipeline,
        "predict_captions",
        lambda image: expected_captions,
    )

    results = pipeline.run(create_sample_image())

    assert "original_image" in results
    assert "classification" in results
    assert "colorization" in results
    assert "captioning" in results

    assert results["classification"]["predictions"] == expected_classification

    assert (
        results["classification"]["top_prediction"]
        == expected_classification[0]
    )

    assert results["colorization"]["image"] is expected_colorized
    assert results["captioning"] == expected_captions


def test_run_accepts_image_path(tmp_path, monkeypatch):
    pipeline = create_pipeline()

    image_path = tmp_path / "sample.jpg"
    create_sample_image().save(image_path)

    monkeypatch.setattr(
        pipeline,
        "predict_classification",
        lambda image: [
            {
                "rank": 1,
                "class_index": 0,
                "species": "Black footed Albatross",
                "probability": 0.95,
            }
        ],
    )

    monkeypatch.setattr(
        pipeline,
        "predict_colorization",
        lambda image: Image.new("RGB", (224, 224)),
    )

    monkeypatch.setattr(
        pipeline,
        "predict_captions",
        lambda image: {
            "show_tell": "A bird.",
            "attention": "A bird.",
            "transformer": "A bird.",
            "default_model": "transformer",
            "default_caption": "A bird.",
        },
    )

    results = pipeline.run(image_path)

    assert results["original_image"].mode == "RGB"
    assert results["original_image"].size == (300, 200)


# --------------------------------------------------
# 6. Checkpoint Tests
# --------------------------------------------------

def test_missing_checkpoints_are_all_listed_before_loading(tmp_path, monkeypatch):
    loader = Mock()
    monkeypatch.setattr("src.demo.pipeline.load_classifier", loader)

    names = ["classification", "colorization", "show_tell", "attention", "transformer", "encoder"]
    checkpoints = {name: tmp_path / f"{name}.pt" for name in names}
    checkpoints["classification"].write_bytes(b"x")

    with pytest.raises(FileNotFoundError) as error:
        UnifiedDemoPipeline(checkpoints=checkpoints, device="cpu")

    for name in names[1:]:
        assert f"{name}.pt" in str(error.value)
    assert "classification.pt" not in str(error.value)
    loader.assert_not_called()


def test_models_load_once_and_captioners_share_the_encoder(tmp_path, monkeypatch):
    names = ["classification", "colorization", "show_tell", "attention", "transformer", "encoder"]
    checkpoints = {name: tmp_path / f"{name}.pt" for name in names}
    for path in checkpoints.values():
        path.write_bytes(b"x")

    classifier = Mock(return_value=(Mock(), {}))
    colorizer = Mock(return_value=(Mock(), {}))
    captioner = Mock(return_value=(Mock(), Mock()))
    monkeypatch.setattr("src.demo.pipeline.load_classifier", classifier)
    monkeypatch.setattr("src.demo.pipeline.load_colorization_model", colorizer)
    monkeypatch.setattr("src.demo.pipeline.load_captioning_model", captioner)
    monkeypatch.setattr("src.demo.pipeline.load_class_names", lambda **_: ["bird"] * 200)

    UnifiedDemoPipeline(checkpoints=checkpoints, device="cpu")

    assert classifier.call_count == 1
    assert colorizer.call_count == 1
    assert [call.kwargs["checkpoint"] for call in captioner.call_args_list] == [
        checkpoints["show_tell"], checkpoints["attention"], checkpoints["transformer"],
    ]
    assert {call.kwargs["encoder_checkpoint"] for call in captioner.call_args_list} == {checkpoints["encoder"]}
