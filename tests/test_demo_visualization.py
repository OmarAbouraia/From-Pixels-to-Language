import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from PIL import Image

from src.demo.visualization import (
    visualize_results,
    visualize_multiple_results,
)


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def create_sample_results(sample_id=1):
    """Create mock results matching the pipeline output structure."""

    return {
        "original_image": Image.new(
            "RGB", (300, 200), color="white"
        ),

        "classification": {
            "predictions": [
                {
                    "rank": 1,
                    "class_index": 0,
                    "species": f"Bird Species {sample_id}",
                    "probability": 0.95,
                },
                {
                    "rank": 2,
                    "class_index": 1,
                    "species": "Another Bird",
                    "probability": 0.03,
                },
            ],
            "top_prediction": {
                "rank": 1,
                "class_index": 0,
                "species": f"Bird Species {sample_id}",
                "probability": 0.95,
            },
        },

        "colorization": {
            "image": Image.new(
                "RGB", (224, 224), color="gray"
            )
        },

        "captioning": {
            "show_tell": "A brown bird with wings.",
            "attention": "A bird standing on a branch.",
            "transformer": "A brown bird with a long beak.",
            "default_model": "transformer",
            "default_caption": "A brown bird with a long beak.",
        },
    }


# --------------------------------------------------
# 1. Single Sample Visualization
# --------------------------------------------------

def test_visualize_results_returns_figure():
    results = create_sample_results()

    fig = visualize_results(
        results,
        show=False,
    )

    assert fig is not None
    assert len(fig.axes) == 4

    plt.close(fig)


def test_visualize_results_uses_custom_title():
    results = create_sample_results()

    fig = visualize_results(
        results,
        title="Custom Bird Demo",
        show=False,
    )

    assert fig._suptitle.get_text() == "Custom Bird Demo"

    plt.close(fig)


# --------------------------------------------------
# 2. Multiple Samples Visualization
# --------------------------------------------------

def test_visualize_multiple_results_with_two_samples():
    results = {
        "Sample 1": create_sample_results(1),
        "Sample 2": create_sample_results(2),
    }

    fig = visualize_multiple_results(
        results,
        show=False,
    )

    assert len(fig.axes) == 8

    plt.close(fig)


def test_visualize_multiple_results_with_one_sample():
    results = {
        "Sample 1": create_sample_results(1),
    }

    fig = visualize_multiple_results(
        results,
        show=False,
    )

    assert len(fig.axes) == 4

    plt.close(fig)


# --------------------------------------------------
# 3. Saving Visualization
# --------------------------------------------------

def test_visualization_saves_png(tmp_path):
    results = {
        "Sample 1": create_sample_results(1),
        "Sample 2": create_sample_results(2),
    }

    output_path = tmp_path / "demo_results.png"

    fig = visualize_multiple_results(
        results,
        save_path=output_path,
        show=False,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    plt.close(fig)


def test_visualization_creates_output_directory(tmp_path):
    results = {
        "Sample 1": create_sample_results(1),
    }

    output_path = tmp_path / "nested" / "folder" / "results.png"

    fig = visualize_multiple_results(
        results,
        save_path=output_path,
        show=False,
    )

    assert output_path.exists()

    plt.close(fig)


# --------------------------------------------------
# 4. Captions and Classification Display
# --------------------------------------------------

def test_visualization_contains_all_three_captions():
    results = {
        "Sample 1": create_sample_results(1),
    }

    fig = visualize_multiple_results(
        results,
        show=False,
    )

    all_text = [
        text.get_text()
        for ax in fig.axes
        for text in ax.texts
    ]

    combined_text = " ".join(all_text)

    assert "Show-Tell v2" in combined_text
    assert "Attention v2" in combined_text
    assert "Transformer v2 (Default)" in combined_text

    plt.close(fig)


def test_visualization_contains_classification_species():
    results = {
        "Sample 1": create_sample_results(1),
    }

    fig = visualize_multiple_results(
        results,
        show=False,
    )

    all_labels = [
        label.get_text()
        for ax in fig.axes
        for label in ax.get_yticklabels()
    ]

    assert "Bird Species 1" in all_labels

    plt.close(fig)


# --------------------------------------------------
# 5. Invalid Input
# --------------------------------------------------

def test_visualization_rejects_empty_results():
    with pytest.raises(ValueError, match="cannot be empty"):
        visualize_multiple_results(
            {},
            show=False,
        )


def test_classification_title_matches_number_of_predictions():
    fig = visualize_results(create_sample_results(), show=False)

    titles = [ax.get_title() for ax in fig.axes]

    assert "Top-2 Classification" in titles

    plt.close(fig)
