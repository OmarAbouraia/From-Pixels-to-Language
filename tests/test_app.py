"""Tests for the optional Streamlit GUI (app.py).

Streamlit is optional, so most tests replace it with a recorder. The last test
opens the real page and is skipped when Streamlit is not installed.
"""

import importlib.util
import io
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

APP = Path(__file__).resolve().parents[1] / "app.py"


def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (30, 20), "red").save(buffer, format="PNG")
    return buffer.getvalue()


RESULTS = {
    "original_image": Image.new("RGB", (30, 20)),
    "classification": {
        "predictions": [{"rank": 1, "class_index": 0, "species": "Sooty Albatross", "probability": 0.9},
                        {"rank": 2, "class_index": 1, "species": "Laysan Albatross", "probability": 0.1}],
        "top_prediction": {"rank": 1, "class_index": 0, "species": "Sooty Albatross", "probability": 0.9},
    },
    "colorization": {"image": Image.new("RGB", (224, 224))},
    "captioning": {"show_tell": "caption S", "attention": "caption A", "transformer": "caption T",
                   "default_model": "transformer", "default_caption": "caption T"},
}


@pytest.fixture
def app(monkeypatch):
    """app.py imported with a fake streamlit module (``app.st``)."""
    st = MagicMock()
    st.cache_resource = lambda **_: lambda function: function
    st.columns.side_effect = lambda n: [MagicMock() for _ in range(n)]
    monkeypatch.setitem(sys.modules, "streamlit", st)
    spec = importlib.util.spec_from_file_location("gui_app_under_test", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_read_image_accepts_images_and_rejects_other_files(app):
    image = app.read_image(png_bytes())
    assert image.mode == "RGB" and image.size == (30, 20)
    for bad in (b"not an image", b"", png_bytes()[:40]):
        with pytest.raises(ValueError, match="could not be read as an image"):
            app.read_image(bad)


def test_classification_figure_lists_every_species(app):
    axis = app.classification_figure(RESULTS["classification"]).axes[0]
    assert [label.get_text() for label in axis.get_yticklabels()] == ["Sooty Albatross", "Laysan Albatross"]


def test_nothing_runs_without_an_upload_or_a_click(app):
    app.UnifiedDemoPipeline = MagicMock()
    app.st.file_uploader.return_value = None
    app.main()
    app.st.file_uploader.return_value = MagicMock(getvalue=png_bytes)
    app.st.button.return_value = False
    app.main()
    app.UnifiedDemoPipeline.assert_not_called()


def test_run_analysis_uses_the_pipeline_and_highlights_the_transformer(app):
    app.UnifiedDemoPipeline = MagicMock()
    app.UnifiedDemoPipeline.return_value.run.return_value = RESULTS
    app.st.file_uploader.return_value = MagicMock(getvalue=png_bytes)
    app.st.button.return_value = True
    app.main()
    app.UnifiedDemoPipeline.return_value.run.assert_called_once()
    highlighted = app.st.success.call_args.args[0]
    assert "Transformer v2 (default)" in highlighted and "caption T" in highlighted
    app.st.error.assert_not_called()


def test_bad_upload_and_missing_checkpoints_show_errors(app):
    app.UnifiedDemoPipeline = MagicMock(side_effect=FileNotFoundError("missing checkpoint file(s)"))
    app.st.button.return_value = True
    app.st.file_uploader.return_value = MagicMock(getvalue=lambda: b"not an image")
    app.main()
    app.UnifiedDemoPipeline.assert_not_called()
    assert "could not be read" in app.st.error.call_args.args[0]

    app.st.file_uploader.return_value = MagicMock(getvalue=png_bytes)
    app.main()
    assert "could not be loaded" in app.st.error.call_args.args[0]
    assert "missing checkpoint" in app.st.code.call_args.args[0]


def test_real_streamlit_page_opens():
    testing = pytest.importorskip("streamlit.testing.v1")
    page = testing.AppTest.from_file(str(APP), default_timeout=120).run()
    assert not page.exception
    assert page.title[0].value == "From Pixels to Language"
