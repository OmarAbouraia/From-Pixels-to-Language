"""Optional Streamlit GUI for the unified demo.

    python -m pip install streamlit
    python -m streamlit run app.py

A thin layer over src.demo.UnifiedDemoPipeline: it uploads an image, calls
``pipeline.run`` and shows the result. All model loading and inference stays in
the pipeline, which is the same code ``python -m src.cli demo`` uses.
"""

import io

import streamlit as st
from matplotlib.figure import Figure
from PIL import Image

from src.demo import UnifiedDemoPipeline
from src.demo.visualization import draw_classification

OTHER_CAPTIONS = (("Show-Tell v2", "show_tell"), ("Attention v2", "attention"))


def read_image(data: bytes) -> Image.Image:
    """Decode an uploaded file, or raise ValueError if it is not a usable image."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("This file could not be read as an image. Please upload a JPG or PNG photo.") from error


def classification_figure(classification: dict) -> Figure:
    """The demo's top-k chart on its own figure (no pyplot state, so it is safe in a server)."""
    figure = Figure(figsize=(9, 3.2), layout="constrained")
    draw_classification(figure.subplots(), classification)
    return figure


@st.cache_resource(show_spinner="Loading the models (first run only)...")
def get_pipeline() -> UnifiedDemoPipeline:
    """Load the models once; Streamlit reuses them for every later run."""
    return UnifiedDemoPipeline()


def show_results(results: dict) -> None:
    top = results["classification"]["top_prediction"]
    st.subheader("Species")
    st.markdown(f"**{top['species']}** ({top['probability']:.1%} confidence)")
    st.pyplot(classification_figure(results["classification"]))

    st.subheader("Colorization")
    left, right = st.columns(2)
    left.image(results["original_image"], caption="Original")
    right.image(results["colorization"]["image"], caption="Colorized from grayscale (model output, 224 x 224)")

    st.subheader("Captions")
    captions = results["captioning"]
    st.success(f"**Transformer v2 (default)**\n\n{captions['transformer']}")
    for column, (label, key) in zip(st.columns(2), OTHER_CAPTIONS):
        column.markdown(f"**{label}**\n\n{captions[key]}")


def main() -> None:
    st.set_page_config(page_title="From Pixels to Language")
    st.title("From Pixels to Language")
    st.write("Upload a bird photo to identify the species, colorize it from grayscale and describe it in words.")

    upload = st.file_uploader("Bird image", type=["jpg", "jpeg", "png"])
    if upload is None:
        return
    try:
        image = read_image(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return
    st.image(image, caption="Uploaded image", width=350)

    if not st.button("Run Analysis", type="primary"):
        return
    try:
        pipeline = get_pipeline()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        st.error("The models could not be loaded.")
        st.code(str(error))
        return
    with st.spinner(f"Analysing on {pipeline.device}..."):
        results = pipeline.run(image)
    show_results(results)


if __name__ == "__main__":
    main()
