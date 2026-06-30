"""Streamlit web application for the Brain Tumor MRI Classifier.

Provides an interactive interface to upload an MRI scan, run
inference with a trained model, visualize class probabilities, and
inspect a Grad-CAM explanation of the prediction.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))

from src import config  # noqa: E402
from src.gradcam import GradCAMExplainer  # noqa: E402
from src.model import build_model  # noqa: E402
from src.predict import load_image_rgb, predict_probabilities_tta, preprocess_image  # noqa: E402
from src.utils import get_model_size_mb, load_checkpoint, load_json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_model(model_name: str, checkpoint_path: str):
    """Load and cache a trained model for inference.

    Args:
        model_name: Architecture name (e.g. ``"efficientnet_b0"``).
        checkpoint_path: Path to the trained checkpoint file.

    Returns:
        A tuple of (model in eval mode, checkpoint metadata dict),
        or ``(None, None)`` if no checkpoint is found.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        return None, None

    model = build_model(model_name=model_name, pretrained=False).to(config.DEVICE)
    checkpoint = load_checkpoint(path, model, map_location=config.DEVICE)
    model.eval()
    return model, checkpoint


@st.cache_data(show_spinner=False)
def get_evaluation_summary(model_name: str) -> Optional[Dict]:
    """Load a cached evaluation summary for the given model, if available.

    Args:
        model_name: Architecture name used to locate the summary file.

    Returns:
        The evaluation summary dictionary, or ``None`` if not found.
    """
    summary_path = config.PREDICTIONS_DIR / f"evaluation_summary_{model_name}.json"
    if not summary_path.exists():
        return None
    return load_json(summary_path)


def render_sidebar() -> str:
    """Render the sidebar with model selection and metadata.

    Returns:
        The currently selected model architecture name.
    """
    st.sidebar.title("⚙️ Configuration")
    model_name = st.sidebar.selectbox(
        "Model architecture",
        options=config.AVAILABLE_MODELS,
        index=config.AVAILABLE_MODELS.index(config.MODEL_NAME),
        help="Select which trained backbone to use for inference.",
    )

    checkpoint_path = config.get_checkpoint_path(model_name)
    model, checkpoint = get_model(model_name, str(checkpoint_path))

    st.sidebar.markdown("### 📦 Model Information")
    if model is not None:
        size_mb = get_model_size_mb(model)
        st.sidebar.metric("Model size", f"{size_mb:.1f} MB")
        st.sidebar.metric("Checkpoint epoch", checkpoint.get("epoch", "N/A"))
        ckpt_metrics = checkpoint.get("metrics", {})
        if "valid_acc" in ckpt_metrics:
            st.sidebar.metric("Validation accuracy", f"{ckpt_metrics['valid_acc'] * 100:.2f}%")
    else:
        st.sidebar.warning(
            "No trained checkpoint found at "
            f"`{checkpoint_path}`. Train this model first using `src/train.py`."
        )

    st.sidebar.markdown("### 📊 Test Performance")
    summary = get_evaluation_summary(model_name)
    if summary is not None:
        metrics = summary.get("test_metrics", {})
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
        col2.metric("F1 Score", f"{metrics.get('f1', 0) * 100:.2f}%")
        col1.metric("Precision", f"{metrics.get('precision', 0) * 100:.2f}%")
        col2.metric("Recall", f"{metrics.get('recall', 0) * 100:.2f}%")
        latency = summary.get("avg_inference_latency_ms")
        if latency is not None:
            st.sidebar.metric("Avg. inference time", f"{latency:.2f} ms")
    else:
        st.sidebar.info("Run `src/evaluate.py` to populate test performance metrics.")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "Built with **PyTorch**, **Grad-CAM**, and **Streamlit**.\n\n"
        "⚠️ For research and educational purposes only — not a medical device."
    )

    return model_name


def render_prediction_section(model_name: str) -> None:
    """Render the main upload-and-predict workflow.

    Args:
        model_name: The currently selected model architecture name.
    """
    st.title("🧠 Brain Tumor MRI Classifier")
    st.caption(
        "Upload a brain MRI scan to classify it as Glioma, Meningioma, "
        "Pituitary Tumor, or No Tumor — with an explainable Grad-CAM heatmap."
    )

    checkpoint_path = config.get_checkpoint_path(model_name)
    model, _ = get_model(model_name, str(checkpoint_path))
    if model is None:
        st.error(
            "No trained model checkpoint was found. Please train this model "
            f"first (`python -m src.train --model {model_name}`) so that "
            f"`{checkpoint_path}` exists."
        )
        return

    uploaded_file = st.file_uploader(
        "Upload an MRI image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
    )

    if uploaded_file is None:
        st.info("👆 Upload an MRI image to get started.")
        return

    col_image, col_results = st.columns([1, 1.3])

    with col_image:
        st.subheader("Uploaded MRI")
        pil_image = Image.open(uploaded_file).convert("RGB")
        st.image(pil_image, use_container_width=True)

        use_tta = st.checkbox(
            "Use Test Time Augmentation",
            value=False,
            help="Average predictions over multiple augmented views for a more robust result (slower).",
        )
        predict_clicked = st.button("🔍 Predict", type="primary", use_container_width=True)

    if not predict_clicked:
        return

    with st.spinner("Running inference..."):
        image_rgb = np.array(pil_image)
        input_tensor, resized_float_rgb = preprocess_image(image_rgb)
        input_tensor = input_tensor.to(config.DEVICE)

        if use_tta:
            probabilities = predict_probabilities_tta(model, image_rgb, device=config.DEVICE)
        else:
            with torch.no_grad():
                logits = model(input_tensor)
                probabilities = F.softmax(logits, dim=1).cpu().numpy()[0]

        predicted_idx = int(np.argmax(probabilities))
        predicted_class_key = config.CLASS_NAMES[predicted_idx]
        predicted_label = config.CLASS_DISPLAY_NAMES[predicted_class_key]
        confidence = float(probabilities[predicted_idx])

        explainer = GradCAMExplainer(model, model_name)
        try:
            _, overlay = explainer.generate(input_tensor, resized_float_rgb, predicted_idx)
        finally:
            explainer.close()

    with col_results:
        st.subheader("Prediction")

        if predicted_class_key == "notumor":
            st.success(f"**{predicted_label}** ({confidence * 100:.2f}% confidence)")
        else:
            st.warning(f"**{predicted_label}** detected ({confidence * 100:.2f}% confidence)")

        prob_df = pd.DataFrame(
            {
                "Class": [config.CLASS_DISPLAY_NAMES[c] for c in config.CLASS_NAMES],
                "Probability": [float(p) for p in probabilities],
            }
        ).sort_values("Probability", ascending=False)

        st.markdown("**Class probabilities**")
        st.bar_chart(prob_df.set_index("Class"), use_container_width=True)
        st.dataframe(
            prob_df.assign(Probability=lambda df: (df["Probability"] * 100).round(2).astype(str) + " %"),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("🔥 Grad-CAM Explanation")
    st.caption(
        "Highlighted regions indicate areas of the MRI scan that most "
        "influenced the model's prediction."
    )
    gradcam_col1, gradcam_col2 = st.columns(2)
    gradcam_col1.image(
        (resized_float_rgb * 255).astype("uint8"),
        caption="Preprocessed input",
        use_container_width=True,
    )
    gradcam_col2.image(overlay, caption="Grad-CAM heatmap overlay", use_container_width=True)


def main() -> None:
    """Application entry point."""
    config.ensure_directories()
    model_name = render_sidebar()
    render_prediction_section(model_name)


if __name__ == "__main__":
    main()
