"""Streamlit dashboard for SAE feature visualization and analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def load_analysis(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def render_category_heatmap(profiles: dict[str, list[float]], top_n: int = 100) -> None:
    """Heatmap of mean feature activation per category."""
    st.subheader("Category Activation Profiles")

    labels = list(profiles.keys())
    data = np.array([profiles[l] for l in labels])

    # Select top features by variance
    variance = data.var(axis=0)
    top_idx = np.argsort(variance)[::-1][:top_n]
    data_top = data[:, top_idx]

    fig = px.imshow(
        data_top,
        labels=dict(x="SAE Feature (sorted by variance)", y="Category", color="Activation"),
        x=[str(i) for i in top_idx],
        y=labels,
        aspect="auto",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)


def render_umap_scatter(
    embeddings_2d: np.ndarray,
    labels: list[str],
) -> None:
    """UMAP 2D scatter colored by category."""
    st.subheader("UMAP Projection of SAE Activations")

    fig = px.scatter(
        x=embeddings_2d[:, 0],
        y=embeddings_2d[:, 1],
        color=labels,
        labels={"x": "UMAP-1", "y": "UMAP-2", "color": "Category"},
        opacity=0.6,
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)


def render_feature_browser(
    discriminative: dict,
    max_activating: dict,
) -> None:
    """Browse discriminative features and their max-activating examples."""
    st.subheader("Feature Browser")

    feature_type = st.selectbox(
        "Feature category",
        list(discriminative.keys()),
    )
    if feature_type:
        features = discriminative[feature_type]
        indices = features["feature_indices"]
        scores = features["scores"]

        selected_idx = st.selectbox(
            "Feature index",
            indices,
            format_func=lambda i: f"Feature {i} (score: {scores[indices.index(i)]:.2f})",
        )

        if str(selected_idx) in max_activating:
            examples = max_activating[str(selected_idx)]
            st.write(f"**Top activating examples for feature {selected_idx}:**")
            for ex in examples[:5]:
                st.write(
                    f"  Sample {ex['sample_idx']} | "
                    f"Label: {ex['label']} | "
                    f"Activation: {ex['activation']:.4f}"
                )


def render_classification_results(metrics: dict) -> None:
    """Display classification metrics and confusion matrix."""
    st.subheader("Classification Results")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col2.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    if metrics.get("auc_roc_ovr"):
        col3.metric("AUC-ROC", f"{metrics['auc_roc_ovr']:.3f}")

    # Confusion matrix
    if "confusion_matrix" in metrics:
        cm = np.array(metrics["confusion_matrix"])
        report = metrics.get("classification_report", {})
        label_names = [k for k in report if k not in ("accuracy", "macro avg", "weighted avg")]

        fig = px.imshow(
            cm,
            labels=dict(x="Predicted", y="True", color="Count"),
            x=label_names or None,
            y=label_names or None,
            text_auto=True,
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    """Main dashboard entry point."""
    st.set_page_config(page_title="ORTHO SAE Dashboard", layout="wide")
    st.title("ORTHO SAE: Urgency Feature Analysis")

    # Sidebar: select layer and analysis files
    st.sidebar.header("Configuration")
    output_dir = st.sidebar.text_input("Output directory", "outputs/features")
    output_path = Path(output_dir)

    available_layers = []
    if output_path.exists():
        for p in sorted(output_path.iterdir()):
            if p.is_dir() and p.name.startswith("layer_"):
                available_layers.append(p.name)

    if not available_layers:
        st.warning("No analysis results found. Run the analysis scripts first.")
        st.info(
            "Expected directory structure:\n"
            "```\n"
            "outputs/features/\n"
            "  layer_08/\n"
            "    profiles.json\n"
            "    discriminative.json\n"
            "    max_activating.json\n"
            "  layer_18/\n"
            "    ...\n"
            "```"
        )
        return

    selected_layer = st.sidebar.selectbox("Layer", available_layers)
    layer_dir = output_path / selected_layer

    # Load available analysis data
    profiles_path = layer_dir / "profiles.json"
    disc_path = layer_dir / "discriminative.json"
    max_act_path = layer_dir / "max_activating.json"
    clf_path = layer_dir / "classification.json"
    umap_path = layer_dir / "umap.npy"

    # Render sections
    if profiles_path.exists():
        profiles = load_analysis(profiles_path)
        render_category_heatmap(profiles)

    if umap_path.exists() and profiles_path.exists():
        embeddings = np.load(str(umap_path))
        labels_path = layer_dir / "labels.json"
        if labels_path.exists():
            labels = json.loads(labels_path.read_text())
            render_umap_scatter(embeddings, labels)

    if disc_path.exists():
        disc = load_analysis(disc_path)
        max_act = load_analysis(max_act_path) if max_act_path.exists() else {}
        render_feature_browser(disc, max_act)

    if clf_path.exists():
        clf_metrics = load_analysis(clf_path)
        render_classification_results(clf_metrics)


if __name__ == "__main__":
    main()
