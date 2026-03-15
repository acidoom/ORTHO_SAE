#!/usr/bin/env python3
"""Script 05: Train classifiers on SAE features and evaluate."""

import json
from pathlib import Path

import numpy as np
import typer

from ortho_sae.analysis.classifier import SAEFeatureClassifier, pca_baseline
from ortho_sae.utils.io import save_json
from ortho_sae.utils.logging import setup_logging

app = typer.Typer()


@app.command()
def main(
    features_dir: str = typer.Option("outputs/features", help="Feature analysis output dir"),
    activations_dir: str = typer.Option("data/activations", help="Raw activations dir"),
    layers: str = typer.Option(None, help="Comma-separated layers (default: all found)"),
    top_k_features: int = typer.Option(50, help="Number of top features for ablation"),
) -> None:
    """Train logistic regression on SAE features and compare with baselines."""
    log = setup_logging()

    features_path = Path(features_dir)

    # Find available layers
    if layers:
        target_layers = [f"layer_{int(l.strip()):02d}" for l in layers.split(",")]
    else:
        target_layers = sorted(
            [d.name for d in features_path.iterdir() if d.is_dir() and d.name.startswith("layer_")]
        )

    for layer_name in target_layers:
        log.info("=" * 60)
        log.info("Classifying with %s", layer_name)
        log.info("=" * 60)

        layer_dir = features_path / layer_name

        # Load per-sample activations and labels
        per_sample = np.load(str(layer_dir / "per_sample_activations.npy"))
        labels = json.loads((layer_dir / "labels.json").read_text())

        # Load discriminative feature indices
        disc = json.loads((layer_dir / "discriminative.json").read_text())

        # Simple train/test split (use stored split info if available)
        # For now, use 80/20 split
        n = len(labels)
        split_idx = int(n * 0.8)
        indices = np.random.RandomState(42).permutation(n)

        train_idx = indices[:split_idx]
        test_idx = indices[split_idx:]

        train_features = per_sample[train_idx]
        test_features = per_sample[test_idx]
        train_labels = [labels[i] for i in train_idx]
        test_labels = [labels[i] for i in test_idx]

        results = {}

        # 1. Full SAE features
        log.info("Training on all SAE features...")
        clf = SAEFeatureClassifier()
        results["all_features"] = clf.train_and_evaluate(
            train_features, train_labels, test_features, test_labels
        )

        # 2. Top-k discriminative features
        if "most_variable" in disc:
            top_features = disc["most_variable"]["feature_indices"][:top_k_features]
            log.info("Training on top %d features...", len(top_features))
            clf2 = SAEFeatureClassifier()
            results["top_k_features"] = clf2.train_and_evaluate(
                train_features, train_labels, test_features, test_labels,
                feature_subset=top_features,
            )

        # 3. PCA baseline (on raw activations, not SAE features)
        log.info("Training PCA baseline...")
        results["pca_baseline"] = pca_baseline(
            train_features, train_labels, test_features, test_labels,
            n_components=min(50, train_features.shape[1]),
        )

        # Save results
        # Remove non-serializable feature_importance for now
        for key in results:
            results[key].pop("feature_importance", None)

        save_json(results, layer_dir / "classification.json")
        log.info("Classification results saved to %s", layer_dir / "classification.json")

        # Summary
        for name, m in results.items():
            log.info(
                "  %s: accuracy=%.3f, macro_f1=%.3f",
                name, m["accuracy"], m["macro_f1"],
            )


if __name__ == "__main__":
    app()
