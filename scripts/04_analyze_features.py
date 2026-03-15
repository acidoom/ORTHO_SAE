#!/usr/bin/env python3
"""Script 04: Analyze SAE features — discriminative features, max-activating examples, UMAP."""

from pathlib import Path

import numpy as np
import torch
import typer
import umap

from ortho_sae.config import SAEConfig, load_config
from ortho_sae.extraction.activation_store import ActivationDataset
from ortho_sae.sae.analysis import FeatureAnalyzer
from ortho_sae.sae.model import BatchTopKSAE
from ortho_sae.utils.io import save_json
from ortho_sae.utils.logging import setup_logging

app = typer.Typer()


@app.command()
def main(
    config: str = typer.Option("configs/sae/sae_train.yaml", help="SAE config path"),
    layers: str = typer.Option(None, help="Comma-separated layers (default: all from config)"),
    top_n: int = typer.Option(50, help="Number of top discriminative features"),
    device: str = typer.Option("cuda", help="Device"),
) -> None:
    """Analyze trained SAE features for urgency discrimination."""
    log = setup_logging()

    cfg = load_config(config, SAEConfig)
    target_layers = cfg.data.layers
    if layers:
        target_layers = [int(l.strip()) for l in layers.split(",")]

    for layer in target_layers:
        log.info("=" * 60)
        log.info("Analyzing layer %d", layer)
        log.info("=" * 60)

        # Load trained SAE
        model_path = Path(cfg.checkpointing.output_dir) / f"layer_{layer:02d}" / "final.pt"
        sae = BatchTopKSAE(
            d_in=cfg.architecture.d_in,
            d_sae=cfg.architecture.d_sae,
            k=cfg.architecture.k,
        )
        sae.load_state_dict(torch.load(str(model_path), map_location="cpu"))

        # Load dataset
        dataset = ActivationDataset(
            store_dir=cfg.data.activations_dir,
            layer=layer,
            pool="none",
        )

        analyzer = FeatureAnalyzer(sae, device=device)

        # 1. Compute activation profiles
        log.info("Computing activation profiles...")
        result = analyzer.compute_activation_profiles(dataset)
        profiles = result["profiles"]
        per_sample = result["per_sample"]
        labels = result["labels"]

        # 2. Find discriminative features
        log.info("Finding discriminative features...")
        discriminative = analyzer.find_discriminative_features(profiles, top_n=top_n)

        # 3. Find max-activating examples for top discriminative features
        all_disc_features = set()
        for cat_info in discriminative.values():
            all_disc_features.update(cat_info["feature_indices"][:10])  # Top 10 per category

        log.info("Finding max-activating examples for %d features...", len(all_disc_features))
        max_activating = analyzer.find_max_activating_examples(
            dataset, list(all_disc_features), top_n=10
        )

        # 4. UMAP projection
        log.info("Computing UMAP projection...")
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
        umap_embedding = reducer.fit_transform(per_sample)

        # Save results
        out_dir = Path("outputs/features") / f"layer_{layer:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        save_json({k: v.tolist() for k, v in profiles.items()}, out_dir / "profiles.json")
        save_json(discriminative, out_dir / "discriminative.json")
        save_json(
            {str(k): v for k, v in max_activating.items()},
            out_dir / "max_activating.json",
        )
        save_json(labels, out_dir / "labels.json")
        np.save(str(out_dir / "umap.npy"), umap_embedding)
        np.save(str(out_dir / "per_sample_activations.npy"), per_sample)

        log.info("Results saved to %s", out_dir)


if __name__ == "__main__":
    app()
