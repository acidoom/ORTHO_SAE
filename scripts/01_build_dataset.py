#!/usr/bin/env python3
"""Script 01: Build the urgency detection dataset from all sources."""

from pathlib import Path

import typer

from ortho_sae.config import DatasetConfig, load_config
from ortho_sae.data.dataset_builder import build_dataset
from ortho_sae.utils.logging import setup_logging
from ortho_sae.utils.reproducibility import seed_everything

app = typer.Typer()


@app.command()
def main(
    config: str = typer.Option("configs/data/dataset_config.yaml", help="Dataset config path"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Download, process, segment, and label all audio data."""
    log = setup_logging()
    seed_everything(seed)

    log.info("Loading config from %s", config)
    cfg = load_config(config, DatasetConfig)

    log.info("Building dataset...")
    ds = build_dataset(cfg)

    # Save dataset
    output_dir = Path(cfg.output["processed_dir"]) / "hf_dataset"
    ds.save_to_disk(str(output_dir))
    log.info("Dataset saved to %s", output_dir)

    # Print summary
    for split_name, split_ds in ds.items():
        log.info("  %s: %d samples", split_name, len(split_ds))
        if "label" in split_ds.column_names:
            from collections import Counter
            label_counts = Counter(split_ds["label"])
            for label, count in sorted(label_counts.items()):
                log.info("    %s: %d", label, count)


if __name__ == "__main__":
    app()
