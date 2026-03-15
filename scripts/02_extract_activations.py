#!/usr/bin/env python3
"""Script 02: Extract Qwen3-Omni Thinker hidden states from audio dataset."""

from pathlib import Path

import typer
from datasets import load_from_disk

from ortho_sae.config import ExtractionConfig, load_config
from ortho_sae.extraction.activation_extractor import ActivationExtractor
from ortho_sae.extraction.activation_store import ActivationStore
from ortho_sae.utils.logging import setup_logging
from ortho_sae.utils.reproducibility import seed_everything

app = typer.Typer()


@app.command()
def main(
    config: str = typer.Option(
        "configs/extraction/qwen3_omni_extract.yaml", help="Extraction config path"
    ),
    dataset_path: str = typer.Option(
        "data/processed/hf_dataset", help="Path to HF dataset on disk"
    ),
    split: str = typer.Option("train", help="Dataset split to extract from"),
    resume_from: int = typer.Option(None, help="Sample index to resume from"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Extract Thinker hidden states and save to SSD.

    This is the expensive GPU-bound step — expect overnight runs on DGX Spark.
    """
    log = setup_logging()
    seed_everything(seed)

    log.info("Loading config from %s", config)
    cfg = load_config(config, ExtractionConfig)

    log.info("Loading dataset from %s (split=%s)", dataset_path, split)
    ds = load_from_disk(dataset_path)
    dataset = ds[split]
    log.info("Dataset: %d samples", len(dataset))

    # Initialize store
    store = ActivationStore(
        base_dir=cfg.storage.base_dir,
        layers=cfg.extraction.target_layers,
    )

    # Initialize extractor and load model
    extractor = ActivationExtractor(cfg)
    extractor.load_model()

    try:
        extractor.extract_dataset(dataset, store, resume_from=resume_from)
    finally:
        extractor.unload_model()
        log.info("Done. Activations stored at %s", cfg.storage.base_dir)


if __name__ == "__main__":
    app()
