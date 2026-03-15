#!/usr/bin/env python3
"""Script 03: Train BatchTopK SAEs on cached activations."""

from pathlib import Path

import torch
import typer

from ortho_sae.config import SAEConfig, load_config
from ortho_sae.sae.trainer import SAETrainer
from ortho_sae.utils.logging import setup_logging
from ortho_sae.utils.reproducibility import seed_everything

app = typer.Typer()


@app.command()
def main(
    config: str = typer.Option("configs/sae/sae_train.yaml", help="SAE training config path"),
    layers: str = typer.Option(None, help="Comma-separated layer indices (default: all from config)"),
    device: str = typer.Option("cuda", help="Device (cuda, cpu, mps)"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Train one SAE per target layer on cached activations.

    Run this AFTER extracting activations (script 02). The Qwen3-Omni model
    should be unloaded — SAE training uses <2 GB memory.
    """
    log = setup_logging()
    seed_everything(seed)

    log.info("Loading config from %s", config)
    cfg = load_config(config, SAEConfig)

    # Override layers if specified
    target_layers = cfg.data.layers
    if layers:
        target_layers = [int(l.strip()) for l in layers.split(",")]

    log.info("Training SAEs on layers: %s", target_layers)
    log.info("Architecture: d_in=%d, d_sae=%d, k=%d", cfg.architecture.d_in, cfg.architecture.d_sae, cfg.architecture.k)

    trainer = SAETrainer(cfg, device=device)

    for layer in target_layers:
        log.info("=" * 60)
        log.info("Training SAE for layer %d", layer)
        log.info("=" * 60)
        sae = trainer.train_layer(layer)

        # Save final model
        final_dir = Path(cfg.checkpointing.output_dir) / f"layer_{layer:02d}"
        final_dir.mkdir(parents=True, exist_ok=True)
        torch.save(sae.state_dict(), str(final_dir / "final.pt"))
        log.info("Saved final SAE to %s", final_dir / "final.pt")


if __name__ == "__main__":
    app()
