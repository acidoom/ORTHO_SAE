"""SAE training loop with wandb logging and checkpointing."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ortho_sae.config import SAEConfig
from ortho_sae.extraction.activation_store import ActivationDataset
from ortho_sae.sae.model import BatchTopKSAE
from ortho_sae.utils.logging import get_logger

log = get_logger("sae.trainer")


def _cosine_lr(step: int, warmup: int, total: int, base_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup:
        return base_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def _collate_frames(batch: list[dict]) -> dict:
    """Collate function that concatenates variable-length frame activations.

    For pool="none", each sample has shape [seq_len, d_model].
    We concatenate all frames into a single [total_frames, d_model] tensor.
    For pool="mean", each sample has shape [d_model] and we just stack.
    """
    acts = [item["activations"] for item in batch]
    labels = [item.get("label", "unknown") for item in batch]

    if acts[0].dim() == 1:
        # Already pooled to [d_model]
        return {"activations": torch.stack(acts), "labels": labels}
    else:
        # Frame-level: [seq_len_i, d_model] -> concatenate
        return {"activations": torch.cat(acts, dim=0), "labels": labels}


class SAETrainer:
    """Train a BatchTopK SAE on cached activations."""

    def __init__(self, cfg: SAEConfig, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Build SAE
        arch = cfg.architecture
        self.sae = BatchTopKSAE(
            d_in=arch.d_in,
            d_sae=arch.d_sae,
            k=arch.k,
        ).to(self.device)

        # Optimizer
        train = cfg.training
        self.optimizer = torch.optim.Adam(
            self.sae.parameters(),
            lr=train.lr,
            betas=tuple(train.betas),
            weight_decay=train.weight_decay,
        )

        self.global_step = 0
        self._wandb_run = None

    def _init_wandb(self, layer: int) -> None:
        """Initialize wandb run."""
        try:
            import wandb
            self._wandb_run = wandb.init(
                project=self.cfg.logging.wandb_project,
                entity=self.cfg.logging.wandb_entity,
                name=f"sae_layer_{layer:02d}",
                config={
                    "architecture": self.cfg.architecture.model_dump(),
                    "training": self.cfg.training.model_dump(),
                    "layer": layer,
                },
            )
        except ImportError:
            log.warning("wandb not installed, logging to console only")

    def _log(self, metrics: dict, step: int) -> None:
        """Log metrics to wandb and/or console."""
        if self._wandb_run:
            import wandb
            wandb.log(metrics, step=step)

    def _save_checkpoint(self, layer: int, step: int) -> None:
        """Save SAE checkpoint."""
        ckpt_dir = Path(self.cfg.checkpointing.output_dir) / f"layer_{layer:02d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"step_{step:07d}.pt"
        torch.save({
            "model_state_dict": self.sae.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "step": step,
            "config": self.cfg.model_dump(),
        }, str(path))
        log.info("Saved checkpoint: %s", path)

        # Clean old checkpoints
        keep_n = self.cfg.checkpointing.keep_last_n
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        for old in ckpts[:-keep_n]:
            old.unlink()

    def train_layer(self, layer: int) -> BatchTopKSAE:
        """Train an SAE on activations from a specific layer.

        Returns the trained SAE.
        """
        self._init_wandb(layer)
        train_cfg = self.cfg.training

        # Reset SAE weights for each layer
        self.sae._init_weights()
        self.sae.reset_tracking()
        self.sae.to(self.device)

        # Reset optimizer
        self.optimizer = torch.optim.Adam(
            self.sae.parameters(),
            lr=train_cfg.lr,
            betas=tuple(train_cfg.betas),
            weight_decay=train_cfg.weight_decay,
        )

        # Build dataset and dataloader
        dataset = ActivationDataset(
            store_dir=self.cfg.data.activations_dir,
            layer=layer,
            pool="none",  # Frame-level for maximum data
        )
        dataloader = DataLoader(
            dataset,
            batch_size=8,  # Samples per batch (frames get concatenated)
            shuffle=self.cfg.data.shuffle,
            collate_fn=_collate_frames,
            num_workers=2,
            pin_memory=True,
        )

        log.info(
            "Training SAE on layer %d: d_in=%d, d_sae=%d, k=%d, steps=%d",
            layer, self.sae.d_in, self.sae.d_sae, self.sae.k, train_cfg.training_steps,
        )

        self.sae.train()
        self.global_step = 0
        data_iter = iter(dataloader)

        pbar = tqdm(range(train_cfg.training_steps), desc=f"Layer {layer}")
        for step in pbar:
            # Get batch (cycle through dataset)
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            x = batch["activations"].to(self.device)

            # Sub-sample to training batch size if we have too many frames
            if x.shape[0] > train_cfg.batch_size:
                perm = torch.randperm(x.shape[0])[: train_cfg.batch_size]
                x = x[perm]

            # Learning rate schedule
            lr = _cosine_lr(step, train_cfg.warmup_steps, train_cfg.training_steps, train_cfg.lr)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            # Forward
            x_hat, z_sparse, z_pre = self.sae(x)
            losses = self.sae.compute_loss(x, x_hat, z_sparse, z_pre, train_cfg.auxk_coeff)

            # Backward
            self.optimizer.zero_grad()
            losses["total"].backward()
            self.optimizer.step()

            # Normalize decoder
            self.sae.normalize_decoder()

            self.global_step = step

            # Logging
            if step % self.cfg.logging.log_every == 0:
                metrics = {
                    "loss/total": losses["total"].item(),
                    "loss/mse": losses["mse"].item(),
                    "loss/auxk": losses["auxk"].item(),
                    "lr": lr,
                }
                self._log(metrics, step)
                pbar.set_postfix(mse=f"{losses['mse'].item():.4f}", lr=f"{lr:.2e}")

            # Eval metrics
            if step % self.cfg.logging.eval_every == 0 and step > 0:
                self.sae.eval()
                with torch.no_grad():
                    eval_metrics = self.sae.get_metrics(x, x_hat, z_sparse)
                self.sae.train()
                self._log({f"eval/{k}": v for k, v in eval_metrics.items()}, step)
                log.info(
                    "Step %d | L0=%.1f | ExplVar=%.3f | Dead=%.1f%%",
                    step, eval_metrics["l0"],
                    eval_metrics["explained_variance"],
                    eval_metrics["dead_features_pct"],
                )

            # Checkpointing
            if step % self.cfg.checkpointing.save_every == 0 and step > 0:
                self._save_checkpoint(layer, step)

        # Final checkpoint
        self._save_checkpoint(layer, self.global_step)

        if self._wandb_run:
            import wandb
            wandb.finish()
            self._wandb_run = None

        log.info("Training complete for layer %d", layer)
        return self.sae
