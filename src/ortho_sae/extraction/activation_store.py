"""Activation storage: write and read per-sample activations on SSD."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ortho_sae.utils.logging import get_logger

log = get_logger("extraction.store")


class ActivationStore:
    """Manages per-layer activation tensors on disk.

    Directory layout::

        base_dir/
            layer_08/
                sample_000000.safetensors
                sample_000001.safetensors
                ...
            layer_18/
                ...
            manifest.json   # metadata: sample count, layers, shapes
    """

    def __init__(self, base_dir: str | Path, layers: list[int]) -> None:
        self.base_dir = Path(base_dir)
        self.layers = layers
        for layer in layers:
            (self.base_dir / f"layer_{layer:02d}").mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.base_dir / "manifest.json"
        self._count = self._load_count()

    def _load_count(self) -> int:
        if self._manifest_path.exists():
            meta = json.loads(self._manifest_path.read_text())
            return meta.get("count", 0)
        return 0

    def _save_manifest(self, extra: dict | None = None) -> None:
        meta = {
            "count": self._count,
            "layers": self.layers,
        }
        if extra:
            meta.update(extra)
        self._manifest_path.write_text(json.dumps(meta, indent=2))

    @property
    def count(self) -> int:
        return self._count

    def save_sample(
        self,
        sample_idx: int,
        hidden_states: dict[int, torch.Tensor],
        label: str | None = None,
    ) -> None:
        """Save hidden states for one sample across all target layers.

        Args:
            sample_idx: Global sample index.
            hidden_states: Mapping from layer index to tensor [seq_len, d_model].
            label: Optional label for metadata.
        """
        for layer_idx, tensor in hidden_states.items():
            layer_dir = self.base_dir / f"layer_{layer_idx:02d}"
            path = layer_dir / f"sample_{sample_idx:06d}.safetensors"
            # Store as float32 for SAE training precision
            save_file({"activations": tensor.float().cpu()}, str(path))

        self._count = max(self._count, sample_idx + 1)
        if (sample_idx + 1) % 100 == 0:
            self._save_manifest()

    def load_sample(self, sample_idx: int, layer: int) -> torch.Tensor:
        """Load activations for one sample at one layer."""
        path = self.base_dir / f"layer_{layer:02d}" / f"sample_{sample_idx:06d}.safetensors"
        data = load_file(str(path))
        return data["activations"]

    def finalize(self, labels: list[str] | None = None) -> None:
        """Save final manifest with optional label list."""
        extra = {}
        if labels:
            extra["labels"] = labels
        self._save_manifest(extra)
        log.info("Finalized store: %d samples, layers %s", self._count, self.layers)


class ActivationDataset(torch.utils.data.Dataset):
    """PyTorch Dataset that reads cached activations from an ActivationStore.

    Yields flattened activation vectors suitable for SAE training:
    each element is a single token/frame vector of shape [d_model].
    """

    def __init__(
        self,
        store_dir: str | Path,
        layer: int,
        pool: str = "none",
    ) -> None:
        """
        Args:
            store_dir: Path to ActivationStore base directory.
            layer: Which layer to load.
            pool: How to aggregate sequence dimension.
                  "none" = return all frames (seq_len, d_model) — flattened at collation.
                  "mean" = average pool to (d_model,).
        """
        self.store_dir = Path(store_dir)
        self.layer = layer
        self.pool = pool

        manifest = json.loads((self.store_dir / "manifest.json").read_text())
        self.num_samples = manifest["count"]
        self.labels: list[str] | None = manifest.get("labels")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int | str]:
        path = self.store_dir / f"layer_{self.layer:02d}" / f"sample_{idx:06d}.safetensors"
        data = load_file(str(path))
        acts = data["activations"]  # [seq_len, d_model]

        if self.pool == "mean":
            acts = acts.mean(dim=0)  # [d_model]

        result = {"activations": acts, "idx": idx}
        if self.labels:
            result["label"] = self.labels[idx]
        return result
