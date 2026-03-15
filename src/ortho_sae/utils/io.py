"""I/O utilities for saving and loading tensors and metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def save_activations_safetensors(
    tensors: dict[str, torch.Tensor],
    path: str | Path,
) -> None:
    """Save a dict of named tensors in safetensors format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def load_activations_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Load tensors from a safetensors file."""
    return load_file(str(path))


def save_activations_mmap(
    tensor: np.ndarray,
    path: str | Path,
    metadata: dict | None = None,
) -> None:
    """Save a numpy array as a memory-mapped file for zero-copy loading."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fp = np.memmap(str(path), dtype=tensor.dtype, mode="w+", shape=tensor.shape)
    fp[:] = tensor[:]
    fp.flush()
    # Save shape/dtype metadata alongside
    meta_path = path.with_suffix(".meta.json")
    meta = {"dtype": str(tensor.dtype), "shape": list(tensor.shape)}
    if metadata:
        meta.update(metadata)
    meta_path.write_text(json.dumps(meta))


def load_activations_mmap(path: str | Path) -> np.ndarray:
    """Load a memory-mapped numpy array (zero-copy, lazy)."""
    path = Path(path)
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text())
    return np.memmap(
        str(path),
        dtype=np.dtype(meta["dtype"]),
        mode="r",
        shape=tuple(meta["shape"]),
    )


def save_json(data: dict, path: str | Path) -> None:
    """Save a dict as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def load_json(path: str | Path) -> dict:
    """Load a JSON file."""
    return json.loads(Path(path).read_text())
