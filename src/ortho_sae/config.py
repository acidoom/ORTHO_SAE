"""Configuration models for ORTHO SAE experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Dataset config
# ---------------------------------------------------------------------------

class DataSourceConfig(BaseModel):
    label: str | None = None
    raw_dir: str
    url: str | None = None
    dataset_id: str | None = None
    label_map: dict[str, str] | None = None


class ProcessingConfig(BaseModel):
    sample_rate: int = 16000
    mono: bool = True
    segment_duration_s: float = 12.0
    min_duration_s: float = 3.0


class SplitConfig(BaseModel):
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15
    seed: int = 42


class DatasetConfig(BaseModel):
    sources: dict[str, DataSourceConfig]
    processing: ProcessingConfig
    split: SplitConfig
    output: dict[str, str]


# ---------------------------------------------------------------------------
# Extraction config
# ---------------------------------------------------------------------------

class ModelConfig(BaseModel):
    name: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    dtype: str = "bfloat16"
    device_map: str = "auto"
    attn_implementation: str = "sdpa"
    quantization: str | None = None  # "4bit" or "8bit"


class ExtractionParams(BaseModel):
    target_layers: list[int] = [8, 18, 32, 44]
    output_hidden_states: bool = True
    save_format: str = "safetensors"


class RuntimeConfig(BaseModel):
    num_workers: int = 4
    pin_memory: bool = True
    resume_from: int | None = None
    checkpoint_every: int = 100


class ExtractionConfig(BaseModel):
    model: ModelConfig = ModelConfig()
    extraction: ExtractionParams = ExtractionParams()
    runtime: RuntimeConfig = RuntimeConfig()


# ---------------------------------------------------------------------------
# SAE config
# ---------------------------------------------------------------------------

class SAEArchitectureConfig(BaseModel):
    type: str = "batch_topk"
    d_in: int = 2048
    d_sae: int = 16384
    k: int = 50


class SAETrainingConfig(BaseModel):
    lr: float = 5e-4
    betas: list[float] = [0.9, 0.999]
    weight_decay: float = 0.0
    batch_size: int = 512
    training_steps: int = 100_000
    warmup_steps: int = 1000
    auxk_coeff: float = 1 / 32


class CheckpointConfig(BaseModel):
    output_dir: str = "outputs/sae_checkpoints"
    save_every: int = 10_000
    keep_last_n: int = 3


class LoggingConfig(BaseModel):
    wandb_project: str = "ortho-sae"
    wandb_entity: str | None = None
    log_every: int = 50
    eval_every: int = 500


class SAEDataConfig(BaseModel):
    activations_dir: str = "activations"
    shuffle: bool = True
    layers: list[int] = [8, 18, 32, 44]


class SAEConfig(BaseModel):
    architecture: SAEArchitectureConfig = SAEArchitectureConfig()
    training: SAETrainingConfig = SAETrainingConfig()
    checkpointing: CheckpointConfig = CheckpointConfig()
    logging: LoggingConfig = LoggingConfig()
    data: SAEDataConfig = SAEDataConfig()


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_config(path: str | Path, config_cls: type[BaseModel]) -> BaseModel:
    """Load a YAML config file into a Pydantic model."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return config_cls.model_validate(raw)
