"""Activation extractor for Qwen3-Omni-30B-A3B.

Loads the model in BF16, runs forward passes on audio inputs,
and captures Thinker hidden states at specified layers.
"""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText

from ortho_sae.config import ExtractionConfig
from ortho_sae.extraction.activation_store import ActivationStore
from ortho_sae.utils.logging import get_logger

log = get_logger("extraction.extractor")


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class ActivationExtractor:
    """Extract Thinker hidden states from Qwen3-Omni on audio inputs."""

    def __init__(self, cfg: ExtractionConfig) -> None:
        self.cfg = cfg
        self.target_layers = cfg.extraction.target_layers
        self.model = None
        self.processor = None

    def load_model(self) -> None:
        """Load Qwen3-Omni model and processor."""
        model_name = self.cfg.model.name
        dtype = DTYPE_MAP.get(self.cfg.model.dtype, torch.bfloat16)

        log.info("Loading processor from %s ...", model_name)
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

        log.info("Loading model %s in %s ...", model_name, self.cfg.model.dtype)
        model_kwargs = {
            "torch_dtype": dtype,
            "device_map": self.cfg.model.device_map,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        # Only add flash attention if configured (requires flash-attn package)
        if self.cfg.model.attn_implementation:
            model_kwargs["attn_implementation"] = self.cfg.model.attn_implementation

        # Quantization (4-bit or 8-bit via bitsandbytes)
        if self.cfg.model.quantization:
            from transformers import BitsAndBytesConfig
            if self.cfg.model.quantization == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type="nf4",
                )
            elif self.cfg.model.quantization == "8bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
            log.info("Using %s quantization", self.cfg.model.quantization)

        # Qwen3-Omni uses a conditional generation model class
        # Try the specific class first, fall back to auto
        try:
            from transformers import Qwen3OmniMoeForConditionalGeneration
        except ImportError:
            Qwen3OmniMoeForConditionalGeneration = None

        if Qwen3OmniMoeForConditionalGeneration is not None:
            # Patch: checkpoint config contains use_sliding_window but some
            # transformers versions omit it from the sub-config classes.
            from transformers.models.qwen3_omni_moe import configuration_qwen3_omni_moe as _qcfg
            for _cls_name in dir(_qcfg):
                _cls = getattr(_qcfg, _cls_name)
                if isinstance(_cls, type) and hasattr(_cls, "model_type"):
                    if not hasattr(_cls, "use_sliding_window"):
                        _cls.use_sliding_window = False

            self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                model_name, **model_kwargs
            )
        else:
            log.warning("Qwen3-specific class not found, using AutoModel")
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_name, **model_kwargs
            )

        self.model.eval()
        log.info("Model loaded. Device map: %s", getattr(self.model, "hf_device_map", "N/A"))

    def unload_model(self) -> None:
        """Free model memory."""
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        torch.cuda.empty_cache()
        log.info("Model unloaded, CUDA cache cleared")

    def _prepare_audio_input(self, audio_array, sr: int = 16000) -> dict:
        """Prepare audio input for the model using the processor."""
        import numpy as np

        # Qwen3-Omni expects a chat-style input with audio
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio_array},
                    {"type": "text", "text": "Listen to this audio."},
                ],
            }
        ]
        # Step 1: get formatted text with audio placeholder tokens
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        # Step 2: process text + audio together to get all model inputs
        audio = np.array(audio_array, dtype=np.float32) if not isinstance(audio_array, np.ndarray) else audio_array
        inputs = self.processor(
            text=text,
            audio=[audio],
            return_tensors="pt",
            padding=True,
        )
        # Move to model device and match dtype for float tensors
        dtype = next(self.model.thinker.parameters()).dtype
        inputs = {
            k: v.to(device=self.model.device, dtype=dtype) if v.is_floating_point()
            else v.to(self.model.device) if isinstance(v, torch.Tensor)
            else v
            for k, v in inputs.items()
        }
        return inputs

    @torch.no_grad()
    def extract_single(
        self,
        audio_array,
        sr: int = 16000,
    ) -> dict[int, torch.Tensor]:
        """Extract hidden states for a single audio sample.

        Returns mapping from layer index to tensor [seq_len, d_model].
        """
        inputs = self._prepare_audio_input(audio_array, sr)

        # Forward pass through the thinker (not the top-level composite model)
        outputs = self.model.thinker(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        # outputs.hidden_states is a tuple of (num_layers + 1) tensors
        # Index 0 = embedding output, index i = layer i output
        hidden_states = outputs.hidden_states

        result = {}
        for layer_idx in self.target_layers:
            # +1 because index 0 is the embedding layer
            hs = hidden_states[layer_idx + 1]  # [batch=1, seq_len, d_model]
            result[layer_idx] = hs.squeeze(0)  # [seq_len, d_model]

        return result

    def extract_dataset(
        self,
        dataset: Dataset,
        store: ActivationStore,
        resume_from: int | None = None,
    ) -> None:
        """Extract activations for all samples in a dataset.

        Saves incrementally to the ActivationStore for crash recovery.
        """
        start_idx = resume_from or self.cfg.runtime.resume_from or 0
        labels = []

        log.info(
            "Extracting activations for %d samples (starting from %d), layers %s",
            len(dataset), start_idx, self.target_layers,
        )

        for idx in tqdm(range(start_idx, len(dataset)), desc="Extracting"):
            sample = dataset[idx]
            audio = sample["audio"]

            # HF Audio column provides {"array": np.ndarray, "sampling_rate": int}
            audio_array = audio["array"]
            sr = audio["sampling_rate"]

            try:
                hidden_states = self.extract_single(audio_array, sr)
                label = sample.get("label", "unknown")
                store.save_sample(idx, hidden_states, label=label)
                labels.append(label)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    log.error("OOM at sample %d, skipping. Consider shorter audio.", idx)
                    torch.cuda.empty_cache()
                    labels.append("_skipped")
                    continue
                raise

            # Periodic progress checkpoint
            if (idx + 1) % self.cfg.runtime.checkpoint_every == 0:
                log.info("Checkpoint at sample %d / %d", idx + 1, len(dataset))
                store.finalize(labels)

        store.finalize(labels)
        log.info("Extraction complete: %d samples", len(labels))
