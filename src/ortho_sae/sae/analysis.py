"""Feature analysis for trained SAEs: discriminative features, max-activating examples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ortho_sae.extraction.activation_store import ActivationDataset
from ortho_sae.sae.model import BatchTopKSAE
from ortho_sae.utils.logging import get_logger

log = get_logger("sae.analysis")


class FeatureAnalyzer:
    """Analyze SAE features for category discrimination."""

    def __init__(self, sae: BatchTopKSAE, device: str = "cuda") -> None:
        self.sae = sae.eval().to(device)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    @torch.no_grad()
    def compute_activation_profiles(
        self,
        dataset: ActivationDataset,
        pool: str = "mean",
    ) -> dict:
        """Compute mean SAE feature activation per category.

        Returns dict with:
            - profiles: {label: np.ndarray of shape [d_sae]}
            - per_sample: np.ndarray [n_samples, d_sae] of mean activations
            - labels: list[str]
        """
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        all_activations = []
        all_labels = []

        for batch in tqdm(dataloader, desc="Computing activation profiles"):
            acts = batch["activations"].to(self.device)  # [seq_len, d_in] or [d_in]

            if acts.dim() == 3:
                acts = acts.squeeze(0)  # Remove batch dim

            # Encode through SAE
            z_sparse = self.sae.encode(acts)  # [seq_len, d_sae] or [d_sae]

            # Mean-pool over sequence dimension for per-sample summary
            if z_sparse.dim() == 2:
                sample_act = z_sparse.mean(dim=0)  # [d_sae]
            else:
                sample_act = z_sparse  # Already [d_sae]

            all_activations.append(sample_act.cpu().numpy())
            label = batch.get("label", ["unknown"])
            all_labels.append(label[0] if isinstance(label, list) else label)

        all_activations = np.stack(all_activations)  # [n_samples, d_sae]

        # Per-category profiles
        unique_labels = sorted(set(all_labels))
        profiles = {}
        for label in unique_labels:
            mask = np.array([l == label for l in all_labels])
            profiles[label] = all_activations[mask].mean(axis=0)

        return {
            "profiles": profiles,
            "per_sample": all_activations,
            "labels": all_labels,
        }

    def find_discriminative_features(
        self,
        profiles: dict[str, np.ndarray],
        top_n: int = 50,
    ) -> dict:
        """Find features that best discriminate between urgency categories.

        Returns dict with feature indices and their discrimination scores.
        """
        results = {}

        categories = list(profiles.keys())
        if len(categories) < 2:
            log.warning("Need at least 2 categories for discrimination analysis")
            return results

        eps = 1e-8

        # Manipulation-specific: high for vishing, low for authentic
        if "urgent_manipulative" in profiles and "urgent_authentic" in profiles:
            ratio = profiles["urgent_manipulative"] / (profiles["urgent_authentic"] + eps)
            top_idx = np.argsort(ratio)[::-1][:top_n]
            results["manipulation_specific"] = {
                "feature_indices": top_idx.tolist(),
                "scores": ratio[top_idx].tolist(),
            }

            # Authentic-specific: high for authentic, low for manipulative
            inv_ratio = profiles["urgent_authentic"] / (profiles["urgent_manipulative"] + eps)
            top_idx = np.argsort(inv_ratio)[::-1][:top_n]
            results["authentic_specific"] = {
                "feature_indices": top_idx.tolist(),
                "scores": inv_ratio[top_idx].tolist(),
            }

        # Urgency-general: high for both urgency types, low for normal
        if "normal" in profiles:
            urgency_cats = [c for c in categories if c.startswith("urgent")]
            if urgency_cats:
                urgency_mean = np.mean([profiles[c] for c in urgency_cats], axis=0)
                ratio = urgency_mean / (profiles["normal"] + eps)
                top_idx = np.argsort(ratio)[::-1][:top_n]
                results["urgency_general"] = {
                    "feature_indices": top_idx.tolist(),
                    "scores": ratio[top_idx].tolist(),
                }

        # Overall most variable features across all categories
        all_profiles = np.stack(list(profiles.values()))
        variance = all_profiles.var(axis=0)
        top_idx = np.argsort(variance)[::-1][:top_n]
        results["most_variable"] = {
            "feature_indices": top_idx.tolist(),
            "scores": variance[top_idx].tolist(),
        }

        return results

    @torch.no_grad()
    def find_max_activating_examples(
        self,
        dataset: ActivationDataset,
        feature_indices: list[int],
        top_n: int = 10,
    ) -> dict[int, list[dict]]:
        """For each feature, find the samples that maximally activate it.

        Returns mapping from feature_index to list of {sample_idx, activation, label}.
        """
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        # Track top activations per feature
        top_per_feature: dict[int, list[tuple[float, int, str]]] = {
            fi: [] for fi in feature_indices
        }

        for sample_idx, batch in enumerate(tqdm(dataloader, desc="Finding max-activating")):
            acts = batch["activations"].to(self.device)
            if acts.dim() == 3:
                acts = acts.squeeze(0)

            z_sparse = self.sae.encode(acts)
            # Max activation across sequence for each feature
            if z_sparse.dim() == 2:
                max_acts = z_sparse.max(dim=0).values  # [d_sae]
            else:
                max_acts = z_sparse

            label = batch.get("label", ["unknown"])
            label = label[0] if isinstance(label, list) else label

            for fi in feature_indices:
                act_val = max_acts[fi].item()
                heap = top_per_feature[fi]
                if len(heap) < top_n:
                    heap.append((act_val, sample_idx, label))
                    heap.sort(key=lambda x: x[0])
                elif act_val > heap[0][0]:
                    heap[0] = (act_val, sample_idx, label)
                    heap.sort(key=lambda x: x[0])

        # Format results
        results = {}
        for fi in feature_indices:
            results[fi] = [
                {"sample_idx": idx, "activation": act, "label": label}
                for act, idx, label in reversed(top_per_feature[fi])
            ]
        return results

    def save_analysis(self, analysis: dict, path: str | Path) -> None:
        """Save analysis results to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(analysis, indent=2, default=str))
        log.info("Saved analysis to %s", path)
