"""BatchTopK Sparse Autoencoder following Gao et al. 2024 + AudioSAE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchTopKSAE(nn.Module):
    """Sparse Autoencoder with Batch Top-K activation function.

    Architecture:
        encode: x_centered = x - b_dec
                z = ReLU(W_enc @ x_centered + b_enc)
                z_sparse = TopK(z, k)
        decode: x_hat = W_dec @ z_sparse + b_dec

    The decoder columns are constrained to unit norm after each update.
    Uses AuxK loss to prevent dead features (Gao et al. 2024).
    """

    def __init__(
        self,
        d_in: int = 2048,
        d_sae: int = 16384,
        k: int = 50,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k

        # Encoder
        self.W_enc = nn.Linear(d_in, d_sae)

        # Decoder (no bias — b_dec is separate and shared)
        self.W_dec = nn.Linear(d_sae, d_in, bias=False)

        # Decoder bias (shared as pre-encoder centering)
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        # Initialize
        self._init_weights()

        # Dead feature tracking
        self.register_buffer("feature_activation_count", torch.zeros(d_sae, dtype=torch.long))
        self.register_buffer("num_tokens_seen", torch.tensor(0, dtype=torch.long))

    def _init_weights(self) -> None:
        """Kaiming uniform for encoder, decoder initialized to unit-norm columns."""
        nn.init.kaiming_uniform_(self.W_enc.weight)
        nn.init.zeros_(self.W_enc.bias)
        nn.init.kaiming_uniform_(self.W_dec.weight)
        # Normalize decoder columns
        with torch.no_grad():
            self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to sparse feature activations.

        Args:
            x: Input tensor [batch, d_in].

        Returns:
            Sparse activations [batch, d_sae] with at most k non-zero entries per row.
        """
        x_centered = x - self.b_dec
        z = F.relu(self.W_enc(x_centered))
        return self._topk(z)

    def _topk(self, z: torch.Tensor) -> torch.Tensor:
        """Apply top-k sparsity: zero out all but top-k activations."""
        topk_vals, topk_idx = torch.topk(z, self.k, dim=-1)
        z_sparse = torch.zeros_like(z)
        z_sparse.scatter_(-1, topk_idx, topk_vals)
        return z_sparse

    def decode(self, z_sparse: torch.Tensor) -> torch.Tensor:
        """Decode sparse features back to input space."""
        return self.W_dec(z_sparse) + self.b_dec

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass.

        Returns:
            (x_hat, z_sparse, z_pre_topk) — reconstruction, sparse codes, pre-topk activations.
        """
        x_centered = x - self.b_dec
        z_pre = F.relu(self.W_enc(x_centered))
        z_sparse = self._topk(z_pre)
        x_hat = self.W_dec(z_sparse) + self.b_dec

        # Track feature activations for dead feature detection
        with torch.no_grad():
            active_mask = z_sparse > 0  # [batch, d_sae]
            self.feature_activation_count += active_mask.sum(dim=0).long()
            self.num_tokens_seen += x.shape[0]

        return x_hat, z_sparse, z_pre

    def compute_loss(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        z_sparse: torch.Tensor,
        z_pre: torch.Tensor,
        auxk_coeff: float = 1 / 32,
    ) -> dict[str, torch.Tensor]:
        """Compute reconstruction loss + AuxK dead feature loss.

        Args:
            x: Original input [batch, d_in].
            x_hat: Reconstruction [batch, d_in].
            z_sparse: Sparse activations [batch, d_sae].
            z_pre: Pre-topk activations [batch, d_sae].
            auxk_coeff: Weight for auxiliary loss.

        Returns:
            Dict with 'total', 'mse', 'auxk' losses.
        """
        # MSE reconstruction loss
        mse_loss = F.mse_loss(x_hat, x)

        # AuxK loss: encourage dead features to activate
        # Dead features = those that haven't activated in the current batch
        dead_mask = (z_sparse.sum(dim=0) == 0)  # [d_sae]
        if dead_mask.any():
            # For dead features, compute what their activation would be
            dead_pre = z_pre[:, dead_mask]  # [batch, n_dead]
            if dead_pre.shape[1] > 0:
                # TopK among dead features only
                k_aux = min(self.k, dead_pre.shape[1])
                dead_topk_vals, dead_topk_idx = torch.topk(dead_pre, k_aux, dim=-1)
                dead_sparse = torch.zeros_like(dead_pre)
                dead_sparse.scatter_(-1, dead_topk_idx, dead_topk_vals)
                # Reconstruct using only dead features
                dead_decoder = self.W_dec.weight[:, dead_mask]  # [d_in, n_dead]
                dead_recon = dead_sparse @ dead_decoder.T  # [batch, d_in]
                # Residual that the main features didn't explain
                residual = x - x_hat
                auxk_loss = F.mse_loss(dead_recon, residual)
            else:
                auxk_loss = torch.tensor(0.0, device=x.device)
        else:
            auxk_loss = torch.tensor(0.0, device=x.device)

        total = mse_loss + auxk_coeff * auxk_loss

        return {
            "total": total,
            "mse": mse_loss,
            "auxk": auxk_loss,
        }

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Constrain decoder columns to unit norm (call after each optimizer step)."""
        self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=1)

    @torch.no_grad()
    def get_metrics(self, x: torch.Tensor, x_hat: torch.Tensor, z_sparse: torch.Tensor) -> dict:
        """Compute evaluation metrics."""
        # L0: average number of active features per token
        l0 = (z_sparse > 0).float().sum(dim=-1).mean().item()

        # Explained variance
        total_var = x.var(dim=0).sum()
        residual_var = (x - x_hat).var(dim=0).sum()
        explained_var = (1 - residual_var / total_var).item()

        # Dead features: features that haven't activated
        dead_pct = (self.feature_activation_count == 0).float().mean().item() * 100

        return {
            "l0": l0,
            "explained_variance": explained_var,
            "dead_features_pct": dead_pct,
        }

    def reset_tracking(self) -> None:
        """Reset feature activation counters."""
        self.feature_activation_count.zero_()
        self.num_tokens_seen.zero_()
