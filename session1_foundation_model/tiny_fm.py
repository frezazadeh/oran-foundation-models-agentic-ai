"""
tiny_fm.py - A tiny Foundation Model for O-RAN KPI time series
==============================================================

The same recipe as large foundation models (BERT, GPT, TimesFM, Chronos ...),
just very small so it trains on a laptop CPU in about a minute.

    KPIs (48 time steps x 4 KPIs)
        |
        v
    [1] KPI embedding      : each time step (4 numbers) -> a vector of size 64
    [2] Positional embedding: tells the model *when* each step happened
        |
        v
    [3] Transformer encoder: self-attention lets every time step look at
                             every other time step (2 layers, 4 heads)
        |
        v
    Contextual embeddings  (48 x 64)  <-- this is the reusable "knowledge"
        |
        +--> [4a] Reconstruction head  (pre-training: fill in masked KPIs)
        +--> [4b] Task heads           (fine-tuning: forecast, classify, ...)

Pre-training objective = "masked KPI modelling":
hide some time steps, ask the model to reconstruct them. No labels needed!
"""

import torch
import torch.nn as nn

N_KPIS = 4


class ORANFoundationModel(nn.Module):
    def __init__(self, n_kpis=N_KPIS, d_model=64, n_heads=4, n_layers=2, max_len=48):
        super().__init__()
        # [1] Embedding: project the 4 KPI values of one time step to d_model numbers
        self.kpi_embedding = nn.Linear(n_kpis, d_model)

        # A learned vector that replaces a time step when we hide (mask) it
        self.mask_token = nn.Parameter(torch.zeros(d_model))

        # [2] Positional embedding: one learned vector per position 0..47
        self.position_embedding = nn.Embedding(max_len, d_model)

        # [3] The Transformer encoder (the "backbone")
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            batch_first=True,       # tensors are (batch, time, features)
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

        # [4a] Pre-training head: from embedding back to the 4 KPI values
        self.reconstruction_head = nn.Linear(d_model, n_kpis)

    def encode(self, x, mask=None):
        """x: (batch, time, 4)  mask: (batch, time) bool, True = hidden.
        Returns contextual embeddings of shape (batch, time, d_model)."""
        h = self.kpi_embedding(x)
        if mask is not None:
            # replace the hidden time steps by the learned [MASK] vector
            h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)
        positions = torch.arange(x.shape[1], device=x.device)
        h = h + self.position_embedding(positions)
        return self.encoder(h)

    def forward(self, x, mask=None):
        """Reconstruct all KPIs (used for pre-training and anomaly detection)."""
        return self.reconstruction_head(self.encode(x, mask))

    def embed(self, x):
        """One vector per window (mean over time) - handy for classification."""
        return self.encode(x).mean(dim=1)


# ---------------------------------------------------------------------------
# Masking strategies used during pre-training
# ---------------------------------------------------------------------------
def random_mask(batch_size, length, ratio=0.25):
    """Hide ~25 % of time steps at random positions (like BERT)."""
    return torch.rand(batch_size, length) < ratio


def future_mask(batch_size, length, horizon=8):
    """Hide the last `horizon` steps: reconstructing them == forecasting."""
    mask = torch.zeros(batch_size, length, dtype=torch.bool)
    mask[:, -horizon:] = True
    return mask


def masked_mse(prediction, target, mask):
    """Mean squared error computed ONLY on the hidden time steps."""
    error = ((prediction - target) ** 2).mean(dim=-1)   # (batch, time)
    return (error * mask).sum() / mask.sum().clamp(min=1)


def load_pretrained(path="checkpoints/oran_fm.pt"):
    """Load the model saved by 03_pretrain_foundation_model.py."""
    import os
    if not os.path.exists(path):
        raise SystemExit(
            f"\n  '{path}' not found.\n"
            "  Run  python 03_pretrain_foundation_model.py  first.\n"
        )
    model = ORANFoundationModel()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model
