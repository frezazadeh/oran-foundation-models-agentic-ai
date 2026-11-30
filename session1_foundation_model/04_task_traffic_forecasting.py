"""
Step 4 - Downstream task A: traffic forecasting (a "load prediction xApp")
==========================================================================

Use case: a Near-RT RIC xApp predicts the PRB utilisation of the next
4 hours (8 steps) so the network can scale resources or switch off
capacity cells to save energy before the load arrives.

We compare three approaches:
  1. Naive baseline   - "the future equals the last value we saw"
  2. Zero-shot FM     - mask the future, let the pre-trained model fill it in
                        (no extra training at all!)
  3. Fine-tuned FM    - freeze the backbone, train a tiny PRB-only head
                        on a few hundred labelled days

Run:  python 04_task_traffic_forecasting.py
Out:  outputs/04_forecast_example.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from oran_data import WINDOW, load_splits
from tiny_fm import future_mask, load_pretrained

torch.manual_seed(0)
HORIZON = 8         # predict 8 steps = 4 hours
PRB = 0             # index of the prb_util KPI
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from this folder, wherever you start it
os.makedirs("outputs", exist_ok=True)

data, norm = load_splits()
X_ft, X_test = torch.tensor(data["finetune"][0]), torch.tensor(data["test"][0])
target = X_test[:, -HORIZON:, PRB]                  # what really happened


def mse(pred):
    return ((pred - target) ** 2).mean().item()


# --- 1. Naive baseline -------------------------------------------------------
naive = X_test[:, -HORIZON - 1, PRB].unsqueeze(1).repeat(1, HORIZON)

# --- 2. Zero-shot: forecasting == reconstructing a masked future ------------
fm = load_pretrained()
with torch.no_grad():
    mask = future_mask(len(X_test), WINDOW, HORIZON)
    zero_shot = fm(X_test, mask)[:, -HORIZON:, PRB]

# --- 3. Fine-tuning: frozen backbone + small trainable head -----------------
# The backbone stays exactly as pre-trained. We only train a new tiny "head"
# that turns the embeddings of the 8 hidden future steps into PRB forecasts.
for p in fm.parameters():
    p.requires_grad = False                         # freeze the foundation model

head = nn.Linear(64, 1)                             # only 65 trainable numbers
optimizer = torch.optim.Adam(head.parameters(), lr=1e-2)


def head_predict(x):
    mask = future_mask(len(x), WINDOW, HORIZON)     # hide the future
    emb = fm.encode(x, mask)                        # (batch, 48, 64)
    return head(emb[:, -HORIZON:]).squeeze(-1)      # (batch, 8)


for epoch in range(300):
    loss = ((head_predict(X_ft) - X_ft[:, -HORIZON:, PRB]) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    fine_tuned = head_predict(X_test)

# --- 4. Results --------------------------------------------------------------
print("Forecast error on unseen cells (MSE, normalised units - lower is better)")
print(f"  1. naive 'last value' baseline : {mse(naive):.3f}")
print(f"  2. zero-shot foundation model  : {mse(zero_shot):.3f}   (0 extra training)")
print(f"  3. fine-tuned head (frozen FM) : {mse(fine_tuned):.3f}   ({sum(p.numel() for p in head.parameters())} trainable params)")

# --- 5. Plot one example in real units (PRB utilisation %) ------------------
i = 5
to_pct = lambda z: 100 * (z * norm.std[PRB] + norm.mean[PRB])
t = range(WINDOW)
future_t = range(WINDOW - HORIZON, WINDOW)
plt.figure(figsize=(9, 4))
plt.plot(t, to_pct(X_test[i, :, PRB]), "k-", label="real")
plt.plot(future_t, to_pct(naive[i]), "--", label="naive")
plt.plot(future_t, to_pct(zero_shot[i]), "o-", label="zero-shot FM")
plt.plot(future_t, to_pct(fine_tuned[i]), "s-", label="fine-tuned FM")
plt.axvline(WINDOW - HORIZON - 0.5, color="grey", linestyle=":")
plt.xlabel("time step (30 min)")
plt.ylabel("PRB utilisation (%)")
plt.title("4-hour PRB utilisation forecast for an unseen cell")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/04_forecast_example.png", dpi=120)
print("\nSaved plot -> outputs/04_forecast_example.png")
print("""
Take-away: because pre-training already included 'fill in the hidden future',
the foundation model forecasts well with ZERO task-specific training.
A tiny head trained on labelled data can specialise it further (e.g. to a
new KPI or a new horizon) without touching the 100k backbone parameters.
""")
