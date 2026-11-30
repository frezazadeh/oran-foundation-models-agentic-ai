"""
Step 3 - Pre-train the O-RAN foundation model (self-supervised)
===============================================================

We train on the *unlabelled* pre-training cells with one simple task:
"Some KPI time steps are hidden - reconstruct them."

Two kinds of masks are mixed:
  * random mask  - hide 25 % of steps anywhere   (learn correlations)
  * future mask  - hide the last 8 steps         (learn to forecast)

Run:  python 03_pretrain_foundation_model.py      (~1 minute on a laptop CPU)
Out:  checkpoints/oran_fm.pt
"""

import os

import torch

from oran_data import WINDOW, load_splits
from tiny_fm import ORANFoundationModel, future_mask, masked_mse, random_mask

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from this folder, wherever you start it
torch.manual_seed(0)
EPOCHS = 15
BATCH_SIZE = 64

# --- 1. Data: only the inputs X, the labels are NOT used -------------------
data, _ = load_splits()
X_pre = torch.tensor(data["pretrain"][0])
X_test = torch.tensor(data["test"][0])
print(f"Pre-training windows: {len(X_pre)}  (no labels used)")

# --- 2. Model + optimiser ---------------------------------------------------
model = ORANFoundationModel()
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters    : {n_params:,}   (GPT-3 has 175,000,000,000)\n")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)


def make_mask(batch_size):
    """Half of the batches use random masks, half use future masks."""
    if torch.rand(1).item() < 0.5:
        return random_mask(batch_size, WINDOW)
    return future_mask(batch_size, WINDOW)


# --- 3. Training loop -------------------------------------------------------
for epoch in range(1, EPOCHS + 1):
    model.train()
    shuffled = X_pre[torch.randperm(len(X_pre))]
    total_loss = 0.0
    for i in range(0, len(shuffled), BATCH_SIZE):
        x = shuffled[i:i + BATCH_SIZE]
        mask = make_mask(len(x))

        prediction = model(x, mask)                 # forward pass
        loss = masked_mse(prediction, x, mask)      # error on hidden steps only

        optimizer.zero_grad()
        loss.backward()                             # back-propagation
        optimizer.step()                            # update weights
        total_loss += loss.item() * len(x)

    # evaluate on cells the model has never seen
    model.eval()
    with torch.no_grad():
        m = random_mask(len(X_test), WINDOW)
        test_loss = masked_mse(model(X_test, m), X_test, m).item()
    print(f"epoch {epoch:2d} | train loss {total_loss / len(X_pre):.3f} | test loss {test_loss:.3f}")

# --- 4. Save the backbone for the downstream tasks --------------------------
os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), "checkpoints/oran_fm.pt")
print("\nSaved -> checkpoints/oran_fm.pt")
print("A loss of 1.0 means 'no better than guessing the average'. Lower is better.")
