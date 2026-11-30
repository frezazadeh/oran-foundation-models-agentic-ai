"""
Step 5 - Downstream task B: KPI anomaly detection (zero labels needed)
======================================================================

Use case: detect a degraded cell (interference, backhaul fault, software
bug ...) from its KPIs so that an rApp/xApp or an operator can react.

Idea: the foundation model has learned what NORMAL KPIs look like.
If we hide a time step and the model's guess is far from reality,
that time step is "surprising" -> probably an anomaly.

We hide every 4th step, 4 times with a shift, so each step is hidden once.

Run:  python 05_task_anomaly_detection.py
Out:  outputs/05_anomaly_example.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from oran_data import KPI_NAMES, WINDOW, inject_anomaly, load_splits
from tiny_fm import load_pretrained

rng = np.random.default_rng(1)
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from this folder, wherever you start it
os.makedirs("outputs", exist_ok=True)

# --- 1. Test data: half normal windows, half with an injected fault ---------
data, _ = load_splits()
X_test = data["test"][0]
is_anomaly = rng.random(len(X_test)) < 0.5
X_eval, fault_start = X_test.copy(), np.full(len(X_test), -1)
for i in np.where(is_anomaly)[0]:
    X_eval[i], fault_start[i] = inject_anomaly(X_test[i], rng)
X_eval = torch.tensor(X_eval)
print(f"Test windows: {len(X_eval)}  ({is_anomaly.sum()} with an injected fault)")

# --- 2. Surprise score = reconstruction error of each hidden step -----------
fm = load_pretrained()
step_error = torch.zeros(len(X_eval), WINDOW)
with torch.no_grad():
    for offset in range(4):
        mask = torch.zeros(len(X_eval), WINDOW, dtype=torch.bool)
        mask[:, offset::4] = True                       # hide every 4th step
        recon = fm(X_eval, mask)
        err = ((recon - X_eval) ** 2).mean(dim=-1)      # (windows, time)
        step_error[mask] = err[mask]

window_score = step_error.max(dim=1).values.numpy()    # most surprising step

# --- 3. Pick a threshold using normal data only (no fault labels!) ----------
# In practice: "alarm if the score is higher than 95 % of a normal week".
threshold = np.percentile(window_score[~is_anomaly], 95)
alarm = window_score > threshold

tp = (alarm & is_anomaly).sum()
fp = (alarm & ~is_anomaly).sum()
fn = (~alarm & is_anomaly).sum()
print(f"\nThreshold (95th percentile of normal scores): {threshold:.2f}")
print(f"Detected faults  (recall)   : {tp / (tp + fn):.0%}")
print(f"Correct alarms   (precision): {tp / (tp + fp):.0%}")


# Area under ROC curve: probability a faulty window scores higher than a normal one
pos, neg = window_score[is_anomaly], window_score[~is_anomaly]
auc = (pos[:, None] > neg[None, :]).mean()
print(f"ROC-AUC                     : {auc:.2f}   (0.5 = random, 1.0 = perfect)")

# --- 4. Plot one detected fault ---------------------------------------------
i = int(np.where(is_anomaly & alarm)[0][0])
fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
for ax, k in zip(axes[:2], [1, 3]):
    ax.plot(X_eval[i, :, k].numpy(), "k-")
    ax.set_ylabel(KPI_NAMES[k])
axes[2].bar(range(WINDOW), step_error[i].numpy(), color="tab:red")
axes[2].axhline(threshold, linestyle="--", color="grey", label="threshold")
axes[2].set_ylabel("surprise")
axes[2].legend()
for ax in axes:
    ax.axvspan(fault_start[i], fault_start[i] + 4, color="orange", alpha=0.3)
axes[-1].set_xlabel("time step (30 min)  - orange = injected fault")
fig.suptitle("Anomaly detection with the foundation model's reconstruction error (normalised KPIs)")
fig.tight_layout()
fig.savefig("outputs/05_anomaly_example.png", dpi=120)
print("\nSaved plot -> outputs/05_anomaly_example.png")
