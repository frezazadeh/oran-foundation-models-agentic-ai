"""
Step 6 - Downstream task C: which vertical industry is this cell serving?
=========================================================================

Use case: automatically recognise the traffic type of a cell (eMBB city
centre, URLLC factory, mMTC IoT) to apply the right slice policy / SLA.

The point of this step: FEW-SHOT learning. Labelled network data is
expensive, so we only give the model 5 labelled days per slice and compare:

  A. a randomly initialised Transformer (no pre-training)
  B. our pre-trained foundation model

In both cases the backbone is frozen and only a linear classifier is trained
on top of the window embedding ("linear probing").

To make it realistic we remove each window's own average level and scale
("instance normalisation"): cells differ in bandwidth, antenna, vendor ...
so the absolute numbers are not reliable. The model must recognise the
SHAPE of the day: evening peak (eMBB), work shift (URLLC), bursts (mMTC).

Run:  python 06_task_slice_classification.py
"""

import os

import numpy as np
import torch
import torch.nn as nn

from oran_data import SLICES, load_splits
from tiny_fm import ORANFoundationModel, load_pretrained

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from this folder, wherever you start it
torch.manual_seed(0)
SHOTS_PER_SLICE = 5

# --- 1. A tiny labelled training set: 5 windows per slice ------------------
data, _ = load_splits()
X_ft, y_ft = data["finetune"]
y_test = torch.tensor(data["test"][1])


def instance_normalise(X):
    """Each window, each KPI: subtract its own mean, divide by its own std."""
    return (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-6)


X_ft = instance_normalise(X_ft)
X_test = torch.tensor(instance_normalise(data["test"][0]))

rng = np.random.default_rng(0)
few_idx = np.concatenate([
    rng.choice(np.where(y_ft == c)[0], SHOTS_PER_SLICE, replace=False)
    for c in range(len(SLICES))
])
X_few, y_few = torch.tensor(X_ft[few_idx]), torch.tensor(y_ft[few_idx])
print(f"Labelled training windows: {len(X_few)}   |   test windows: {len(X_test)}\n")


def linear_probe(backbone, name):
    """Freeze the backbone, train only a linear layer on its embeddings."""
    backbone.eval()
    with torch.no_grad():
        emb_train = backbone.embed(X_few)       # (15, 64)
        emb_test = backbone.embed(X_test)

    classifier = nn.Linear(emb_train.shape[1], len(SLICES))
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-2)
    for _ in range(300):
        loss = nn.functional.cross_entropy(classifier(emb_train), y_few)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    pred = classifier(emb_test).argmax(dim=1)
    accuracy = (pred == y_test).float().mean().item()
    print(f"{name:<32} accuracy: {accuracy:.0%}")
    for c, s in enumerate(SLICES):
        acc_c = (pred[y_test == c] == c).float().mean().item()
        print(f"    {s:<6} {acc_c:.0%}")
    return accuracy


random_model = ORANFoundationModel()           # same architecture, random weights
linear_probe(random_model, "A. random Transformer")
linear_probe(load_pretrained(), "B. pre-trained foundation model")

print("""
Take-away: ONE pre-trained backbone served THREE different tasks
(forecasting, anomaly detection, classification) with very little extra
training and very few labels. That reuse is what makes it a "foundation" model.
""")
