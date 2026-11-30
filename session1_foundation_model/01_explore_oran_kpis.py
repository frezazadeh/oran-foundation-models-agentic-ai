"""
Step 1 - Look at the data before building any model
===================================================

Goal: understand what an O-RAN cell "says" through its KPIs, and see that
each vertical industry (slice) has its own daily rhythm.

Run:  python 01_explore_oran_kpis.py
Out:  outputs/01_kpis_per_slice.png
"""

import os

import matplotlib
matplotlib.use("Agg")            # save figures to files (works on any machine)
import matplotlib.pyplot as plt
import numpy as np

from oran_data import KPI_NAMES, SLICES, STEPS_PER_DAY, generate_network, load_splits

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from this folder, wherever you start it
os.makedirs("outputs", exist_ok=True)

# --- 1. Simulate a network of 60 cells (20 per slice) for 14 days ----------
series, labels = generate_network(n_cells_per_slice=20, n_days=14)
print(f"Cells simulated : {len(series)}")
print(f"Samples per cell: {len(series[0])}  (= 14 days x {STEPS_PER_DAY} samples/day)")
print(f"KPIs per sample : {KPI_NAMES}\n")

# --- 2. Average KPI value per slice ----------------------------------------
print(f"{'slice':<7}" + "".join(f"{k:>14}" for k in KPI_NAMES))
for slice_id, name in enumerate(SLICES):
    cells = [s for s, l in zip(series, labels) if l == slice_id]
    mean = np.concatenate(cells).mean(axis=0)
    print(f"{name:<7}" + "".join(f"{v:>14.2f}" for v in mean))

# --- 3. Plot two days of one cell from each slice --------------------------
fig, axes = plt.subplots(len(KPI_NAMES), 1, figsize=(10, 8), sharex=True)
hours = np.arange(2 * STEPS_PER_DAY) / 2
for slice_id, name in enumerate(SLICES):
    cell = series[labels.index(slice_id)]
    for k, ax in enumerate(axes):
        ax.plot(hours, cell[: 2 * STEPS_PER_DAY, k], label=name)
        ax.set_ylabel(KPI_NAMES[k])
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("hours")
fig.suptitle("Two days of KPIs - one cell per slice / vertical industry")
fig.tight_layout()
fig.savefig("outputs/01_kpis_per_slice.png", dpi=120)
print("\nSaved plot -> outputs/01_kpis_per_slice.png")

# --- 4. What the model will actually see -----------------------------------
data, _ = load_splits()
for split, (X, y) in data.items():
    print(f"{split:<9} windows: {X.shape}   (windows, time steps, KPIs)")

print("""
Key idea: one window = one day of one cell = one "sentence" for the model.
Each time step (4 KPI values) is one "token".
The pre-training split has NO labels - the model learns from raw KPIs only.
""")
