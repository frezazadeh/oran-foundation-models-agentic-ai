"""
oran_data.py - Synthetic O-RAN cell KPI data
=============================================

Real O-RAN deployments expose cell KPIs (through the E2 interface to the
Near-RT RIC, or through O1 to the SMO). We cannot ship real operator data in a
classroom, so this file *simulates* it.

Every cell serves one network slice, which stands for a vertical industry:

    eMBB   - enhanced Mobile Broadband   (city centre, video, busy evenings)
    URLLC  - Ultra-Reliable Low Latency  (smart factory, busy during shifts)
    mMTC   - massive Machine-Type Comms  (IoT sensors, small periodic bursts)

For each cell we produce a time series with one sample every 30 minutes
(48 samples = 1 day) of four KPIs:

    prb_util     - fraction of Physical Resource Blocks in use   (0..1)
    dl_thr_mbps  - downlink throughput in Mbps
    active_ues   - number of connected users / devices
    latency_ms   - average user-plane latency in ms
"""

import numpy as np

SLICES = ["eMBB", "URLLC", "mMTC"]
KPI_NAMES = ["prb_util", "dl_thr_mbps", "active_ues", "latency_ms"]
STEPS_PER_DAY = 48          # one sample every 30 minutes
WINDOW = 48                 # the model looks at one day at a time


# ---------------------------------------------------------------------------
# 1. Daily load patterns, one per slice (values roughly between 0 and 1)
# ---------------------------------------------------------------------------
def daily_load_pattern(slice_type, hour, rng):
    """Return the 'expected' PRB utilisation for each hour of the day."""
    if slice_type == "eMBB":
        # People stream video: low at night, rising during the day, peak ~21h
        load = 0.25 + 0.45 * np.exp(-((hour - 21) ** 2) / 18) + 0.2 * np.exp(-((hour - 13) ** 2) / 10)
    elif slice_type == "URLLC":
        # Factory robots: high and stable during the 07h-17h shift
        load = np.where((hour >= 7) & (hour < 17), 0.6, 0.15)
    else:  # mMTC
        # IoT sensors: low background + a ~1-hour reporting burst every 4 hours
        load = 0.10 + 0.30 * np.exp(-((hour % 4 - 2) ** 2) / 0.5)
    # each cell is a bit different (some are busier than others)
    return load * rng.uniform(0.8, 1.2)


# ---------------------------------------------------------------------------
# 2. Turn the load into the four KPIs
# ---------------------------------------------------------------------------
def generate_cell(slice_type, n_days, rng):
    """Simulate one cell. Returns an array of shape (n_days * 48, 4)."""
    t = np.arange(n_days * STEPS_PER_DAY)
    hour = (t % STEPS_PER_DAY) / 2.0  # 0.0, 0.5, 1.0, ... 23.5

    noise_level = {"eMBB": 0.06, "URLLC": 0.03, "mMTC": 0.04}[slice_type]
    prb_util = daily_load_pattern(slice_type, hour, rng)
    prb_util = np.clip(prb_util + rng.normal(0, noise_level, len(t)), 0.02, 1.0)

    if slice_type == "eMBB":
        active_ues = 200 * prb_util + rng.normal(0, 8, len(t))
        dl_thr = 400 * prb_util + rng.normal(0, 15, len(t))
        latency = 12 + 25 * prb_util ** 2 + rng.normal(0, 1.5, len(t))
    elif slice_type == "URLLC":
        active_ues = 60 * prb_util + rng.normal(0, 2, len(t))
        dl_thr = 80 * prb_util + rng.normal(0, 4, len(t))
        latency = 3 + 6 * prb_util ** 2 + rng.normal(0, 0.4, len(t))
    else:  # mMTC: many devices, tiny throughput
        active_ues = 800 * prb_util + rng.normal(0, 20, len(t))
        dl_thr = 10 * prb_util + rng.normal(0, 0.8, len(t))
        latency = 30 + 40 * prb_util + rng.normal(0, 3, len(t))

    kpis = np.stack([prb_util, dl_thr, active_ues, latency], axis=1)
    return np.clip(kpis, 0, None).astype(np.float32)


def generate_network(n_cells_per_slice=20, n_days=14, seed=0):
    """Simulate a whole network.

    Returns
    -------
    series : list of arrays, one (n_days*48, 4) array per cell
    labels : list of slice indices (0=eMBB, 1=URLLC, 2=mMTC), one per cell
    """
    rng = np.random.default_rng(seed)
    series, labels = [], []
    for slice_id, slice_type in enumerate(SLICES):
        for _ in range(n_cells_per_slice):
            series.append(generate_cell(slice_type, n_days, rng))
            labels.append(slice_id)
    return series, labels


# ---------------------------------------------------------------------------
# 3. Cut long series into fixed-size windows (the model's "sentences")
# ---------------------------------------------------------------------------
def make_windows(series, labels, window=WINDOW, stride=12):
    """Slide a window over every cell. Returns X (N, window, 4) and y (N,)."""
    X, y = [], []
    for cell_kpis, label in zip(series, labels):
        for start in range(0, len(cell_kpis) - window + 1, stride):
            X.append(cell_kpis[start:start + window])
            y.append(label)
    return np.stack(X), np.array(y)


class Normalizer:
    """Z-score normalisation per KPI (neural networks like inputs around 0)."""

    def fit(self, X):
        self.mean = X.reshape(-1, X.shape[-1]).mean(axis=0)
        self.std = X.reshape(-1, X.shape[-1]).std(axis=0) + 1e-6
        return self

    def transform(self, X):
        return (X - self.mean) / self.std

    def inverse(self, X):
        return X * self.std + self.mean


# ---------------------------------------------------------------------------
# 4. Inject anomalies (used in the anomaly-detection exercise)
# ---------------------------------------------------------------------------
def inject_anomaly(window, rng, length=4):
    """Simulate a fault (e.g. interference or a backhaul problem):
    latency jumps up and throughput collapses for a few time steps.

    Works on a *normalised* window, so the changes are in standard deviations.
    """
    w = window.copy()
    start = rng.integers(4, len(w) - length - 4)
    w[start:start + length, 1] -= 1.2          # throughput drops
    w[start:start + length, 3] += 1.5          # latency jumps up
    return w, start


def load_splits(seed=0):
    """Ready-to-use data for all exercises.

    Cells are split so that the *same cell never appears in two splits*:
      - pretrain : 70 % of cells, used WITHOUT labels (self-supervised)
      - finetune : 15 % of cells, small labelled set for downstream tasks
      - test     : 15 % of cells, for evaluation only
    """
    series, labels = generate_network(seed=seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(series))
    n_pre, n_ft = int(0.7 * len(order)), int(0.15 * len(order))
    parts = {
        "pretrain": order[:n_pre],
        "finetune": order[n_pre:n_pre + n_ft],
        "test": order[n_pre + n_ft:],
    }

    data = {}
    for name, idx in parts.items():
        X, y = make_windows([series[i] for i in idx], [labels[i] for i in idx])
        data[name] = (X, y)

    norm = Normalizer().fit(data["pretrain"][0])   # stats from pretrain data only
    for name in data:
        X, y = data[name]
        data[name] = (norm.transform(X).astype(np.float32), y)
    return data, norm
