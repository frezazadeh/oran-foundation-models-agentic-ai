# Part 1: A tiny foundation model for O-RAN KPIs

```
   unlabelled KPIs of many cells                 small labelled data
             |                                            |
             v                                            v
   +--------------------+   reuse the same   +------------------------+
   |  PRE-TRAINING      |  ---- backbone --> |  DOWNSTREAM TASKS      |
   |  masked KPI        |                    |  A. traffic forecast   |
   |  modelling         |                    |  B. anomaly detection  |
   |  (self-supervised) |                    |  C. slice classification|
   +--------------------+                    +------------------------+
```

## Files

| File | What it is |
|------|------------|
| `oran_data.py` | Synthetic KPI simulator: 60 cells × 14 days × 4 KPIs (PRB utilisation, throughput, active UEs, latency) for eMBB / URLLC / mMTC slices |
| `tiny_fm.py` | The model: KPI embedding → positional embedding → 2-layer Transformer encoder → heads (~100k parameters) |
| `01_explore_oran_kpis.py` | Look at the data, plot one day per slice |
| `02_attention_explained.py` | Self-attention by hand, in NumPy |
| `03_pretrain_foundation_model.py` | Masked-KPI pre-training, saves `checkpoints/oran_fm.pt` |
| `04_task_traffic_forecasting.py` | Load-prediction xApp: naive vs zero-shot vs fine-tuned |
| `05_task_anomaly_detection.py` | Fault detection from reconstruction error, no labels |
| `06_task_slice_classification.py` | 5-shot classification: random vs pre-trained backbone |

## Results you should see (approximately)

| Task | Result |
|------|--------|
| Pre-training | test reconstruction loss 1.0 → ~0.07 |
| Forecasting (MSE) | naive 0.37 · zero-shot FM 0.07 · fine-tuned 0.07 |
| Anomaly detection | ROC-AUC ~0.95, precision ~90 % at a 5 % false-alarm budget |
| Few-shot classification | random backbone ~70 % · pre-trained ~92 % |

### How to read these numbers

This is a teaching demo on synthetic data with one random seed, not a benchmark.
The task settings were chosen so that the effects are visible in class:

- **Anomaly detection** depends strongly on the fault size, which we set by hand. In our trials
  AUC went from about 0.6 (tiny faults) to about 1.0 (large ones). The alarm threshold is
  calibrated on the normal test windows, so "no labels" refers to training only.
- **Classification** uses instance normalisation. On the raw KPIs the slices are so different
  that a random backbone also reaches 100 %, so pre-training shows no benefit there.
- **Forecasting** is compared with a very simple "last value" baseline.

## Exercises

1. **Mask ratio**: in `tiny_fm.py` change `random_mask(..., ratio=0.25)` to 0.5. Does pre-training get harder? Do the tasks get better or worse?
2. **No future masking**: in step 3 make `make_mask` always use `random_mask`. Retrain and rerun step 4. What happens to zero-shot forecasting, and why?
3. **One-shot**: set `SHOTS_PER_SLICE = 1` in step 6. Which backbone degrades more?
4. **Bigger model**: try `d_model=128, n_layers=4`. Is it worth it on this data?
5. **New KPI**: add an `energy_kw` KPI to `oran_data.py` (hint: grows with `prb_util`). What else must change?
6. **Discussion**: what would a *real* O-RAN foundation model need? Think about data from many vendors, many KPIs, privacy and federated learning, and the latency budget of a Near-RT RIC (10 ms to 1 s).
