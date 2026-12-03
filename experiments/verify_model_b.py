"""Verify Model B (oscillation_mode='real') dataset path on the real DB.

Builds the processed frame once with include_oscillation=True, then
constructs the three chronological splits and sanity-checks a sample.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config_btc_b as config
from src.datasets.market_state_dataset import (
    MarketStateDataset,
    load_processed_frame,
)

df, _ = load_processed_frame(
    config.DB_PATH,
    lookback=config.LOOKBACK,
    target_horizons=config.TARGET_HORIZONS,
    include_oscillation=True,
    osc_scales=config.OSC_SCALES,
    mtf_timeframes=config.MTF_TIMEFRAMES,
    regime_state=config.REGIME_STATE,
)
print(f"frame: {df.shape}, osc cols: {sum(c.startswith('osc_') for c in df.columns)}")

timestamps = df["timestamp"].to_numpy()
n = len(timestamps)
train_end = int(timestamps[int(n * config.TRAIN_FRAC)])
val_end = int(timestamps[int(n * (config.TRAIN_FRAC + config.VAL_FRAC))])

kwargs = dict(
    db_path=config.DB_PATH,
    lookback=config.LOOKBACK,
    target_horizons=config.TARGET_HORIZONS,
    purge_embargo=config.PURGE_EMBARGO,
    dataframe=df,
    oscillation_mode="real",
    osc_scales=config.OSC_SCALES,
    mtf_timeframes=config.MTF_TIMEFRAMES,
    regime_state=config.REGIME_STATE,
)
train = MarketStateDataset(split="train", train_end=train_end, **kwargs)
val = MarketStateDataset(split="validation", train_end=train_end, val_end=val_end, **kwargs)
test = MarketStateDataset(split="test", val_end=val_end, **kwargs)

for name, ds in (("train", train), ("val", val), ("test", test)):
    print(f"{name}: {len(ds)} samples, width {ds.feature_matrix.shape[1]}")

# Fit scalers on train only and attach, mirroring train_btc_b.build_datasets
train_rows = train.feature_matrix[train.valid_indices]
mean = train_rows.mean(axis=0)
std = train_rows.std(axis=0)
std[std < 1e-8] = 1.0
for ds in (train, val, test):
    ds.feature_mean = mean.astype("float32")
    ds.feature_std = std.astype("float32")

sample = train[0]
print("sample keys:", list(sample.keys()))
for k, v in sample.items():
    print(f"  {k}: {tuple(v.shape) if hasattr(v, 'shape') else v}")

# Spot-check oscillation columns have real (non-zero) signal
import numpy as np
osc_idx = [i for i, c in enumerate(train.feature_cols) if c.startswith("osc_")]
block = train.feature_matrix[:, osc_idx]
print(f"osc block: nonzero frac {np.mean(block != 0):.3f}, "
      f"max abs {np.abs(block).max():.4f}")
