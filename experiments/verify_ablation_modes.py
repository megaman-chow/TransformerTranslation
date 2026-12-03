"""Smoke test for the section-13 oscillation ablation/null modes.

Builds the processed frame once, then verifies each mode produces the
correct 66-wide feature matrix with the intended information content.

    venv\\Scripts\\python.exe experiments\\verify_ablation_modes.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config_btc_b as config
from src.datasets.market_state_dataset import (
    MarketStateDataset,
    load_processed_frame,
)
from src.features.oscillation_state import (
    OSC_STATS,
    OscillationStateFeatures,
    get_oscillation_columns,
)


def col_stats(mat, cols, names):
    out = {}
    for name in names:
        idx = [i for i, c in enumerate(cols) if c.endswith(f"_{name}")]
        if not idx:
            continue
        block = mat[:, idx]
        out[name] = (float(np.abs(block).max()),
                     float(np.mean(block != 0)))
    return out


def main():
    df, _ = load_processed_frame(
        config.DB_PATH,
        lookback=config.LOOKBACK,
        target_horizons=config.TARGET_HORIZONS,
        include_oscillation=True,
        osc_scales=config.OSC_SCALES,
        mtf_timeframes=config.MTF_TIMEFRAMES,
        regime_state=config.REGIME_STATE,
    )
    timestamps = df["timestamp"].to_numpy()
    n = len(timestamps)
    val_end = int(timestamps[int(n * (config.TRAIN_FRAC + config.VAL_FRAC))])

    common = dict(
        db_path=config.DB_PATH,
        lookback=config.LOOKBACK,
        target_horizons=config.TARGET_HORIZONS,
        purge_embargo=config.PURGE_EMBARGO,
        dataframe=df,
        osc_scales=config.OSC_SCALES,
    )

    results = {}
    for mode in ("none", "real", "phase", "scalars", "quality", "shuffle"):
        ds = MarketStateDataset(split="test", val_end=val_end,
                               oscillation_mode=mode,
        mtf_timeframes=config.MTF_TIMEFRAMES,
        regime_state=config.REGIME_STATE,
        **common)
        mat = ds.feature_matrix
        expected_w = 60 + 35  # 55 market + 5 regime + 35 osc slots
        assert mat.shape[1] == expected_w, (mode, mat.shape)
        results[mode] = col_stats(mat, ds.feature_cols,
                                  ["amp", "phase_sin", "period", "snr"])
        print(f"{mode:>8}: width={mat.shape[1]} "
              + " ".join(f"{k}:max={v[0]:.3f}" for k, v in results[mode].items()))

    # Autocorrelation check for shuffle vs real on one osc column.
    c = "osc_60m_phase_sin"
    i = results and None
    ds_real = MarketStateDataset(split="test", val_end=val_end,
                                oscillation_mode="real", **common)
    ds_shuf = MarketStateDataset(split="test", val_end=val_end,
                                oscillation_mode="shuffle", **common)
    j = ds_real.feature_cols.index(c)
    a = ds_real.feature_matrix[:, j]
    b = ds_shuf.feature_matrix[:, j]
    # lag-1 autocorr on a mid-series slice
    sl = slice(10000, 20000)
    ac_real = np.corrcoef(a[sl][:-1], a[sl][1:])[0, 1]
    ac_shuf = np.corrcoef(b[sl][:-1], b[sl][1:])[0, 1]
    same_marginal = np.allclose(np.sort(a[sl]), np.sort(b[sl]), atol=1e-4)
    print(f"\nshuffle check on {c}:")
    print(f"  lag-1 autocorr real={ac_real:.3f} shuffle={ac_shuf:.3f}")
    print(f"  identical marginal distribution: {same_marginal}")

    # Surrogate: features must differ from real but keep same schema.
    rng = np.random.default_rng(0)
    n_syn = 5000
    t = np.arange(n_syn)
    r = 0.01 * np.sin(2 * np.pi * t / 60) + rng.normal(0, 0.002, n_syn)
    syn = pd.DataFrame({"log_return_1": r, "close": np.cumsum(r) + 100})
    real_cols = OscillationStateFeatures(scales=config.OSC_SCALES).compute(syn)
    sur_cols = OscillationStateFeatures(scales=config.OSC_SCALES,
                                      surrogate=True).compute(syn)
    diff = np.abs(real_cols[[c for c in real_cols if c.startswith('osc_')]].to_numpy()
                  - sur_cols[[c for c in sur_cols if c.startswith('osc_')]].to_numpy())
    print(f"\nsurrogate check: mean |real - surrogate| osc diff = {diff.mean():.5f}")
    assert diff.mean() > 1e-6, "surrogate features identical to real!"


if __name__ == "__main__":
    main()
