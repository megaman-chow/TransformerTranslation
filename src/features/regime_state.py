"""Causal regime/state features (research blueprint sections 4-5, 17).

Discrete market-state channels computed from past data only. Continuous
inputs let the model approximate thresholds; explicit regime codes give
it the symbolic channel the blueprint calls for.

All statistics are causal: rolling/expanding windows look backward only,
and regime thresholds are fixed constants (never fitted on full-sample
distributions, which would leak).

Columns added:
    regime_vol_z      causal z-score of realized volatility (1-day window)
    regime_vol        volatility regime code: 0 low / 1 mid / 2 high
    regime_trend      trend regime: -1 down / 0 flat / +1 up (MA spread sign)
    regime_dir_15     15-minute direction regime with deadband
    regime_momentum   short-vs-long momentum regime with deadband
"""

import numpy as np
import pandas as pd

REGIME_COLUMNS = [
    "regime_vol_z",
    "regime_vol",
    "regime_trend",
    "regime_dir_15",
    "regime_momentum",
]

VOL_WINDOW = 1440      # 1 day of 1m bars
Z_LOW, Z_HIGH = -1.0, 1.0   # fixed thresholds on the causal z-score
DIR_DEADBAND = 5e-4    # ~5 bp: smaller moves count as flat


def _sign_deadband(x, deadband):
    return np.sign(np.where(np.abs(x) < deadband, 0.0, x))


def compute_regime_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Append causal regime columns; returns (df, column names)."""
    df = df.copy()

    # Volatility regime: z-score of realized vol vs its own trailing day.
    if "realized_volatility" in df.columns:
        vol = df["realized_volatility"]
        mu = vol.rolling(VOL_WINDOW, min_periods=120).mean()
        sd = vol.rolling(VOL_WINDOW, min_periods=120).std()
        z = ((vol - mu) / sd.replace(0, np.nan)).clip(-5, 5)
    else:
        z = pd.Series(np.nan, index=df.index)
    df["regime_vol_z"] = z
    df["regime_vol"] = np.select(
        [z < Z_LOW, z > Z_HIGH], [0.0, 2.0], default=1.0
    )

    # Trend regime from the fast/slow MA spread already computed.
    if "ema_spread" in df.columns:
        trend = _sign_deadband(df["ema_spread"], DIR_DEADBAND)
    elif "sma_distance" in df.columns:
        trend = _sign_deadband(df["sma_distance"], DIR_DEADBAND)
    else:
        trend = pd.Series(0.0, index=df.index)
    df["regime_trend"] = trend

    # Direction regime on the 15m log return.
    if "log_return_15" in df.columns:
        df["regime_dir_15"] = _sign_deadband(df["log_return_15"], DIR_DEADBAND)
    else:
        df["regime_dir_15"] = 0.0

    # Momentum regime: +1/-1 when short and long momentum agree on
    # direction, 0 on disagreement or flat.
    if "momentum_short" in df.columns and "momentum_long" in df.columns:
        s = _sign_deadband(df["momentum_short"], DIR_DEADBAND)
        l = _sign_deadband(df["momentum_long"], DIR_DEADBAND)
        df["regime_momentum"] = np.where(s == l, s, 0.0)
    else:
        df["regime_momentum"] = 0.0

    return df, REGIME_COLUMNS
