"""Multi-timeframe causal features (research blueprint phase 6).

Resamples the 1-minute OHLCV frame into higher-timeframe bars, computes a
compact causal feature set on each bar series, then maps the features back
onto the 1-minute grid with an as-of join: a 1m row at time t sees only
bars whose interval completed at or before t.

Column names: mtf{tf}m_{feature}. Every value is computable from bars
closed at or before the row's timestamp (information-cutoff rule).
"""

import numpy as np
import pandas as pd

# Compact per-bar feature set, computed causally on the bar series.
MTF_BAR_FEATURES = (
    "ret_1",        # bar log return
    "ret_3",        # 3-bar log return (~15m at 5m, ~45m at 15m, ~3h at 1h)
    "vol_20",       # realized vol of bar returns, 20-bar window
    "mom_12",       # 12-bar momentum (sum of bar returns)
    "range_ratio",  # (high - low) / close
    "body_ratio",   # |close - open| / (high - low)
    "vol_change",   # volume / 20-bar mean volume - 1
    "rsi_14",       # RSI on bar closes, 14-bar window
)


def _bar_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Causal features on one resampled bar series."""
    out = pd.DataFrame(index=bars.index)
    close = bars["close"]
    out["ret_1"] = np.log(close / close.shift(1))
    out["ret_3"] = np.log(close / close.shift(3))
    out["vol_20"] = out["ret_1"].rolling(20, min_periods=5).std()
    out["mom_12"] = out["ret_1"].rolling(12, min_periods=3).sum()
    out["range_ratio"] = (bars["high"] - bars["low"]) / close
    denom = (bars["high"] - bars["low"]).replace(0, np.nan)
    out["body_ratio"] = (close - bars["open"]).abs() / denom
    vol_mean = bars["volume"].rolling(20, min_periods=5).mean()
    out["vol_change"] = bars["volume"] / vol_mean - 1.0

    # RSI(14) on bar closes.
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=5).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=5).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100.0 - 100.0 / (1.0 + rs)
    return out


def compute_multitimeframe_features(
    df: pd.DataFrame, timeframes=(5, 15, 60)
) -> tuple[pd.DataFrame, list]:
    """
    Add mtf{tf}m_* columns to a 1m OHLCV frame.

    Args:
        df: 1-minute data with timestamp(ms), open, high, low, close, volume
        timeframes: bar lengths in minutes

    Returns:
        (df with added columns, list of added column names)
    """
    df = df.copy()
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    added = []

    for tf in timeframes:
        tf_ms = int(tf) * 60_000
        bar_id = ts // tf_ms
        # Only complete bars: the last (possibly partial) bar is dropped.
        bars = (
            df.assign(_bar=bar_id)
            .groupby("_bar", sort=True)
            .agg(open=("open", "first"), high=("high", "max"),
                 low=("low", "min"), close=("close", "last"),
                 volume=("volume", "sum"),
                 _end=("timestamp", "max"))
            .reset_index()
        )
        # A bar is complete only if it contains all tf minutes.
        counts = df.assign(_bar=bar_id).groupby("_bar").size()
        expected = tf  # 1m rows per tf-minute bar
        complete_ids = counts[counts >= expected].index
        bars = bars[bars["_bar"].isin(complete_ids)].copy()
        bars["_end"] = bars["_bar"] * tf_ms + tf_ms  # exclusive end, ms

        feats = _bar_features(bars)
        # As-of join: row t sees bars with _end <= t.
        pos = np.searchsorted(
            bars["_end"].to_numpy(), ts, side="right"
        ) - 1
        for feat in MTF_BAR_FEATURES:
            col = f"mtf{tf}m_{feat}"
            vals = feats[feat].to_numpy(dtype=np.float64)
            mapped = np.full(len(df), np.nan)
            ok = pos >= 0
            mapped[ok] = vals[pos[ok]]
            df[col] = mapped
            added.append(col)

    return df, added


def get_mtf_columns(timeframes=(5, 15, 60)) -> list:
    return [f"mtf{tf}m_{f}" for tf in timeframes for f in MTF_BAR_FEATURES]
