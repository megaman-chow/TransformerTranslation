"""
Model A: Direct Market-State Feature Engineering
All features are causal - computed from past data only.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
import sqlite3

from src.features.multi_timeframe import (
    compute_multitimeframe_features,
    get_mtf_columns,
)
from src.features.regime_state import (
    REGIME_COLUMNS,
    compute_regime_features,
)


class MarketStateFeatures:
    """
    Compute causal market-state features for Model A.
    No oscillation features - only direct price/volume/momentum/volatility features.
    """

    def __init__(self, lookback: int = 512, mtf_timeframes=(),
                 regime_state=False):
        """
        Args:
            lookback: Number of past candles to use for feature computation
            mtf_timeframes: higher-timeframe bar lengths in minutes
                (e.g. (5, 15, 60)); empty disables multi-timeframe features
            regime_state: add causal regime/symbolic-state columns
        """
        self.lookback = lookback
        self.mtf_timeframes = tuple(mtf_timeframes)
        self.regime_state = regime_state
        self._mtf_cols = (
            get_mtf_columns(self.mtf_timeframes) if self.mtf_timeframes else []
        )

    def load_data(
        self,
        db_path: str,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Load BTC OHLCV data from SQLite database.

        Args:
            db_path: Path to btc_unified.db
            start_time: Start timestamp in milliseconds (optional)
            end_time: End timestamp in milliseconds (optional)

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        conn = sqlite3.connect(db_path)
        query = "SELECT timestamp, open, high, low, close, volume FROM btc_price_data"

        if start_time or end_time:
            conditions = []
            if start_time:
                conditions.append(f"timestamp >= {start_time}")
            if end_time:
                conditions.append(f"timestamp <= {end_time}")
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY timestamp ASC"

        df = pd.read_sql_query(query, conn)
        conn.close()

        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
        return df

    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute multi-horizon log returns (causal).

        Returns:
            DataFrame with additional columns:
            - log_return_1, log_return_5, log_return_15, log_return_60
            - signed_return_1, signed_return_5, signed_return_15, signed_return_60
        """
        df = df.copy()

        # 1-minute returns
        df['log_return_1'] = np.log(df['close'] / df['close'].shift(1))
        df['signed_return_1'] = np.sign(df['log_return_1'])

        # 5-minute returns (5 periods of 1m)
        df['log_return_5'] = np.log(df['close'] / df['close'].shift(5))
        df['signed_return_5'] = np.sign(df['log_return_5'])

        # 15-minute returns
        df['log_return_15'] = np.log(df['close'] / df['close'].shift(15))
        df['signed_return_15'] = np.sign(df['log_return_15'])

        # 60-minute returns
        df['log_return_60'] = np.log(df['close'] / df['close'].shift(60))
        df['signed_return_60'] = np.sign(df['log_return_60'])

        return df

    def compute_candle_geometry(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute candle geometry features (causal).

        Returns:
            DataFrame with additional columns:
            - body_ratio: body size relative to prior close
            - range_ratio: high-low range relative to prior close
            - upper_wick_ratio: upper wick relative to range
            - lower_wick_ratio: lower wick relative to range
            - close_location: close position within range (0-1)
        """
        df = df.copy()

        prior_close = df['close'].shift(1)

        # Body ratio: (close - open) / prior_close
        df['body_ratio'] = (df['close'] - df['open']) / prior_close

        # Range ratio: (high - low) / prior_close
        df['range_ratio'] = (df['high'] - df['low']) / prior_close

        # Wick ratios
        body_top = df[['open', 'close']].max(axis=1)
        body_bottom = df[['open', 'close']].min(axis=1)
        candle_range = df['high'] - df['low']

        # Guard against zero range
        candle_range = candle_range.replace(0, np.nan)

        df['upper_wick_ratio'] = (df['high'] - body_top) / candle_range
        df['lower_wick_ratio'] = (body_bottom - df['low']) / candle_range

        # Close location: (close - low) / (high - low)
        df['close_location'] = (df['close'] - df['low']) / candle_range

        return df

    def compute_volume_features(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """
        Compute volume state features (causal).

        Args:
            window: Rolling window for volume statistics

        Returns:
            DataFrame with additional columns:
            - log_volume: log1p of volume
            - volume_change: percentage change in volume
            - volume_zscore: robust z-score of volume
            - volume_rank: percentile rank of volume in window
        """
        df = df.copy()

        # Log volume
        df['log_volume'] = np.log1p(df['volume'])

        # Volume change
        df['volume_change'] = df['volume'].pct_change()

        # Robust z-score using rolling median and MAD
        vol_median = df['volume'].rolling(window=window, min_periods=1).median()
        vol_mad = (df['volume'] - vol_median).abs().rolling(window=window, min_periods=1).median()
        df['volume_zscore'] = 0.6745 * (df['volume'] - vol_median) / (vol_mad + 1e-8)

        # Volume rank (percentile in rolling window)
        df['volume_rank'] = df['volume'].rolling(window=window, min_periods=1).rank(pct=True)

        return df

    def compute_momentum_features(
        self, df: pd.DataFrame, short_window: int = 10, long_window: int = 50
    ) -> pd.DataFrame:
        """
        Compute momentum and trend features (causal).

        Args:
            short_window: Short-term window for momentum
            long_window: Long-term window for trend

        Returns:
            DataFrame with additional columns:
            - momentum_short: sum of returns over short window
            - momentum_long: sum of returns over long window
            - sma_distance: distance from SMA
            - ema_spread: difference between short and long EMA
            - trend_slope: linear regression slope over window
        """
        df = df.copy()

        # Momentum: trailing return sums
        df['momentum_short'] = df['log_return_1'].rolling(window=short_window, min_periods=1).sum()
        df['momentum_long'] = df['log_return_1'].rolling(window=long_window, min_periods=1).sum()

        # SMA distance
        sma = df['close'].rolling(window=long_window, min_periods=1).mean()
        df['sma_distance'] = (df['close'] - sma) / sma

        # EMA spread
        ema_short = df['close'].ewm(span=short_window, adjust=False).mean()
        ema_long = df['close'].ewm(span=long_window, adjust=False).mean()
        df['ema_spread'] = (ema_short - ema_long) / ema_long

        # Trend slope (linear regression over window)
        def compute_slope(series, window):
            slopes = np.full(len(series), np.nan)
            for i in range(window - 1, len(series)):
                y = series.iloc[i - window + 1 : i + 1].values
                x = np.arange(window)
                valid = ~np.isnan(y)
                if valid.sum() >= 2:
                    slope = np.polyfit(x[valid], y[valid], 1)[0]
                    slopes[i] = slope
            return slopes

        df['trend_slope'] = compute_slope(df['close'], long_window)
        # Normalize slope by price
        df['trend_slope'] = df['trend_slope'] / df['close']

        return df

    def compute_volatility_features(
        self, df: pd.DataFrame, window: int = 20
    ) -> pd.DataFrame:
        """
        Compute volatility and range features (causal).

        Args:
            window: Rolling window for volatility computation

        Returns:
            DataFrame with additional columns:
            - realized_variance: sum of squared returns over window
            - realized_volatility: sqrt of realized variance
            - atr: Average True Range
            - range_atr_ratio: current range relative to ATR
        """
        df = df.copy()

        # Realized variance from returns
        df['realized_variance'] = (
            df['log_return_1'].rolling(window=window, min_periods=1).apply(lambda x: (x**2).sum())
        )
        df['realized_volatility'] = np.sqrt(df['realized_variance'])

        # True Range
        prev_close = df['close'].shift(1)
        tr1 = df['high'] - df['low']
        tr2 = abs(df['high'] - prev_close)
        tr3 = abs(df['low'] - prev_close)
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # ATR
        df['atr'] = true_range.rolling(window=window, min_periods=1).mean()

        # Range/ATR ratio
        current_range = df['high'] - df['low']
        df['range_atr_ratio'] = current_range / (df['atr'] + 1e-8)

        return df

    def compute_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Compute RSI (Relative Strength Index) - causal version.

        Args:
            period: RSI period

        Returns:
            DataFrame with additional column: rsi
        """
        df = df.copy()

        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()

        rs = avg_gain / (avg_loss + 1e-8)
        df['rsi'] = 100 - (100 / (1 + rs))

        return df

    def compute_bollinger_features(
        self, df: pd.DataFrame, window: int = 20, num_std: float = 2.0
    ) -> pd.DataFrame:
        """
        Compute Bollinger Band position and width - causal version.

        Args:
            window: Bollinger Band window
            num_std: Number of standard deviations

        Returns:
            DataFrame with additional columns:
            - bb_position: position within bands (0-1)
            - bb_width: band width relative to price
        """
        df = df.copy()

        sma = df['close'].rolling(window=window, min_periods=1).mean()
        std = df['close'].rolling(window=window, min_periods=1).std()

        upper_band = sma + num_std * std
        lower_band = sma - num_std * std

        # Position within bands
        band_width = upper_band - lower_band
        df['bb_position'] = (df['close'] - lower_band) / (band_width + 1e-8)

        # Band width relative to price
        df['bb_width'] = band_width / (sma + 1e-8)

        return df

    def compute_quality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute data quality and missingness features.

        Returns:
            DataFrame with additional columns:
            - has_nan: whether any feature is NaN
            - gap_count: number of time gaps in recent history
        """
        df = df.copy()

        # Check for NaN in key columns
        key_cols = ['open', 'high', 'low', 'close', 'volume']
        df['has_nan'] = df[key_cols].isna().any(axis=1).astype(int)

        # Time gaps (1-minute data should have 60-second intervals)
        time_diff = df['timestamp'].diff()
        expected_diff = 60000  # 1 minute in milliseconds
        df['is_gap'] = (time_diff > expected_diff).astype(int)
        df['gap_count'] = df['is_gap'].rolling(window=60, min_periods=1).sum()

        return df

    def compute_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all Model A market-state features.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with all features computed
        """
        df = self.compute_returns(df)
        df = self.compute_candle_geometry(df)
        df = self.compute_volume_features(df)
        df = self.compute_momentum_features(df)
        df = self.compute_volatility_features(df)
        df = self.compute_rsi(df)
        df = self.compute_bollinger_features(df)
        df = self.compute_quality_features(df)

        if self.regime_state:
            df, _ = compute_regime_features(df)

        if self.mtf_timeframes:
            df, _ = compute_multitimeframe_features(df, self.mtf_timeframes)

        return df

    def get_feature_columns(self) -> list:
        """
        Return list of feature column names for Model A.
        """
        return [
            # Returns
            'log_return_1',
            'log_return_5',
            'log_return_15',
            'log_return_60',
            'signed_return_1',
            'signed_return_5',
            'signed_return_15',
            'signed_return_60',
            # Candle geometry
            'body_ratio',
            'range_ratio',
            'upper_wick_ratio',
            'lower_wick_ratio',
            'close_location',
            # Volume
            'log_volume',
            'volume_change',
            'volume_zscore',
            'volume_rank',
            # Momentum
            'momentum_short',
            'momentum_long',
            'sma_distance',
            'ema_spread',
            'trend_slope',
            # Volatility
            'realized_variance',
            'realized_volatility',
            'atr',
            'range_atr_ratio',
            # Oscillators
            'rsi',
            'bb_position',
            'bb_width',
            # Quality
            'has_nan',
            'gap_count',
        ] + (REGIME_COLUMNS if self.regime_state else []) + self._mtf_cols

    def create_sequence(
        self, df: pd.DataFrame, idx: int, feature_cols: Optional[list] = None
    ) -> np.ndarray:
        """
        Create a feature sequence for a single decision time.

        Args:
            df: DataFrame with all features computed
            idx: Index of the decision time
            feature_cols: List of feature columns to use (default: all)

        Returns:
            Array of shape (lookback, n_features)
        """
        if feature_cols is None:
            feature_cols = self.get_feature_columns()

        start_idx = max(0, idx - self.lookback + 1)
        sequence = df.loc[start_idx:idx, feature_cols].values

        # Pad if needed
        if len(sequence) < self.lookback:
            padding = np.full((self.lookback - len(sequence), len(feature_cols)), np.nan)
            sequence = np.vstack([padding, sequence])

        return sequence


if __name__ == "__main__":
    # Test the feature computation
    db_path = r'C:/Users/Public/Documents/BTCData/btc_unified.db'

    feature_engine = MarketStateFeatures(lookback=512)

    # Load a small sample for testing
    df = feature_engine.load_data(db_path, end_time=1772974000000)

    print(f"Loaded {len(df)} rows")
    print("\nOriginal data:")
    print(df.head())

    df = feature_engine.compute_all_features(df)

    print(f"\nComputed {len(feature_engine.get_feature_columns())} features")
    print("\nFeature columns:")
    print(feature_engine.get_feature_columns())

    print("\nSample features:")
    print(df[feature_engine.get_feature_columns()].tail())

    # Create a sequence
    if len(df) > 512:
        seq = feature_engine.create_sequence(df, idx=len(df) - 1)
        print(f"\nSequence shape: {seq.shape}")
