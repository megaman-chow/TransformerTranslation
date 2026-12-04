"""
Dataset for Model A: Direct Market-State Representation
Implements causal feature computation, target generation, and walk-forward splits.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple, Dict, List
import sqlite3
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.features.market_state import MarketStateFeatures
from src.features.oscillation_state import (
    OSC_STATS,
    OscillationStateFeatures,
    get_oscillation_columns,
)

# Blueprint section-13 ablation groups. Each mode keeps ALL oscillation
# slots at identical width; stats not listed for the mode are zeroed so
# only the information content changes, never the parameter count.
#   real      B1: all stats
#   surrogate N2: all stats, but derived from phase-randomized returns
#   phase     B2: sin/cos + validity only
#   scalars   B3: amp/freq/period/snr/valid, no phase
#   quality   B5: snr + validity only
#   shuffle   N1: real values, per-column permuted (timing destroyed)
#   none      A0: all zeros
OSC_MODES = ("none", "real", "surrogate", "phase", "scalars",
             "quality", "shuffle")
OSC_ACTIVE_STATS = {
    "real": set(OSC_STATS),
    "surrogate": set(OSC_STATS),
    "phase": {"phase_sin", "phase_cos", "valid"},
    "scalars": {"amp", "phase_vel", "period", "snr", "valid"},
    "quality": {"snr", "valid"},
}


class MarketStateDataset(Dataset):
    """
    PyTorch Dataset for Model A market-state forecasting.

    Features and targets are materialized into NumPy arrays after the
    (expensive) pandas feature pass so __getitem__ is cheap array slicing.
    """

    def __init__(
        self,
        db_path: str,
        lookback: int = 512,
        target_horizons: List[int] = [5, 15, 60],
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
        split: str = 'train',
        train_end: Optional[int] = None,
        val_end: Optional[int] = None,
        test_end: Optional[int] = None,
        purge_embargo: int = 60,
        dataframe: Optional[pd.DataFrame] = None,
        oscillation_mode: str = "none",
        osc_scales=(15, 30, 60, 120, 240),
        mtf_timeframes=(),
        regime_state=False,
    ):
        """
        Args:
            db_path: Path to btc_unified.db
            lookback: Number of past candles for context
            target_horizons: List of future horizons in minutes
            start_time: Start timestamp (milliseconds)
            end_time: End timestamp (milliseconds)
            split: 'train', 'validation', or 'test'
            train_end: End of training period (for walk-forward)
            val_end: End of validation period (for walk-forward)
            purge_embargo: Embargo period in minutes to prevent leakage
            dataframe: Optional precomputed feature/target DataFrame; skips
                the load + feature-engine pass (use to share work across splits)
            oscillation_mode: one of OSC_MODES - 'none' reserves neutral
                zero slots (Model A); 'real' reads computed osc_* columns
                (Model B); 'surrogate'/'shuffle'/'phase'/'scalars'/
                'quality' are the blueprint section-13 ablation and null
                controls. All modes keep identical input width.
            osc_scales: Candidate periods in 1-minute rows for the
                oscillation feature slots
        """
        if oscillation_mode not in OSC_MODES:
            raise ValueError(
                f"oscillation_mode must be one of {OSC_MODES}")
        self.oscillation_mode = oscillation_mode
        self.osc_scales = tuple(osc_scales)
        self.db_path = db_path
        self.lookback = lookback
        self.target_horizons = target_horizons
        self.purge_embargo = purge_embargo
        self._split = split
        self.feature_engine = MarketStateFeatures(
            lookback=lookback, mtf_timeframes=mtf_timeframes,
            regime_state=regime_state)

        if dataframe is not None:
            self.df = dataframe
        else:
            # Load data
            self.df = self.feature_engine.load_data(db_path, start_time, end_time)

            print(f"Loaded {len(self.df)} rows from database")

            # Compute features
            self.df = self.feature_engine.compute_all_features(self.df)

            # Oscillation features (Model B input group). 'surrogate'
            # derives them from phase-randomized returns (N2 null).
            if self.oscillation_mode in (
                "real", "surrogate", "phase", "scalars", "quality", "shuffle"
            ):
                self.df = OscillationStateFeatures(
                    scales=self.osc_scales,
                    surrogate=(self.oscillation_mode == "surrogate"),
                ).compute(self.df)

            # Generate targets
            self.df = self._generate_targets()

        # Apply split and purging (only if not using explicit time range)
        if start_time is None and end_time is None:
            self.df = self._apply_split(
                split, train_end, val_end, test_end)
        else:
            # When using explicit time range, just use all data for the specified split
            print(f"Using explicit time range, skipping split logic")

        self._materialize()

    def _generate_targets(self) -> pd.DataFrame:
        """
        Generate future target labels (causal).

        Returns:
            DataFrame with target columns for each horizon:
            - target_return_{H}: log return H minutes ahead
            - target_direction_{H}: 0/1/2 for down/neutral/up (for cross-entropy)
            - target_volatility_{H}: realized volatility over H minutes
        """
        df = self.df.copy()

        for H in self.target_horizons:
            # Future return
            future_close = df['close'].shift(-H)
            df[f'target_return_{H}'] = np.log(future_close / df['close'])

            # Direction (shift to 0, 1, 2 for cross-entropy)
            threshold = 0.0001  # Neutral band
            df[f'target_direction_{H}'] = np.where(
                df[f'target_return_{H}'] > threshold,
                2,  # Up (was 1)
                np.where(
                    df[f'target_return_{H}'] < -threshold,
                    0,  # Down (was -1)
                    1,  # Neutral (was 0)
                )
            )

            # Future realized volatility: sum of squared returns over the
            # next H periods, vectorized via the cumulative sum.
            sq = df['log_return_1'] ** 2
            csum = sq.cumsum()
            df[f'target_volatility_{H}'] = csum.shift(-H) - csum

        return df

    def _apply_split(
        self,
        split: str,
        train_end: Optional[int],
        val_end: Optional[int],
        test_end: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Apply walk-forward split with purging/embargo.

        Args:
            split: 'train', 'validation', or 'test'
            train_end: End timestamp for training
            val_end: End timestamp for validation

        Returns:
            Filtered DataFrame for the specified split
        """
        if split == 'train':
            if train_end is None:
                # Use first 70% for training if not specified
                train_end = self.df['timestamp'].iloc[int(len(self.df) * 0.7)]
            mask = self.df['timestamp'] <= train_end

        elif split == 'validation':
            if train_end is None or val_end is None:
                raise ValueError("train_end and val_end required for validation split")
            mask = (self.df['timestamp'] > train_end) & (self.df['timestamp'] <= val_end)

        elif split == 'test':
            if val_end is None:
                # Use last 20% for test if not specified
                val_end = self.df['timestamp'].iloc[int(len(self.df) * 0.8)]
            mask = self.df['timestamp'] > val_end
            if test_end is not None:
                mask &= self.df['timestamp'] <= test_end

        else:
            raise ValueError(f"Unknown split: {split}")

        # Apply embargo: remove samples near split boundaries
        # This prevents target overlap across splits
        if split == 'train':
            # Remove last purge_embargo samples from train
            if mask.sum() > 0:
                last_train_idx = self.df[mask].index[-1]
                mask = mask & (self.df.index <= last_train_idx - self.purge_embargo)

        elif split == 'validation':
            # Remove first purge_embargo samples from validation
            if mask.sum() > 0:
                first_val_idx = self.df[mask].index[0]
                mask = mask & (self.df.index >= first_val_idx + self.purge_embargo)
                # Also remove last purge_embargo from validation
                if mask.sum() > 0:
                    last_val_idx = self.df[mask].index[-1]
                    mask = mask & (self.df.index <= last_val_idx - self.purge_embargo)

        elif split == 'test':
            # Remove first purge_embargo samples from test
            if mask.sum() > 0:
                first_test_idx = self.df[mask].index[0]
                mask = mask & (self.df.index >= first_test_idx + self.purge_embargo)

        return self.df[mask].reset_index(drop=True)

    def _materialize(self):
        """Convert the pandas frame into arrays used by __getitem__."""
        self.df = self.df.reset_index(drop=True)
        market_cols = self.feature_engine.get_feature_columns()
        osc_cols = (
            get_oscillation_columns(self.osc_scales) if self.osc_scales else []
        )
        self.feature_cols = market_cols + osc_cols

        # Every mode keeps all oscillation slots at identical width so A/B
        # and ablation variants share the same parameter count. Modes differ
        # only in which statistics carry information.
        needs_real_cols = self.oscillation_mode != "none"
        if needs_real_cols and osc_cols:
            missing = [c for c in osc_cols if c not in self.df.columns]
            if missing:
                raise ValueError(
                    f"oscillation_mode={self.oscillation_mode!r} but columns "
                    f"missing from frame: {missing[:3]}... (compute them via "
                    f"load_processed_frame(include_oscillation=True))"
                )

        if self.oscillation_mode in ("real", "surrogate"):
            feature_frame = self.df[self.feature_cols]
        elif self.oscillation_mode == "shuffle":
            # N1: preserve each column's marginal values but destroy all
            # temporal alignment. Permutation seed derives from the column
            # name so every split sees the same shuffled frame.
            import zlib
            n = len(self.df)
            osc_data = {}
            for c in osc_cols:
                col = self.df[c].to_numpy()
                seed = zlib.crc32(c.encode("utf-8")) & 0xFFFFFFFF
                perm = np.random.default_rng(seed).permutation(n)
                osc_data[c] = col[perm]
            feature_frame = pd.concat(
                [self.df[market_cols], pd.DataFrame(osc_data)], axis=1
            )[self.feature_cols]
        elif self.oscillation_mode in OSC_ACTIVE_STATS:
            # B2/B3/B5: keep only the group's statistics live; zero the rest.
            active = OSC_ACTIVE_STATS[self.oscillation_mode]
            osc_data = {}
            for p in self.osc_scales:
                for s in OSC_STATS:
                    c = f"osc_{p}m_{s}"
                    if s in active:
                        osc_data[c] = self.df[c].to_numpy()
                    else:
                        osc_data[c] = np.zeros(len(self.df), dtype=np.float64)
            feature_frame = pd.concat(
                [self.df[market_cols], pd.DataFrame(osc_data)], axis=1
            )[self.feature_cols]
        else:
            market_frame = self.df[market_cols]
            if osc_cols:
                zeros = pd.DataFrame(
                    np.zeros((len(self.df), len(osc_cols)), dtype=np.float64),
                    columns=osc_cols,
                )
                feature_frame = pd.concat([market_frame, zeros], axis=1)
            else:
                feature_frame = market_frame

        self.feature_matrix = feature_frame.to_numpy(dtype=np.float32)
        self.timestamps = self.df['timestamp'].to_numpy(dtype=np.int64)

        self.target_return = np.stack(
            [self.df[f'target_return_{H}'].to_numpy(dtype=np.float32)
             for H in self.target_horizons], axis=1)
        self.target_direction = np.stack(
            [self.df[f'target_direction_{H}'].to_numpy(dtype=np.int64)
             for H in self.target_horizons], axis=1)
        self.target_volatility = np.stack(
            [self.df[f'target_volatility_{H}'].to_numpy(dtype=np.float32)
             for H in self.target_horizons], axis=1)

        self.valid_indices = self._get_valid_indices()
        # Feature normalization is fitted on the train split by the trainer
        # (scaler_id discipline: train-fold statistics only).
        self.feature_mean = None
        self.feature_std = None
        print(f"Dataset split '{self._split}': {len(self.valid_indices)} samples")

    def _get_valid_indices(self) -> np.ndarray:
        """
        Vectorized valid-index computation: a row is usable when its
        lookback feature window and all horizon targets are NaN-free.
        """
        n = len(self.df)
        feat_nan = np.isnan(self.feature_matrix).any(axis=1).astype(np.int64)
        # Windowed NaN count ending at each row (inclusive lookback window).
        # full[i] sums feat_nan[max(0, i-L+1) .. i]; rows with i < L-1 are
        # masked out below regardless.
        window_nan = np.convolve(
            feat_nan, np.ones(self.lookback, dtype=np.int64), mode='full'
        )[:n]
        target_nan = (
            np.isnan(self.target_return).any(axis=1)
            | np.isnan(self.target_volatility).any(axis=1)
        ).astype(np.int64)

        valid = (window_nan == 0) & (target_nan == 0)
        # Rows before the first full lookback window can never be valid;
        # convolve already zero-pads the head, but guard explicitly.
        valid[: self.lookback - 1] = False
        idx = np.flatnonzero(valid)
        print(f"Valid indices: {len(idx)} out of {n} rows")
        print(f"Lookback: {self.lookback}, Max horizon: {max(self.target_horizons)}")
        return idx

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.

        Returns:
            Dictionary with:
            - features: tensor of shape (lookback, n_features)
            - target_return: tensor of shape (n_horizons,)
            - target_direction: tensor of shape (n_horizons,)
            - target_volatility: tensor of shape (n_horizons,)
            - timestamp: scalar timestamp
        """
        row_idx = int(self.valid_indices[idx])
        start_idx = row_idx - self.lookback + 1

        features = self.feature_matrix[start_idx:row_idx + 1]
        if self.feature_mean is not None:
            features = (features - self.feature_mean) / self.feature_std

        return {
            'features': torch.from_numpy(features.copy()),
            'target_return': torch.from_numpy(
                self.target_return[row_idx].copy()),
            'target_direction': torch.from_numpy(
                self.target_direction[row_idx].copy()),
            'target_volatility': torch.from_numpy(
                self.target_volatility[row_idx].copy()),
            'timestamp': torch.tensor(self.timestamps[row_idx], dtype=torch.long),
        }


def _frame_cache_path(db_path, lookback, target_horizons, include_oscillation,
                      osc_scales, osc_surrogate, mtf_timeframes, regime_state):
    """Content-keyed cache path for the processed feature frame."""
    import hashlib
    st = os.stat(db_path)
    key = "|".join(map(str, [
        os.path.abspath(db_path), st.st_size, int(st.st_mtime),
        lookback, tuple(target_horizons), include_oscillation,
        tuple(osc_scales), osc_surrogate, tuple(mtf_timeframes or ()),
        regime_state,
    ]))
    digest = hashlib.md5(key.encode()).hexdigest()[:16]
    cache_dir = Path(__file__).parent.parent.parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"processed_frame_{digest}.pkl"


def load_processed_frame(
    db_path: str,
    lookback: int = 512,
    target_horizons: List[int] = [5, 15, 60],
    include_oscillation: bool = False,
    osc_scales=(15, 30, 60, 120, 240),
    osc_surrogate: bool = False,
    mtf_timeframes=(),
    regime_state: bool = False,
    use_cache: bool = True,
) -> Tuple[pd.DataFrame, MarketStateFeatures]:
    """
    Load OHLCV data and compute all features + targets once, returning the
    processed frame so multiple dataset splits can share the expensive pass.

    The result is pickled to cache/ keyed on DB mtime + all feature params,
    so the ~2min feature pass runs once per unique configuration instead of
    once per training run.
    """
    cache_path = (
        _frame_cache_path(db_path, lookback, target_horizons,
                          include_oscillation, osc_scales, osc_surrogate,
                          mtf_timeframes, regime_state)
        if use_cache else None
    )
    if cache_path is not None and cache_path.exists():
        df = pd.read_pickle(cache_path)
        feature_engine = MarketStateFeatures(
            lookback=lookback, mtf_timeframes=mtf_timeframes,
            regime_state=regime_state)
        print(f"Loaded cached frame: {len(df)} rows ({cache_path.name})")
        return df, feature_engine

    feature_engine = MarketStateFeatures(
        lookback=lookback, mtf_timeframes=mtf_timeframes,
        regime_state=regime_state)
    df = feature_engine.load_data(db_path)
    print(f"Loaded {len(df)} rows from database")
    df = feature_engine.compute_all_features(df)
    if include_oscillation:
        df = OscillationStateFeatures(
            scales=osc_scales, surrogate=osc_surrogate
        ).compute(df)

    tmp = MarketStateDataset.__new__(MarketStateDataset)
    tmp.df = df
    tmp.target_horizons = target_horizons
    df = tmp._generate_targets()

    if cache_path is not None:
        df.to_pickle(cache_path)
        print(f"Cached processed frame -> {cache_path}")
    return df, feature_engine


def create_walk_forward_splits(
    db_path: str,
    lookback: int = 512,
    target_horizons: List[int] = [5, 15, 60],
    n_folds: int = 5,
    purge_embargo: int = 60,
) -> List[Tuple[MarketStateDataset, MarketStateDataset, MarketStateDataset]]:
    """
    Create walk-forward train/validation/test splits.

    NOTE: superseded by experiments/walk_forward_btc.py, which shares one
    processed frame across folds and supports test_end bounds, oscillation
    modes and per-fold scalers. Kept for reference.

    Args:
        db_path: Path to btc_unified.db
        lookback: Context length
        target_horizons: Future horizons
        n_folds: Number of walk-forward folds
        purge_embargo: Embargo period in minutes

    Returns:
        List of (train, val, test) dataset tuples
    """
    # Load full data to determine timestamps
    feature_engine = MarketStateFeatures(lookback=lookback)
    df = feature_engine.load_data(db_path)

    total_length = len(df)
    fold_size = total_length // (n_folds + 2)  # +2 for initial train and final test

    splits = []

    for fold in range(n_folds):
        train_end_idx = fold_size * (fold + 1)
        val_end_idx = train_end_idx + fold_size
        test_end_idx = val_end_idx + fold_size

        train_end = df.iloc[train_end_idx]['timestamp']
        val_end = df.iloc[val_end_idx]['timestamp']

        train = MarketStateDataset(
            db_path=db_path,
            lookback=lookback,
            target_horizons=target_horizons,
            split='train',
            train_end=train_end,
            val_end=val_end,
            purge_embargo=purge_embargo,
        )

        val = MarketStateDataset(
            db_path=db_path,
            lookback=lookback,
            target_horizons=target_horizons,
            split='validation',
            train_end=train_end,
            val_end=val_end,
            purge_embargo=purge_embargo,
        )

        test = MarketStateDataset(
            db_path=db_path,
            lookback=lookback,
            target_horizons=target_horizons,
            split='test',
            train_end=train_end,
            val_end=val_end,
            purge_embargo=purge_embargo,
        )

        splits.append((train, val, test))
        print(f"Fold {fold}: train={len(train)}, val={len(val)}, test={len(test)}")

    return splits


if __name__ == "__main__":
    # Test the dataset with a reasonable subset
    db_path = r'C:/Users/Public/Documents/BTCData/btc_unified.db'

    # Use a larger time range for testing (need enough for warm-up)
    import time
    start_time = time.time()

    train = MarketStateDataset(
        db_path=db_path,
        lookback=128,  # Smaller for testing
        target_horizons=[5, 15],
        start_time=1725447600000,  # Specific start
        end_time=1727211600000,    # 20 days later
        split='train',
    )

    print(f"\nTrain samples: {len(train)}")
    print(f"Loading time: {time.time() - start_time:.2f}s")

    if len(train) > 0:
        # Get a sample
        sample = train[0]
        print(f"\nSample keys: {sample.keys()}")
        print(f"Features shape: {sample['features'].shape}")
        print(f"Target return shape: {sample['target_return'].shape}")
        print(f"Target direction shape: {sample['target_direction'].shape}")
        print(f"Target volatility shape: {sample['target_volatility'].shape}")
        print(f"Timestamp: {sample['timestamp']}")
