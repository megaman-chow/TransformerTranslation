"""
Dataset for Model A: Direct Market-State Representation
Implements causal feature computation, target generation, and walk-forward splits.
"""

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


class MarketStateDataset(Dataset):
    """
    PyTorch Dataset for Model A market-state forecasting.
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
        purge_embargo: int = 60,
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
        """
        self.db_path = db_path
        self.lookback = lookback
        self.target_horizons = target_horizons
        self.purge_embargo = purge_embargo

        # Load data
        self.feature_engine = MarketStateFeatures(lookback=lookback)
        self.df = self.feature_engine.load_data(db_path, start_time, end_time)

        print(f"Loaded {len(self.df)} rows from database")

        # Compute features
        self.df = self.feature_engine.compute_all_features(self.df)

        # Generate targets
        self.df = self._generate_targets()

        # Apply split and purging (only if not using explicit time range)
        if start_time is None and end_time is None:
            self.df = self._apply_split(split, train_end, val_end)
        else:
            # When using explicit time range, just use all data for the specified split
            print(f"Using explicit time range, skipping split logic")

        # Get valid indices
        self.valid_indices = self._get_valid_indices()

        print(f"Dataset split '{split}': {len(self.valid_indices)} samples")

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

            # Future realized volatility (sum of squared returns)
            future_returns = []
            for i in range(len(df)):
                if i + H < len(df):
                    returns = df['log_return_1'].iloc[i + 1 : i + H + 1].values
                    future_returns.append(np.sum(returns**2))
                else:
                    future_returns.append(np.nan)

            df[f'target_volatility_{H}'] = future_returns

        return df

    def _apply_split(
        self,
        split: str,
        train_end: Optional[int],
        val_end: Optional[int],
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

    def _get_valid_indices(self) -> List[int]:
        """
        Get indices where we have valid features and targets.

        Returns:
            List of valid row indices
        """
        feature_cols = self.feature_engine.get_feature_columns()
        target_cols = []
        for H in self.target_horizons:
            target_cols.extend([
                f'target_return_{H}',
                f'target_direction_{H}',
                f'target_volatility_{H}',
            ])

        valid = []
        for idx in range(self.lookback, len(self.df) - max(self.target_horizons)):
            # Check features
            features = self.df.loc[idx - self.lookback + 1 : idx, feature_cols].values
            if np.isnan(features).any():
                continue

            # Check targets
            targets = self.df.loc[idx, target_cols].values
            if np.isnan(targets).any():
                continue

            valid.append(idx)

        print(f"Valid indices: {len(valid)} out of {len(self.df)} rows")
        print(f"Lookback: {self.lookback}, Max horizon: {max(self.target_horizons)}")
        if len(valid) == 0 and len(self.df) > 0:
            # Debug: check first few rows
            print("Checking NaN in features:")
            for i in range(min(10, len(self.df))):
                nan_count = self.df.loc[i, feature_cols].isna().sum()
                print(f"  Row {i}: {nan_count} NaN features")
        return valid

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
        row_idx = self.valid_indices[idx]
        feature_cols = self.feature_engine.get_feature_columns()

        # Get feature sequence
        start_idx = row_idx - self.lookback + 1
        features = self.df.loc[start_idx:row_idx, feature_cols].values

        # Get targets
        target_returns = []
        target_directions = []
        target_volatilities = []

        for H in self.target_horizons:
            target_returns.append(self.df.loc[row_idx, f'target_return_{H}'])
            target_directions.append(self.df.loc[row_idx, f'target_direction_{H}'])
            target_volatilities.append(self.df.loc[row_idx, f'target_volatility_{H}'])

        timestamp = self.df.loc[row_idx, 'timestamp']

        return {
            'features': torch.tensor(features, dtype=torch.float32),
            'target_return': torch.tensor(target_returns, dtype=torch.float32),
            'target_direction': torch.tensor(target_directions, dtype=torch.long),
            'target_volatility': torch.tensor(target_volatilities, dtype=torch.float32),
            'timestamp': torch.tensor(timestamp, dtype=torch.long),
        }


def create_walk_forward_splits(
    db_path: str,
    lookback: int = 512,
    target_horizons: List[int] = [5, 15, 60],
    n_folds: int = 5,
    purge_embargo: int = 60,
) -> List[Tuple[MarketStateDataset, MarketStateDataset, MarketStateDataset]]:
    """
    Create walk-forward train/validation/test splits.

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
