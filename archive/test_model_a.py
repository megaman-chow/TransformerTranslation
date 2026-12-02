"""
Test script for Model A: Direct Market-State Representation
Demonstrates feature engineering and dataset creation.
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.features.market_state import MarketStateFeatures
from src.datasets.market_state_dataset import MarketStateDataset
import torch

def main():
    db_path = r'C:/Users/Public/Documents/BTCData/btc_unified.db'

    print("=" * 60)
    print("Model A: Direct Market-State Feature Engineering")
    print("=" * 60)

    # Test 1: Feature Engineering
    print("\n1. Testing Feature Engineering")
    print("-" * 60)

    feature_engine = MarketStateFeatures(lookback=512)
    df = feature_engine.load_data(
        db_path,
        start_time=1725447600000,
        end_time=1727211600000,  # 20 days
    )

    print(f"Loaded {len(df)} rows of OHLCV data")
    print(f"Time range: {df['datetime'].min()} to {df['datetime'].max()}")

    df = feature_engine.compute_all_features(df)

    feature_cols = feature_engine.get_feature_columns()
    print(f"\nComputed {len(feature_cols)} features:")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:2d}. {col}")

    # Test 2: Dataset Creation
    print("\n2. Testing Dataset Creation")
    print("-" * 60)

    dataset = MarketStateDataset(
        db_path=db_path,
        lookback=128,
        target_horizons=[5, 15, 60],
        start_time=1725447600000,
        end_time=1727211600000,
        split='train',
    )

    print(f"Dataset size: {len(dataset)} samples")
    print(f"Lookback: {dataset.lookback}")
    print(f"Target horizons: {dataset.target_horizons}")

    # Test 3: Sample Inspection
    print("\n3. Sample Inspection")
    print("-" * 60)

    sample = dataset[0]
    print(f"Sample keys: {list(sample.keys())}")
    print(f"Features shape: {sample['features'].shape}")
    print(f"Target returns: {sample['target_return']}")
    print(f"Target directions: {sample['target_direction']}")
    print(f"Target volatilities: {sample['target_volatility']}")
    print(f"Timestamp: {sample['timestamp']}")

    # Test 4: Batch Loading
    print("\n4. Batch Loading Test")
    print("-" * 60)

    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    batch = next(iter(dataloader))
    print(f"Batch features shape: {batch['features'].shape}")
    print(f"Batch target returns shape: {batch['target_return'].shape}")
    print(f"Batch target directions shape: {batch['target_direction'].shape}")
    print(f"Batch target volatilities shape: {batch['target_volatility'].shape}")

    # Test 5: Feature Statistics
    print("\n5. Feature Statistics")
    print("-" * 60)

    features = sample['features'].numpy()
    print(f"Feature shape: {features.shape}")
    print(f"NaN count: {np.isnan(features).sum()}")
    print(f"Inf count: {np.isinf(features).sum()}")
    print(f"Mean: {np.nanmean(features):.4f}")
    print(f"Std: {np.nanstd(features):.4f}")
    print(f"Min: {np.nanmin(features):.4f}")
    print(f"Max: {np.nanmax(features):.4f}")

    print("\n" + "=" * 60)
    print("Model A market-state pipeline test completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    import numpy as np
    main()
