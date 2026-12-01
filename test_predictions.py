"""
Test script to show Model A predictions vs actual values
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from torch.utils.data import DataLoader
from src.datasets.market_state_dataset import MarketStateDataset
from src.models.causal_transformer import MarketStateTransformer


def main():
    db_path = r'C:/Users/Public/Documents/BTCData/btc_unified.db'

    print("=" * 60)
    print("Model A: Prediction Analysis")
    print("=" * 60)

    # Load trained model (if checkpoint exists) or create new
    print("\n1. Loading Model")
    print("-" * 60)

    model = MarketStateTransformer(
        n_features=31,
        d_model=128,
        n_layers=4,
        n_query_heads=4,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=128,
        n_horizons=3,
    )

    # Try to load checkpoint
    try:
        checkpoint = torch.load('checkpoints_model_a/best_model.pt', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded trained model from checkpoint")
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
        print(f"Best val loss: {checkpoint['best_val_loss']:.4f}")
    except:
        print("No checkpoint found, using randomly initialized model")

    model.eval()

    # Create test dataset
    print("\n2. Creating Test Dataset")
    print("-" * 60)

    dataset = MarketStateDataset(
        db_path=db_path,
        lookback=128,
        target_horizons=[5, 15, 60],
        start_time=1727211600000,  # After training period
        end_time=1727470800000,    # 3 days
        split='test',
    )

    print(f"Test samples: {len(dataset)}")

    if len(dataset) == 0:
        print("No test samples available. Using training data for demonstration.")
        dataset = MarketStateDataset(
            db_path=db_path,
            lookback=128,
            target_horizons=[5, 15, 60],
            start_time=1725447600000,
            end_time=1727211600000,
            split='train',
        )
        print(f"Using {len(dataset)} samples from training period")

    # Get a batch of predictions
    print("\n3. Generating Predictions")
    print("-" * 60)

    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    batch = next(iter(dataloader))

    with torch.no_grad():
        outputs = model(batch['features'])

    # Convert to numpy for easier analysis
    pred_returns = outputs['return_pred'].numpy()
    pred_directions = outputs['direction_logits'].argmax(dim=-1).numpy()
    pred_volatilities = outputs['volatility_pred'].numpy()

    actual_returns = batch['target_return'].numpy()
    actual_directions = batch['target_direction'].numpy()
    actual_volatilities = batch['target_volatility'].numpy()

    horizons = [5, 15, 60]

    # Analyze predictions
    print("\n4. Prediction Analysis")
    print("-" * 60)

    for i, H in enumerate(horizons):
        print(f"\nHorizon {H} minutes:")
        print(f"  Predicted returns: mean={pred_returns[:, i].mean():.6f}, std={pred_returns[:, i].std():.6f}")
        print(f"  Actual returns:   mean={actual_returns[:, i].mean():.6f}, std={actual_returns[:, i].std():.6f}")

        # Return error
        return_errors = pred_returns[:, i] - actual_returns[:, i]
        print(f"  Return MAE: {np.abs(return_errors).mean():.6f}")
        print(f"  Return RMSE: {np.sqrt((return_errors**2).mean()):.6f}")

        # Direction accuracy
        direction_accuracy = (pred_directions[:, i] == actual_directions[:, i]).mean()
        print(f"  Direction accuracy: {direction_accuracy:.2%}")

        # Volatility error
        vol_errors = pred_volatilities[:, i] - actual_volatilities[:, i]
        print(f"  Volatility MAE: {np.abs(vol_errors).mean():.6f}")

    # Show individual predictions
    print("\n5. Individual Sample Predictions")
    print("-" * 60)

    n_samples = min(5, len(batch['features']))
    for i in range(n_samples):
        print(f"\nSample {i+1}:")
        for j, H in enumerate(horizons):
            print(f"  {H}m horizon:")
            print(f"    Predicted return: {pred_returns[i, j]:.6f}")
            print(f"    Actual return:   {actual_returns[i, j]:.6f}")
            print(f"    Predicted dir:   {pred_directions[i, j]} (0=down, 1=neutral, 2=up)")
            print(f"    Actual dir:      {actual_directions[i, j]} (0=down, 1=neutral, 2=up)")
            print(f"    Predicted vol:   {pred_volatilities[i, j]:.6f}")
            print(f"    Actual vol:      {actual_volatilities[i, j]:.6f}")

    # Baseline comparison
    print("\n6. Baseline Comparison")
    print("-" * 60)

    print("\nNaive baseline (predict zero return):")
    for i, H in enumerate(horizons):
        zero_pred = np.zeros_like(actual_returns[:, i])
        zero_error = np.abs(zero_pred - actual_returns[:, i]).mean()
        model_error = np.abs(pred_returns[:, i] - actual_returns[:, i]).mean()
        print(f"  {H}m horizon:")
        print(f"    Zero prediction MAE: {zero_error:.6f}")
        print(f"    Model prediction MAE: {model_error:.6f}")
        if model_error < zero_error:
            print(f"    Model beats baseline by {(zero_error - model_error)/zero_error:.1%}")
        else:
            print(f"    Model worse than baseline by {(model_error - zero_error)/zero_error:.1%}")

    print("\n" + "=" * 60)
    print("Prediction analysis completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
