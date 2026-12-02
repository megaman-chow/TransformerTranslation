"""
Test script for Model A: Transformer + Dataset integration
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.features.market_state import MarketStateFeatures
from src.datasets.market_state_dataset import MarketStateDataset
from src.models.causal_transformer import MarketStateTransformer


def main():
    db_path = r'C:/Users/Public/Documents/BTCData/btc_unified.db'

    print("=" * 60)
    print("Model A: Transformer + Dataset Integration Test")
    print("=" * 60)

    # Create dataset
    print("\n1. Creating Dataset")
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

    # Create model (small for testing)
    print("\n2. Creating Transformer Model")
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

    print(f"Model parameters: {model.get_num_params():,}")
    print(f"Trainable parameters: {model.get_num_trainable_params():,}")

    # Test single sample
    print("\n3. Testing Single Sample")
    print("-" * 60)

    sample = dataset[0]
    features = sample['features'].unsqueeze(0)  # Add batch dimension

    model.eval()
    with torch.no_grad():
        outputs = model(features)

    print(f"Input shape: {features.shape}")
    print(f"Return prediction: {outputs['return_pred'].shape}")
    print(f"Direction logits: {outputs['direction_logits'].shape}")
    print(f"Volatility prediction: {outputs['volatility_pred'].shape}")

    # Test batch
    print("\n4. Testing Batch Processing")
    print("-" * 60)

    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    batch = next(iter(dataloader))

    print(f"Batch features shape: {batch['features'].shape}")
    print(f"Batch target returns: {batch['target_return'].shape}")

    with torch.no_grad():
        outputs = model(batch['features'])

    print(f"Batch return predictions: {outputs['return_pred'].shape}")
    print(f"Batch direction logits: {outputs['direction_logits'].shape}")
    print(f"Batch volatility predictions: {outputs['volatility_pred'].shape}")

    # Test loss computation
    print("\n5. Testing Loss Computation")
    print("-" * 60)

    # Return loss (MSE)
    return_loss = F.mse_loss(outputs['return_pred'], batch['target_return'])
    print(f"Return MSE loss: {return_loss.item():.6f}")

    # Direction loss (CrossEntropy)
    direction_loss = F.cross_entropy(
        outputs['direction_logits'].view(-1, 3),
        batch['target_direction'].view(-1)
    )
    print(f"Direction CrossEntropy loss: {direction_loss.item():.6f}")

    # Volatility loss (MSE)
    volatility_loss = F.mse_loss(outputs['volatility_pred'], batch['target_volatility'])
    print(f"Volatility MSE loss: {volatility_loss.item():.6f}")

    # Combined loss
    total_loss = return_loss + direction_loss + volatility_loss
    print(f"Total loss: {total_loss.item():.6f}")

    # Test training step
    print("\n6. Testing Training Step")
    print("-" * 60)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    optimizer.zero_grad()
    outputs = model(batch['features'])

    return_loss = F.mse_loss(outputs['return_pred'], batch['target_return'])
    direction_loss = F.cross_entropy(
        outputs['direction_logits'].view(-1, 3),
        batch['target_direction'].view(-1)
    )
    volatility_loss = F.mse_loss(outputs['volatility_pred'], batch['target_volatility'])
    total_loss = return_loss + direction_loss + volatility_loss

    total_loss.backward()
    optimizer.step()

    print(f"Training step completed")
    print(f"Loss before step: {total_loss.item():.6f}")

    # Check gradients
    has_grad = sum(p.grad is not None for p in model.parameters())
    print(f"Parameters with gradients: {has_grad}/{model.get_num_params()}")

    print("\n" + "=" * 60)
    print("Integration test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
