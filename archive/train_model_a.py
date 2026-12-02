"""
Training script for Model A: Direct Market-State Transformer
Implements the training procedure from Section 10 of the blueprint.
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime

from src.datasets.market_state_dataset import MarketStateDataset
from src.models.causal_transformer import MarketStateTransformer


class ModelATrainer:
    """
    Trainer for Model A with reproducibility and logging.
    """

    def __init__(
        self,
        config: dict,
        seed: int = 42,
    ):
        """
        Args:
            config: Configuration dictionary
            seed: Random seed for reproducibility
        """
        self.config = config
        self.seed = seed

        # Set random seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # Create datasets
        self.train_dataset = MarketStateDataset(
            db_path=config['db_path'],
            lookback=config['lookback'],
            target_horizons=config['target_horizons'],
            start_time=config.get('train_start_time'),
            end_time=config.get('train_end_time'),
            split='train',
        )

        self.val_dataset = MarketStateDataset(
            db_path=config['db_path'],
            lookback=config['lookback'],
            target_horizons=config['target_horizons'],
            start_time=config.get('val_start_time'),
            end_time=config.get('val_end_time'),
            split='test',  # Using test as validation for now
        )

        print(f"Train samples: {len(self.train_dataset)}")
        print(f"Val samples: {len(self.val_dataset)}")

        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config['batch_size'],
            shuffle=False,  # Don't shuffle time series
            num_workers=0,
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=0,
        )

        # Create model
        self.model = MarketStateTransformer(
            n_features=config['n_features'],
            d_model=config['d_model'],
            n_layers=config['n_layers'],
            n_query_heads=config['n_query_heads'],
            n_kv_heads=config['n_kv_heads'],
            d_ff=config['d_ff'],
            max_seq_len=config['max_seq_len'],
            rope_base=config['rope_base'],
            dropout=config['dropout'],
            n_horizons=len(config['target_horizons']),
        ).to(self.device)

        print(f"Model parameters: {self.model.get_num_params():,}")

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # Scheduler
        total_steps = len(self.train_loader) * config['n_epochs']
        warmup_steps = int(total_steps * config['warmup_ratio'])

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=config['lr'] * 0.1,
        )

        self.warmup_steps = warmup_steps
        self.current_step = 0

        # Loss weights
        self.lambda_return = config.get('lambda_return', 1.0)
        self.lambda_direction = config.get('lambda_direction', 1.0)
        self.lambda_volatility = config.get('lambda_volatility', 1.0)

        # Logging
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')

    def compute_loss(self, batch: dict) -> dict:
        """
        Compute multi-task loss.

        Args:
            batch: Batch dictionary with features and targets

        Returns:
            Dictionary with individual losses and total loss
        """
        # Forward pass
        outputs = self.model(batch['features'].to(self.device))

        # Return loss (MSE)
        return_loss = F.mse_loss(
            outputs['return_pred'],
            batch['target_return'].to(self.device)
        )

        # Direction loss (CrossEntropy)
        direction_loss = F.cross_entropy(
            outputs['direction_logits'].view(-1, 3),
            batch['target_direction'].view(-1).to(self.device)
        )

        # Volatility loss (MSE)
        volatility_loss = F.mse_loss(
            outputs['volatility_pred'],
            batch['target_volatility'].to(self.device)
        )

        # Total loss
        total_loss = (
            self.lambda_return * return_loss +
            self.lambda_direction * direction_loss +
            self.lambda_volatility * volatility_loss
        )

        return {
            'total': total_loss,
            'return': return_loss,
            'direction': direction_loss,
            'volatility': volatility_loss,
        }

    def train_epoch(self, epoch: int) -> dict:
        """
        Train for one epoch.

        Returns:
            Dictionary with average losses
        """
        self.model.train()

        epoch_losses = {
            'total': [],
            'return': [],
            'direction': [],
            'volatility': [],
        }

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch in pbar:
            # Forward pass
            losses = self.compute_loss(batch)

            # Backward pass
            self.optimizer.zero_grad()
            losses['total'].backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['grad_clip']
            )

            # Optimizer step
            self.optimizer.step()

            # Scheduler step (warmup + cosine)
            if self.current_step < self.warmup_steps:
                # Linear warmup
                lr = self.config['lr'] * (self.current_step / self.warmup_steps)
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr
            else:
                self.scheduler.step()

            self.current_step += 1

            # Log losses
            for key in epoch_losses:
                epoch_losses[key].append(losses[key].item())

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}",
            })

        # Compute averages
        avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}
        return avg_losses

    @torch.no_grad()
    def validate(self) -> dict:
        """
        Validate on validation set.

        Returns:
            Dictionary with average losses
        """
        self.model.eval()

        val_losses = {
            'total': [],
            'return': [],
            'direction': [],
            'volatility': [],
        }

        for batch in tqdm(self.val_loader, desc="Validation"):
            losses = self.compute_loss(batch)

            for key in val_losses:
                val_losses[key].append(losses[key].item())

        avg_losses = {key: np.mean(values) for key, values in val_losses.items()}
        return avg_losses

    def train(self):
        """
        Full training loop.
        """
        print(f"\nStarting training for {self.config['n_epochs']} epochs")
        print(f"Total steps: {len(self.train_loader) * self.config['n_epochs']}")
        print(f"Warmup steps: {self.warmup_steps}\n")

        for epoch in range(1, self.config['n_epochs'] + 1):
            # Train
            train_losses = self.train_epoch(epoch)
            self.train_losses.append(train_losses)

            # Validate
            val_losses = self.validate()
            self.val_losses.append(val_losses)

            # Print summary
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Train Loss: {train_losses['total']:.4f}")
            print(f"    - Return: {train_losses['return']:.4f}")
            print(f"    - Direction: {train_losses['direction']:.4f}")
            print(f"    - Volatility: {train_losses['volatility']:.4f}")
            print(f"  Val Loss: {val_losses['total']:.4f}")
            print(f"    - Return: {val_losses['return']:.4f}")
            print(f"    - Direction: {val_losses['direction']:.4f}")
            print(f"    - Volatility: {val_losses['volatility']:.4f}")

            # Save best model
            if val_losses['total'] < self.best_val_loss:
                self.best_val_loss = val_losses['total']
                self.save_checkpoint(epoch, is_best=True)
                print(f"  Saved best model (val_loss: {self.best_val_loss:.4f})")

            # Save periodic checkpoint
            if epoch % self.config.get('save_every', 5) == 0:
                self.save_checkpoint(epoch, is_best=False)

        print("\nTraining completed!")

    def save_checkpoint(self, epoch: int, is_best: bool):
        """
        Save model checkpoint.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'seed': self.seed,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'current_step': self.current_step,
        }

        if is_best:
            path = 'checkpoints_model_a/best_model.pt'
        else:
            path = f'checkpoints_model_a/checkpoint_epoch_{epoch}.pt'

        Path('checkpoints_model_a').mkdir(exist_ok=True)
        torch.save(checkpoint, path)
        print(f"  Saved checkpoint: {path}")


def main():
    # Configuration (small model for testing)
    config = {
        'db_path': r'C:/Users/Public/Documents/BTCData/btc_unified.db',
        'lookback': 128,  # Reduced for faster training
        'target_horizons': [5, 15, 60],
        'n_features': 31,

        # Time ranges for faster testing
        'train_start_time': 1725447600000,  # Sep 4, 2024
        'train_end_time': 1727211600000,    # Sep 24, 2024 (20 days)
        'val_start_time': 1727211600000,
        'val_end_time': 1727470800000,     # Sep 27, 2024 (3 days)

        # Model architecture (small)
        'd_model': 128,
        'n_layers': 4,
        'n_query_heads': 4,
        'n_kv_heads': 2,
        'd_ff': 512,
        'max_seq_len': 128,  # Match lookback
        'rope_base': 10000,
        'dropout': 0.1,

        # Training
        'n_epochs': 3,  # Reduced for testing
        'batch_size': 16,
        'lr': 1e-4,
        'weight_decay': 0.01,
        'grad_clip': 1.0,
        'warmup_ratio': 0.1,
        'save_every': 5,

        # Loss weights
        'lambda_return': 1.0,
        'lambda_direction': 1.0,
        'lambda_volatility': 1.0,
    }

    # Save config
    Path('checkpoints_model_a').mkdir(exist_ok=True)
    with open('checkpoints_model_a/config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print("=" * 60)
    print("Model A Training")
    print("=" * 60)
    print(f"Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 60)

    # Create trainer
    trainer = ModelATrainer(config, seed=42)

    # Train
    trainer.train()

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
