import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import math
import time

sys.path.insert(0, os.path.dirname(__file__))

import config_gpt as config
from src.model_gpt import GPTModel
from src.dataset_lm import load_datasets
from src.telegram_notifier import (
    notify_training_start,
    notify_epoch_start,
    notify_epoch_complete,
    notify_best_checkpoint,
    notify_early_stopping,
    notify_training_complete,
    notify_error,
)


def create_model(vocab_size):
    return GPTModel(
        vocab_size=vocab_size,
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        d_ff=config.D_FF,
        max_len=config.MAX_SEQ_LEN,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)


def build_optimizer(model):
    return AdamW(model.parameters(), lr=config.LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)


def get_lr(step):
    return config.LEARNING_RATE * min(1.0, step / config.WARMUP_STEPS)


def compute_loss(logits, targets, pad_id):
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_id,
    )
    return loss


def compute_perplexity(loss):
    return math.exp(loss)


@torch.no_grad()
def evaluate(model, dataloader, pad_id):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    
    for input_ids, target_ids in tqdm(dataloader, desc="Evaluating"):
        input_ids = input_ids.to(config.DEVICE)
        target_ids = target_ids.to(config.DEVICE)
        
        logits = model(input_ids)
        loss = compute_loss(logits, target_ids, pad_id)
        
        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)
    
    avg_loss = total_loss / total_samples
    perplexity = compute_perplexity(avg_loss)
    return avg_loss, perplexity


def train_epoch(model, dataloader, optimizer, pad_id, step):
    model.train()
    total_loss = 0.0
    total_samples = 0
    progress = tqdm(dataloader, desc="Training")
    
    for input_ids, target_ids in progress:
        input_ids = input_ids.to(config.DEVICE)
        target_ids = target_ids.to(config.DEVICE)
        
        optimizer.zero_grad()
        logits = model(input_ids)
        loss = compute_loss(logits, target_ids, pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()
        
        step[0] += 1
        lr = get_lr(step[0])
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        
        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)
        progress.set_postfix({"loss": loss.item(), "lr": lr})
    
    return total_loss / total_samples


def main():
    print(f"Using device: {config.DEVICE}")
    print(f"GPT Language Model Configuration:")
    print(f"  Dataset: {config.DATASET_NAME}/{config.DATASET_CONFIG}")
    print(f"  Model: d_model={config.D_MODEL}, layers={config.NUM_LAYERS}")
    print(f"  Parameters: Will be calculated after model creation")
    
    # Load datasets
    train_dataset, val_dataset, tokenizer = load_datasets(
        tokenizer_dir=config.TOKENIZER_DIR,
        vocab_size=config.VOCAB_SIZE,
        max_seq_len=config.MAX_SEQ_LEN,
        max_train_samples=config.MAX_TRAIN_SAMPLES,
        max_val_samples=config.MAX_VAL_SAMPLES,
    )
    
    print(f"Vocab size: {tokenizer.get_vocab_size()}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
    )
    
    # Create model
    model = create_model(tokenizer.get_vocab_size())
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    
    optimizer = build_optimizer(model)
    
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # Notify training start
    notify_training_start(config)

    # Auto-resume from checkpoint if exists
    start_epoch = 1
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "latest.pt")
    if os.path.exists(checkpoint_path):
        print(f"Found checkpoint at {checkpoint_path}, resuming training...")
        checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_perplexity = checkpoint.get("best_perplexity", float('inf'))
        no_improve_count = checkpoint.get("no_improve_count", 0)
        step = checkpoint.get("step", [0])
        patience = checkpoint.get("patience", 3)
        print(f"Resuming from epoch {start_epoch}, best perplexity: {best_perplexity:.2f}")
    else:
        print("No checkpoint found, starting from scratch")
        best_perplexity = float('inf')
        no_improve_count = 0
        step = [0]
        patience = 3

    pad_id = tokenizer.token_to_id("<pad>")

    total_start_time = time.time()

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        epoch_start_time = time.time()
        notify_epoch_start(epoch, config.NUM_EPOCHS)

        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, pad_id, step)
        train_perplexity = compute_perplexity(train_loss)
        print(f"Train loss: {train_loss:.4f} | Perplexity: {train_perplexity:.2f}")

        val_loss, val_perplexity = evaluate(model, val_loader, pad_id)
        print(f"Val loss: {val_loss:.4f} | Perplexity: {val_perplexity:.2f}")

        epoch_duration = (time.time() - epoch_start_time) / 60  # in minutes

        if val_perplexity < best_perplexity:
            best_perplexity = val_perplexity
            no_improve_count = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "perplexity": val_perplexity,
                    "val_loss": val_loss,
                },
                os.path.join(config.CHECKPOINT_DIR, "best.pt"),
            )
            print("Saved new best checkpoint.")
            notify_best_checkpoint(epoch, val_perplexity, val_loss)
        else:
            no_improve_count += 1
            print(f"No improvement for {no_improve_count} epoch(s)")

        notify_epoch_complete(epoch, config.NUM_EPOCHS, train_loss, train_perplexity, val_loss, val_perplexity, epoch_duration)
        
        if epoch % config.SAVE_EVERY == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "perplexity": val_perplexity,
                    "val_loss": val_loss,
                },
                os.path.join(config.CHECKPOINT_DIR, f"epoch_{epoch}.pt"),
            )

        # Save latest checkpoint for auto-resume
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "perplexity": val_perplexity,
                "val_loss": val_loss,
                "best_perplexity": best_perplexity,
                "no_improve_count": no_improve_count,
                "step": step,
                "patience": patience,
            },
            checkpoint_path,
        )

        if no_improve_count >= patience:
            print(f"Early stopping at epoch {epoch}")
            notify_early_stopping(epoch, best_perplexity)
            break

    total_time_hours = (time.time() - total_start_time) / 3600
    notify_training_complete(epoch, best_perplexity, total_time_hours)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        print(f"Error: {error_msg}")
        notify_error(error_msg)
        raise
