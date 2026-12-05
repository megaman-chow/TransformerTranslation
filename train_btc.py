"""Training script for the BTC market-state Transformer (Model A).

Chronological train/val/test splits with embargo, multi-task loss
(return / direction / volatility), resumable checkpoints, early stopping.
"""

import os
import sys
import math
import random
import time
import importlib
import contextlib

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))

# One trainer serves every A/B variant: set BTC_CONFIG to the desired
# config module, e.g.  $env:BTC_CONFIG="config_btc_b"  (PowerShell)
# or                            BTC_CONFIG=config_btc_b python train_btc.py
config = importlib.import_module(os.environ.get("BTC_CONFIG", "config_btc"))
from src.datasets.market_state_dataset import (
    MarketStateDataset,
    load_processed_frame,
)
from src.models.causal_transformer import MarketStateTransformer
from src.telegram_notifier import notify_training_event


def safe_notify(message):
    """Telegram is best-effort; a notification failure must never stop training."""
    try:
        notify_training_event(message)
    except Exception as exc:
        print(f"Telegram notification skipped ({type(exc).__name__}).")


def build_datasets():
    """Compute features once, then build chronological splits sharing the frame."""
    df, _ = load_processed_frame(
        config.DB_PATH,
        lookback=config.LOOKBACK,
        target_horizons=config.TARGET_HORIZONS,
        include_oscillation=(config.OSCILLATION_MODE != "none"),
        osc_scales=config.OSC_SCALES,
        osc_surrogate=(config.OSCILLATION_MODE == "surrogate"),
        mtf_timeframes=config.MTF_TIMEFRAMES,
        regime_state=config.REGIME_STATE,
    )
    timestamps = df["timestamp"].to_numpy()
    n = len(timestamps)
    train_end = int(timestamps[int(n * config.TRAIN_FRAC)])
    val_end = int(timestamps[int(n * (config.TRAIN_FRAC + config.VAL_FRAC))])
    print(f"Split bounds: train<= {train_end}, val <= {val_end}")

    kwargs = dict(
        db_path=config.DB_PATH,
        lookback=config.LOOKBACK,
        target_horizons=config.TARGET_HORIZONS,
        purge_embargo=config.PURGE_EMBARGO,
        dataframe=df,
        oscillation_mode=config.OSCILLATION_MODE,
        osc_scales=config.OSC_SCALES,
        mtf_timeframes=config.MTF_TIMEFRAMES,
        regime_state=config.REGIME_STATE,
    )
    train = MarketStateDataset(split="train", train_end=train_end, **kwargs)
    val = MarketStateDataset(
        split="validation", train_end=train_end, val_end=val_end, **kwargs
    )
    test = MarketStateDataset(split="test", val_end=val_end, **kwargs)

    # Robust-ish z-score scaler fitted on the TRAIN split only (blueprint:
    # scalers must never be fit on validation/test or the full dataset).
    train_rows = train.feature_matrix[train.valid_indices]
    mean = train_rows.mean(axis=0)
    std = train_rows.std(axis=0)
    std[std < 1e-8] = 1.0
    for ds in (train, val, test):
        ds.feature_mean = mean.astype(np.float32)
        ds.feature_std = std.astype(np.float32)
        ds.full_frame_rows = len(df)

    return train, val, test


def build_model(n_features):
    return MarketStateTransformer(
        n_features=n_features,
        d_model=config.D_MODEL,
        n_layers=config.N_LAYERS,
        n_query_heads=config.N_QUERY_HEADS,
        n_kv_heads=config.N_KV_HEADS,
        d_ff=config.D_FF,
        max_seq_len=config.MAX_SEQ_LEN,
        rope_base=config.ROPE_BASE,
        dropout=config.DROPOUT,
        n_horizons=len(config.TARGET_HORIZONS),
        n_quantiles=config.N_QUANTILES,
    ).to(config.DEVICE)


def get_lr(step, total_steps):
    if step < config.WARMUP_STEPS:
        return config.LEARNING_RATE * step / max(1, config.WARMUP_STEPS)
    progress = (step - config.WARMUP_STEPS) / max(
        1, total_steps - config.WARMUP_STEPS
    )
    return config.LEARNING_RATE * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def autocast_ctx():
    """bf16 autocast on CUDA: enables flash attention and halves activation
    memory. bf16 needs no GradScaler (same exponent range as fp32)."""
    if config.DEVICE.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def compute_loss(outputs, batch):
    target_return = batch["target_return"].to(config.DEVICE) * config.RETURN_SCALE
    target_direction = batch["target_direction"].to(config.DEVICE)
    target_vol = batch["target_volatility"].to(config.DEVICE) * config.VOLATILITY_SCALE

    return_loss = F.mse_loss(outputs["return_pred"], target_return)
    direction_loss = F.cross_entropy(
        outputs["direction_logits"].reshape(-1, 3), target_direction.reshape(-1)
    )
    vol_loss = F.mse_loss(outputs["volatility_pred"], target_vol)

    # Pinball loss for the return-distribution head (primary metric per
    # the A/B blueprint section 12).
    q_pred = outputs["quantile_pred"]  # (B, H, Q), bp units
    q_y = target_return.unsqueeze(-1)  # (B, H, 1)
    tau = torch.tensor(config.QUANTILE_LEVELS, device=config.DEVICE,
                       dtype=q_pred.dtype).view(1, 1, -1)
    err = q_y - q_pred
    quantile_loss = torch.maximum(tau * err, (tau - 1.0) * err).mean()

    total = (
        config.LAMBDA_RETURN * return_loss
        + config.LAMBDA_DIRECTION * direction_loss
        + config.LAMBDA_VOLATILITY * vol_loss
        + config.LAMBDA_QUANTILE * quantile_loss
    )
    return total, return_loss, direction_loss, vol_loss, quantile_loss


@torch.no_grad()
def evaluate(model, dataloader):
    model.eval()
    totals = torch.zeros(5, device=config.DEVICE)
    count = 0
    correct = 0
    direction_total = 0
    for batch in dataloader:
        features = batch["features"].to(config.DEVICE)
        with autocast_ctx():
            outputs = model(features)
            total, r, d, v, q = compute_loss(outputs, batch)
        totals += torch.stack([total, r, d, v, q]) * features.size(0)
        count += features.size(0)
        preds = outputs["direction_logits"].argmax(-1)
        correct += (preds == batch["target_direction"].to(config.DEVICE)).sum().item()
        direction_total += preds.numel()
    return (totals / count).cpu().numpy(), correct / max(1, direction_total)


def train_epoch(model, dataloader, optimizer, step, total_steps):
    model.train()
    totals = torch.zeros(5, device=config.DEVICE)
    count = 0
    for batch in tqdm(dataloader, desc="Training"):
        features = batch["features"].to(config.DEVICE)
        step[0] += 1
        lr = get_lr(step[0], total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx():
            outputs = model(features)
            total, r, d, v, q = compute_loss(outputs, batch)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()

        totals += torch.stack([total, r, d, v, q]).detach() * features.size(0)
        count += features.size(0)
    return (totals / count).cpu().numpy()


def main():
    seed = config.SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"Using device: {config.DEVICE}")

    train_dataset, val_dataset, test_dataset = build_datasets()
    print(
        f"Samples: train={len(train_dataset)}, val={len(val_dataset)}, "
        f"test={len(test_dataset)}"
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
    )

    model = build_model(train_dataset.feature_matrix.shape[1])
    print(f"Parameters: {model.get_num_params():,} ({model.get_num_params()/1e6:.2f}M)")

    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=config.WEIGHT_DECAY,
    )

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    best_path = os.path.join(config.CHECKPOINT_DIR, "best.pt")
    latest_path = os.path.join(config.CHECKPOINT_DIR, "latest.pt")

    start_epoch = 1
    best_val_loss = float("inf")
    step = [0]
    early_stopped = False
    # weights_only=False is safe here: these are self-generated checkpoints.
    # (weights_only=True rejects the numpy scalar metrics we save.)
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        best_val_loss = ckpt.get("val_loss", float("inf"))
    if os.path.exists(latest_path):
        print(f"Auto-resuming from {latest_path}")
        ckpt = torch.load(latest_path, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        step[0] = ckpt.get("step", 0)
        early_stopped = bool(ckpt.get("early_stopped", False))
        if ckpt.get("train_loader_generator_state") is not None:
            generator.set_state(ckpt["train_loader_generator_state"].cpu())
        print(f"Resuming at epoch {start_epoch}, best val loss {best_val_loss:.4f}")
    else:
        print("Starting BTC training from scratch")

    training_done = start_epoch > config.NUM_EPOCHS or early_stopped
    if training_done:
        print("Training already complete for the configured epoch count.")

    total_steps = len(train_loader) * config.NUM_EPOCHS
    patience = config.EARLY_STOP_PATIENCE
    epochs_without_improvement = 0

    safe_notify(
        f"BTC training started/resumed at epoch {start_epoch}/{config.NUM_EPOCHS}; "
        f"device {config.DEVICE}."
    )

    epoch_range = (
        range(start_epoch, config.NUM_EPOCHS + 1)
        if not training_done else range(0)
    )
    for epoch in epoch_range:
        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        epoch_started = time.time()

        train_losses = train_epoch(model, train_loader, optimizer, step, total_steps)
        (val_total, val_r, val_d, val_v, val_q), val_acc = evaluate(model, val_loader)

        print(
            f"Train loss {train_losses[0]:.4f} | Val loss {val_total:.4f} "
            f"(return {val_r:.4f}, dir {val_d:.4f}, vol {val_v:.4f}, "
            f"quantile {val_q:.4f}) | Val direction acc {val_acc:.3f}"
        )

        improved = val_total < best_val_loss
        if improved:
            best_val_loss = val_total
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "step": step[0],
                    "model_state_dict": model.state_dict(),
                    "val_loss": float(val_total),
                    "val_direction_acc": float(val_acc),
                    "config": {
                        "d_model": config.D_MODEL,
                        "n_layers": config.N_LAYERS,
                        "n_query_heads": config.N_QUERY_HEADS,
                        "n_kv_heads": config.N_KV_HEADS,
                        "d_ff": config.D_FF,
                        "max_seq_len": config.MAX_SEQ_LEN,
                        "n_features": train_dataset.feature_matrix.shape[1],
                        "n_horizons": len(config.TARGET_HORIZONS),
                        "n_quantiles": config.N_QUANTILES,
                        "lookback": config.LOOKBACK,
                        "target_horizons": config.TARGET_HORIZONS,
                        "oscillation_mode": config.OSCILLATION_MODE,
                        "osc_scales": list(config.OSC_SCALES),
                        "mtf_timeframes": list(config.MTF_TIMEFRAMES),
                        "regime_state": config.REGIME_STATE,
                        "data_rows": int(train_dataset.full_frame_rows),
                    },
                    "feature_mean": train_dataset.feature_mean,
                    "feature_std": train_dataset.feature_std,
                },
                best_path,
            )
            print("Saved new best checkpoint.")
        else:
            epochs_without_improvement += 1

        torch.save(
            {
                "epoch": epoch,
                "step": step[0],
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": float(val_total),
                "early_stopped": bool(
                    patience and epochs_without_improvement >= patience
                ),
                "seed": seed,
                "config": {
                    "d_model": config.D_MODEL,
                    "n_layers": config.N_LAYERS,
                    "n_query_heads": config.N_QUERY_HEADS,
                    "n_kv_heads": config.N_KV_HEADS,
                    "d_ff": config.D_FF,
                    "max_seq_len": config.MAX_SEQ_LEN,
                    "n_features": train_dataset.feature_matrix.shape[1],
                    "n_horizons": len(config.TARGET_HORIZONS),
                    "n_quantiles": config.N_QUANTILES,
                    "lookback": config.LOOKBACK,
                    "target_horizons": config.TARGET_HORIZONS,
                    "oscillation_mode": config.OSCILLATION_MODE,
                    "osc_scales": list(config.OSC_SCALES),
                    "mtf_timeframes": list(config.MTF_TIMEFRAMES),
                    "regime_state": config.REGIME_STATE,
                    "data_rows": int(train_dataset.full_frame_rows),
                },
                "feature_mean": train_dataset.feature_mean,
                "feature_std": train_dataset.feature_std,
                "train_loader_generator_state": generator.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
            },
            latest_path,
        )
        safe_notify(
            f"BTC training epoch {epoch}/{config.NUM_EPOCHS} done; "
            f"val loss {val_total:.4f}, direction acc {val_acc:.3f}, "
            f"{(time.time() - epoch_started) / 60:.1f} min."
        )

        if patience and epochs_without_improvement >= patience:
            print(f"Early stopping after {patience} epochs without improvement.")
            break

    # Final held-out test evaluation on the best checkpoint.
    ckpt = torch.load(best_path, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    (test_total, test_r, test_d, test_v, test_q), test_acc = evaluate(model, test_loader)
    print(
        f"\nTEST: loss {test_total:.4f} (return {test_r:.4f}, dir {test_d:.4f}, "
        f"vol {test_v:.4f}, quantile {test_q:.4f}) | direction acc {test_acc:.3f} "
        f"(best epoch {ckpt['epoch']})"
    )
    safe_notify(
        f"BTC training finished. Test loss {test_total:.4f}, "
        f"direction acc {test_acc:.3f}."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        safe_notify("BTC training interrupted; latest checkpoint will resume.")
        raise
    except Exception as exc:
        safe_notify(f"BTC training failed: {type(exc).__name__}: {str(exc)[:1200]}")
        raise
