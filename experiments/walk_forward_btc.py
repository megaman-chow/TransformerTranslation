"""Walk-forward training for the BTC market-state Transformer.

Expanding-window folds per blueprint section 11: each fold's test segment
is strictly later than its train/validation segments, scalers are fit on
that fold's train split only, and every fold saves its own checkpoint +
metrics JSON for paired comparison.

    venv\\Scripts\\python.exe experiments\\walk_forward_btc.py
    venv\\Scripts\\python.exe experiments\\walk_forward_btc.py --folds 0 --epochs 2   # smoke

Set BTC_CONFIG first to pick the variant (default config_btc).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("BTC_CONFIG", "config_btc")

import train_btc  # binds config from BTC_CONFIG at import
from src.datasets.market_state_dataset import (
    MarketStateDataset,
    load_processed_frame,
)

config = train_btc.config

# (train_end, val_end, test_end) as fractions of the timeline.
# Expanding window: train grows each fold; val/test are the next 10% blocks.
DEFAULT_FOLDS = [
    (0.50, 0.60, 0.70),
    (0.60, 0.70, 0.80),
    (0.70, 0.80, 0.90),
    (0.80, 0.90, 1.00),
]


def build_fold_datasets(df, timestamps, fold):
    train_end = int(timestamps[int(len(timestamps) * fold[0])])
    val_end = int(timestamps[int(len(timestamps) * fold[1])])
    test_end = (
        int(timestamps[int(len(timestamps) * fold[2])])
        if fold[2] < 1.0 else None
    )
    common = dict(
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
    train = MarketStateDataset(split="train", train_end=train_end,
                              val_end=val_end, **common)
    val = MarketStateDataset(split="validation", train_end=train_end,
                            val_end=val_end, **common)
    test = MarketStateDataset(split="test", val_end=val_end,
                             test_end=test_end, **common)

    # Scalers fit on THIS fold's train split only (blueprint section 11).
    rows = train.feature_matrix[train.valid_indices]
    mean = rows.mean(axis=0)
    std = rows.std(axis=0)
    std[std < 1e-8] = 1.0
    for ds in (train, val, test):
        ds.feature_mean = mean.astype(np.float32)
        ds.feature_std = std.astype(np.float32)
    return train, val, test


def run_fold(fold_idx, fold, df, timestamps, epochs, out_dir):
    train, val, test = build_fold_datasets(df, timestamps, fold)
    print(f"\n=== Fold {fold_idx}: train={len(train)} val={len(val)} "
          f"test={len(test)} ===")

    device = config.DEVICE
    model = train_btc.build_model(train.feature_matrix.shape[1])
    opt = AdamW(model.parameters(), lr=config.LEARNING_RATE,
                betas=(0.9, 0.999), eps=1e-8,
                weight_decay=config.WEIGHT_DECAY)

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=shuffle,
                          num_workers=0,
                          pin_memory=device.type == "cuda")

    train_loader = loader(train, True)
    val_loader = loader(val, False)
    test_loader = loader(test, False)

    total_steps = len(train_loader) * epochs
    step = [0]
    best_val, best_state, patience_left = float("inf"), None, \
        config.EARLY_STOP_PATIENCE

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        losses = train_btc.train_epoch(model, train_loader, opt, step,
                                       total_steps)
        (vt, vr, vd, vv, vq), vacc = train_btc.evaluate(model, val_loader)
        print(f"  epoch {epoch}: train {losses[0]:.4f} val {vt:.4f} "
              f"dir_acc {vacc:.3f} quantile {vq:.4f} "
              f"({(time.time()-t0)/60:.1f} min)")
        if vt < best_val:
            best_val = vt
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_left = config.EARLY_STOP_PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("  early stop")
                break

    model.load_state_dict(best_state)
    (tt, tr_, td, tv, tq), tacc = train_btc.evaluate(model, test_loader)
    metrics = {
        "fold": fold_idx,
        "fractions": fold,
        "best_val_loss": float(best_val),
        "test_loss": float(tt),
        "test_return_mse": float(tr_),
        "test_direction_loss": float(td),
        "test_volatility_mse": float(tv),
        "test_quantile_loss": float(tq),
        "test_direction_acc": float(tacc),
        "train_samples": len(train), "val_samples": len(val),
        "test_samples": len(test),
    }
    print(f"  TEST: loss {tt:.4f} dir_acc {tacc:.3f}")

    fold_dir = Path(out_dir) / f"fold{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "config": {
            "d_model": config.D_MODEL, "n_layers": config.N_LAYERS,
            "n_query_heads": config.N_QUERY_HEADS,
            "n_kv_heads": config.N_KV_HEADS, "d_ff": config.D_FF,
            "max_seq_len": config.MAX_SEQ_LEN,
            "n_features": train.feature_matrix.shape[1],
            "n_horizons": len(config.TARGET_HORIZONS),
            "n_quantiles": config.N_QUANTILES,
            "lookback": config.LOOKBACK,
            "target_horizons": config.TARGET_HORIZONS,
            "oscillation_mode": config.OSCILLATION_MODE,
            "osc_scales": list(config.OSC_SCALES),
            "mtf_timeframes": list(config.MTF_TIMEFRAMES),
            "regime_state": config.REGIME_STATE,
        },
        "fold": metrics,
    }, fold_dir / "best.pt")
    with open(fold_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="all",
                    help="comma-separated fold indices or 'all'")
    ap.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    args = ap.parse_args()

    print(f"BTC_CONFIG={os.environ.get('BTC_CONFIG')}, device={config.DEVICE}")
    print("Loading processed frame...")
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

    if args.folds == "all":
        indices = range(len(DEFAULT_FOLDS))
    else:
        indices = [int(x) for x in args.folds.split(",")]

    out_dir = Path(config.CHECKPOINT_DIR) / "walk_forward"
    all_metrics = []
    for i in indices:
        m = run_fold(i, DEFAULT_FOLDS[i], df, timestamps,
                     args.epochs, out_dir)
        all_metrics.append(m)

    summary_path = out_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
