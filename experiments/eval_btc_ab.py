"""Paired A/B evaluation for the BTC market-state Transformers.

Runs Model A (checkpoints_btc) and Model B (checkpoints_btc_b) on the
SAME held-out test timestamps, then reports per-metric paired
differences with block-bootstrap confidence intervals (blueprint
sections 11-12). Also prints trivial baselines (M0) for scale.

    venv\\Scripts\\python.exe experiments\\eval_btc_ab.py [--device cpu]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config_btc as config_a
import config_btc_b as config_b
from src.datasets.market_state_dataset import (
    MarketStateDataset,
    load_processed_frame,
)
from src.models.causal_transformer import MarketStateTransformer

DEFAULT_CKPT_A = "checkpoints_btc/best.pt"
DEFAULT_CKPT_B = "checkpoints_btc_b/best.pt"


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    c = ckpt["config"]
    model = MarketStateTransformer(
        n_features=c["n_features"],
        d_model=c["d_model"],
        n_layers=c["n_layers"],
        n_query_heads=c["n_query_heads"],
        n_kv_heads=c["n_kv_heads"],
        d_ff=c["d_ff"],
        max_seq_len=c["max_seq_len"],
        n_horizons=c["n_horizons"],
        n_quantiles=c.get("n_quantiles", 5),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model, dataset, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    rets, logits, vols, quants, ts = [], [], [], [], []
    for batch in loader:
        x = batch["features"].to(device)
        out = model(x)
        rets.append(out["return_pred"].cpu())
        logits.append(out["direction_logits"].cpu())
        vols.append(out["volatility_pred"].cpu())
        quants.append(out["quantile_pred"].cpu())
        ts.append(batch["timestamp"])
    return (torch.cat(rets).numpy(), torch.cat(logits).numpy(),
            torch.cat(vols).numpy(), torch.cat(quants).numpy(),
            torch.cat(ts).numpy())


def per_sample_losses(ret_pred, dir_logits, vol_pred, quant_pred, ds):
    """Return dict of per-sample loss arrays, one entry per horizon."""
    vi = ds.valid_indices
    y_ret = ds.target_return[vi]      # (N, H) raw log returns
    y_dir = ds.target_direction[vi]   # (N, H)
    y_vol = ds.target_volatility[vi]  # (N, H)
    n, h = y_ret.shape

    ret_pred_bp = ret_pred * config_a.RETURN_SCALE
    y_ret_bp = y_ret * config_a.RETURN_SCALE
    vol_pred_sc = vol_pred * config_a.VOLATILITY_SCALE
    y_vol_sc = y_vol * config_a.VOLATILITY_SCALE

    probs = F.softmax(torch.from_numpy(dir_logits), dim=-1).numpy()
    eps = 1e-9
    onehot = np.eye(3)[y_dir]  # (N, H, 3)

    q_pred_bp = quant_pred * config_a.RETURN_SCALE      # (N, H, Q)
    taus = np.asarray(config_a.QUANTILE_LEVELS)         # (Q,)

    losses = {"ret_se": {}, "dir_logloss": {}, "dir_brier": {},
              "dir_acc": {}, "vol_se": {}, "ret_pinball": {}}
    for k, hz in enumerate(config_a.TARGET_HORIZONS):
        losses["ret_se"][hz] = (ret_pred_bp[:, k] - y_ret_bp[:, k]) ** 2
        losses["vol_se"][hz] = (vol_pred_sc[:, k] - y_vol_sc[:, k]) ** 2
        losses["dir_logloss"][hz] = -np.log(probs[:, k, :][
            np.arange(n), y_dir[:, k]] + eps)
        losses["dir_brier"][hz] = ((probs[:, k, :] - onehot[:, k, :]) ** 2).sum(-1)
        losses["dir_acc"][hz] = (dir_logits[:, k, :].argmax(-1)
                                 == y_dir[:, k]).astype(float)
        # Pinball loss averaged over quantiles = primary metric (bp units).
        err = y_ret_bp[:, k][:, None] - q_pred_bp[:, k, :]
        pinball = np.maximum(taus * err, (taus - 1.0) * err)
        losses["ret_pinball"][hz] = pinball.mean(axis=1)
    return losses, (y_ret, y_dir, y_vol)


def block_bootstrap_ci(diff, block=240, n_boot=2000, seed=0):
    """Moving-block bootstrap CI for the mean of a paired diff series."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    n_blocks = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        means[b] = diff[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(x):
    return f"{x:,.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=config_a.DEVICE.type)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--block", type=int, default=240,
                    help="bootstrap block length in rows (~4h at 1m)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--ckpt-a", default=DEFAULT_CKPT_A)
    ap.add_argument("--ckpt-b", default=DEFAULT_CKPT_B)
    ap.add_argument("--mode-a", default="none",
                    help="oscillation_mode used to build dataset A")
    ap.add_argument("--mode-b", default="real",
                    help="oscillation_mode used to build dataset B")
    ap.add_argument("--surrogate-frame", action="store_true",
                    help="derive oscillation columns from phase-randomized "
                         "returns (required when evaluating N2/surrogate)")
    args = ap.parse_args()
    device = torch.device(args.device)

    print("Loading processed frame (features + oscillation)...")
    df, _ = load_processed_frame(
        config_a.DB_PATH,
        lookback=config_a.LOOKBACK,
        target_horizons=config_a.TARGET_HORIZONS,
        include_oscillation=True,
        osc_scales=config_a.OSC_SCALES,
        osc_surrogate=args.surrogate_frame,
        mtf_timeframes=config_a.MTF_TIMEFRAMES,
        regime_state=config_a.REGIME_STATE,
    )
    timestamps = df["timestamp"].to_numpy()
    n_rows = len(timestamps)
    train_end = int(timestamps[int(n_rows * config_a.TRAIN_FRAC)])
    val_end = int(timestamps[int(n_rows * (config_a.TRAIN_FRAC + config_a.VAL_FRAC))])

    common = dict(
        db_path=config_a.DB_PATH,
        lookback=config_a.LOOKBACK,
        target_horizons=config_a.TARGET_HORIZONS,
        purge_embargo=config_a.PURGE_EMBARGO,
        dataframe=df,
        osc_scales=config_a.OSC_SCALES,
        mtf_timeframes=config_a.MTF_TIMEFRAMES,
        regime_state=config_a.REGIME_STATE,
    )
    ds_a = MarketStateDataset(split="test", val_end=val_end,
                             oscillation_mode=args.mode_a, **common)
    ds_b = MarketStateDataset(split="test", val_end=val_end,
                             oscillation_mode=args.mode_b, **common)
    assert len(ds_a) == len(ds_b)
    assert np.array_equal(ds_a.timestamps[ds_a.valid_indices],
                          ds_b.timestamps[ds_b.valid_indices])
    print(f"Paired test samples: {len(ds_a)}")

    # Attach each model's own train-fitted scalers (from its checkpoint).
    for ds, ckpt_path in ((ds_a, args.ckpt_a), (ds_b, args.ckpt_b)):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ds.feature_mean = ck["feature_mean"]
        ds.feature_std = ck["feature_std"]

    print("Loading checkpoints...")
    model_a, ck_a = load_model(args.ckpt_a, device)
    model_b, ck_b = load_model(args.ckpt_b, device)
    print(f"A: epoch {ck_a['epoch']}, val_loss {ck_a['val_loss']:.4f} | "
          f"B: epoch {ck_b['epoch']}, val_loss {ck_b['val_loss']:.4f}")

    print("Running inference...")
    pred_a = predict(model_a, ds_a, device, args.batch_size)
    pred_b = predict(model_b, ds_b, device, args.batch_size)

    # Sanity: predictions must align on timestamps.
    assert np.array_equal(pred_a[4], pred_b[4])

    la, (y_ret, y_dir, y_vol) = per_sample_losses(*pred_a[:4], ds_a)
    lb, _ = per_sample_losses(*pred_b[:4], ds_b)

    # --- Trivial baselines (M0) -------------------------------------
    print("\n== Baselines (test set) ==")
    lr_idx = ds_a.feature_cols.index("log_return_1")
    last_ret = ds_a.feature_matrix[ds_a.valid_indices, lr_idx]
    for k, hz in enumerate(config_a.TARGET_HORIZONS):
        y = y_ret[:, k] * config_a.RETURN_SCALE
        zero_mse = np.mean(y ** 2)
        # Persistence: next H minutes ~= H x last 1m log return.
        pers = hz * last_ret * config_a.RETURN_SCALE
        pers_mse = np.mean((pers - y) ** 2)
        thr = 1e-4
        pred_cls = np.where(pers / config_a.RETURN_SCALE > thr, 2,
                    np.where(pers / config_a.RETURN_SCALE < -thr, 0, 1))
        pers_acc = np.mean(pred_cls == y_dir[:, k])
        print(f"  h={hz}m  zero MSE {zero_mse:,.1f} bp^2 | "
              f"persistence MSE {pers_mse:,.1f} bp^2, dir acc {pers_acc:.3f}")

    # --- Per-horizon metrics + paired bootstrap ----------------------
    print("\n== Paired comparison (B - A; negative = B better for losses) ==")
    header = (f"{'metric':<22}{'horizon':>7}  {'A mean':>12}  {'B mean':>12}"
              f"  {'delta':>10}  {'95% CI':>22}")
    print(header)
    rows = []
    for hz in config_a.TARGET_HORIZONS:
        for metric, sign in (("ret_pinball", -1), ("ret_se", -1),
                             ("vol_se", -1), ("dir_logloss", -1),
                             ("dir_brier", -1), ("dir_acc", +1)):
            a = la[metric][hz]
            b = lb[metric][hz]
            diff = (b - a) * sign  # positive delta = B better
            lo, hi = block_bootstrap_ci(diff, block=args.block,
                                        n_boot=args.n_boot)
            a_mean, b_mean = a.mean(), b.mean()
            # For accuracy report raw means; for losses report means too.
            rows.append((metric, hz, a_mean, b_mean, diff.mean(), lo, hi))
            print(f"{metric:<22}{hz:>6}m  {a_mean:>12.4f}  {b_mean:>12.4f}"
                  f"  {diff.mean():>+10.4f}  [{lo:+.4f}, {hi:+.4f}]")

    # Oscillation validity coverage (descriptive, blueprint section 11).
    osc_cols = [c for c in ds_b.feature_cols if c.startswith("osc_")]
    if osc_cols:
        idx = [ds_b.feature_cols.index(c) for c in osc_cols
               if c.endswith("_valid")]
        block = ds_b.feature_matrix[:, idx]
        frac = float(np.mean(block != 0))
        print(f"\nosc_*_valid nonzero fraction (all rows): {frac:.3f}")

    print("\nNote: deltas are per-sample loss differences; CIs are "
          "moving-block bootstrap (block=%d rows)." % args.block)


if __name__ == "__main__":
    main()
