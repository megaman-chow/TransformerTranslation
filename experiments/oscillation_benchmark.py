"""Synthetic benchmark for the causal oscillation detector.

Generates signals with known ground truth and reports recovery of
period, amplitude, phase and the validity gate. Run:

    venv\\Scripts\\python.exe experiments\\oscillation_benchmark.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.oscillation_state import OscillationStateFeatures


def make_returns(kind, n=20000, period=60.0, amp=0.01, snr_db=10.0,
                 seed=0, freq_drift=0.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    sigma = amp / (10 ** (snr_db / 20))
    noise = rng.normal(0, sigma, n)
    if kind == "sinusoid":
        phase = 2 * np.pi * t / period + 0.7
        sig = amp * np.sin(phase)
    elif kind == "chirp":
        # Instantaneous period drifts from period*0.7 to period*1.3
        frac = t / max(1, n - 1)
        inst_period = period * (0.7 + 0.6 * frac)
        phase = 2 * np.pi * np.cumsum(1.0 / inst_period)
        sig = amp * np.sin(phase + 0.7)
    elif kind == "am":
        phase = 2 * np.pi * t / period + 0.7
        env = amp * (0.5 + 0.5 * np.sin(2 * np.pi * t / (4 * period)))
        sig = env * np.sin(phase)
    elif kind == "intermittent":
        phase = 2 * np.pi * t / period + 0.7
        gate = ((t // (3 * period)) % 2 == 0).astype(float)
        sig = amp * gate * np.sin(phase)
    elif kind == "trend_jumps":
        # No periodic component: drift + jumps + vol clustering.
        sig = np.zeros(n)
        sig[5000:8000] += 0.002
        sig[12000:12500] -= 0.003
        vol = np.ones(n)
        for start in range(0, n, 2000):
            vol[start:start + 2000] = rng.uniform(0.5, 3.0)
        sig = sig + noise * vol
        return sig, None
    elif kind == "red_noise_bg":
        # Sinusoid buried in AR(1) colored noise (market-like background).
        phase = 2 * np.pi * t / period + 0.7
        sig = amp * np.sin(phase)
        ar = np.zeros(n)
        e = rng.normal(0, sigma, n)
        rho = 0.9
        for i in range(1, n):
            ar[i] = rho * ar[i - 1] + e[i]
        # Scale AR noise to comparable power.
        ar *= sigma / max(1e-12, ar.std())
        return sig + ar, (period, 0.7)
    elif kind == "multi_freq":
        # Two close sinusoids: tests scale separation / beating.
        p2 = period * 1.25
        phase = 2 * np.pi * t / period + 0.7
        sig = amp * np.sin(phase) + 0.6 * amp * np.sin(2 * np.pi * t / p2 + 1.9)
        return sig + noise, (period, 0.7)
    elif kind == "gaps":
        # Sinusoid with missing stretches (exchange downtime).
        phase = 2 * np.pi * t / period + 0.7
        sig = amp * np.sin(phase) + noise
        for start in range(3000, n, 7000):
            sig[start:start + 900] = np.nan
        return sig, (period, 0.7)
    else:
        raise ValueError(kind)
    return sig + noise, (period, 0.7)


def evaluate_case(kind, **kwargs):
    r, truth = make_returns(kind, **kwargs)
    df = pd.DataFrame({"log_return_1": r, "close": np.cumsum(r) + 100.0})
    engine = OscillationStateFeatures(scales=(15, 30, 60, 120, 240),
                                    snr_threshold=2.5)
    out = engine.compute(df)
    period = kwargs.get("period", 60.0)
    # Pick the scale nearest the true period.
    scale = min(engine.scales, key=lambda p: abs(np.log(p / period)))
    pre = f"osc_{scale}m_"
    tail = slice(len(r) // 2, len(r) - engine.scales[-1])
    amp_hat = np.nanmedian(out[f"{pre}amp"].iloc[tail])
    snr_hat = np.nanmedian(out[f"{pre}snr"].iloc[tail])
    valid_frac = np.nanmean(out[f"{pre}valid"].iloc[tail])
    period_hat = np.nanmedian(out[f"{pre}period"].iloc[tail])
    phase_err = np.nan
    if truth is not None:
        # Reconstruct component phase at tail midpoint and compare.
        p_true, phi0 = truth
        t_mid = (len(r) // 2 + len(r) - engine.scales[-1]) // 2
        phi_true = (2 * np.pi * t_mid / p_true + phi0) % (2 * np.pi)
        phi_hat = np.arctan2(
            out[f"{pre}phase_sin"].iloc[t_mid], out[f"{pre}phase_cos"].iloc[t_mid]
        ) % (2 * np.pi)
        d = abs(phi_hat - phi_true) % (2 * np.pi)
        phase_err = min(d, 2 * np.pi - d)
    return dict(amp_true=kwargs.get("amp"), amp_hat=amp_hat, snr=snr_hat,
                valid=valid_frac, period_hat=period_hat,
                period_true=period, phase_err=phase_err)


def main():
    cases = [
        ("sinusoid snr=20dB", dict(kind="sinusoid", snr_db=20)),
        ("sinusoid snr=10dB", dict(kind="sinusoid", snr_db=10)),
        ("sinusoid snr=5dB", dict(kind="sinusoid", snr_db=5)),
        ("sinusoid snr=0dB", dict(kind="sinusoid", snr_db=0)),
        ("chirp", dict(kind="chirp", snr_db=15)),
        ("am", dict(kind="am", snr_db=15)),
        ("intermittent", dict(kind="intermittent", snr_db=15)),
        ("trend_jumps (no periodic)", dict(kind="trend_jumps", snr_db=10)),
        ("red_noise_bg snr=10dB", dict(kind="red_noise_bg", snr_db=10)),
        ("multi_freq", dict(kind="multi_freq", snr_db=15)),
        ("gaps", dict(kind="gaps", snr_db=15)),
    ]
    for name, kw in cases:
        res = evaluate_case(**kw)
        print(f"\n== {name} ==")
        for k, v in res.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
