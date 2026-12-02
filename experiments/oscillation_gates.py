"""Detector qualification gates from the A/B blueprint (section 06).

Gate 2 (null): does the detector fire on surrogate data with no true
periodicity? Uses FFT phase randomization, which preserves the power
spectrum / autocorrelation structure but destroys phase coherence.

Gate 3 (causality): prefix-invariance test - appending future data must
not change any feature value at earlier times.

Run:
    venv\\Scripts\\python.exe experiments\\oscillation_gates.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.oscillation_state import OscillationStateFeatures

SCENARIOS = [
    ("ar1_vol", 0.92, True),    # AR(1) + volatility clustering
    ("ar1", 0.90, False),
]


def surrogate_phase_randomize(r, rng):
    """Preserve |FFT| (power spectrum), randomize phases -> surrogate."""
    n = len(r)
    spec = np.fft.rfft(r)
    phases = rng.uniform(0, 2 * np.pi, len(spec))
    phases[0] = 0.0  # keep DC fixed
    if n % 2 == 0:
        phases[-1] = 0.0  # Nyquist must stay real
    sur = np.fft.irfft(np.abs(spec) * np.exp(1j * phases), n=n)
    return sur - sur.mean()


def gen_null_returns(kind, n, rng):
    if kind == "ar1_vol":
        rho = 0.92
        e = rng.normal(0, 1.0, n)
        vol = np.ones(n)
        for s in range(0, n, 1500):
            vol[s:s + 1500] = rng.uniform(0.4, 2.5)
        e = e * vol
    else:
        rho = 0.90
        e = rng.normal(0, 1.0, n)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = rho * r[i - 1] + e[i]
    return r / r.std()


def detector_stats(r, engine):
    """Return per-scale (mean valid fraction, max snr) over the tail."""
    df = pd.DataFrame({"log_return_1": r, "close": np.cumsum(r) + 100.0})
    out = engine.compute(df)
    tail = slice(len(r) // 2, len(r) - engine.scales[-1])
    stats = {}
    for p in engine.scales:
        pre = f"osc_{p}m_"
        stats[p] = (
            float(np.nanmean(out[f"{pre}valid"].iloc[tail])),
            float(np.nanmax(out[f"{pre}snr"].iloc[tail])),
        )
    return stats


def run_null_gate(n=60000, n_surrogates=12, seed=7):
    rng = np.random.default_rng(seed)
    engine = OscillationStateFeatures(scales=(15, 30, 60, 120, 240),
                                    snr_threshold=2.5)
    print("== NULL GATE: phase-randomized surrogates ==")
    for name, rho, vol in SCENARIOS:
        base = gen_null_returns(name, n, rng)
        all_valid = []
        all_maxsnr = []
        for k in range(n_surrogates):
            sur = surrogate_phase_randomize(base, rng)
            stats = detector_stats(sur, engine)
            vf = np.mean([v for v, _ in stats.values()])
            ms = max(s for _, s in stats.values())
            all_valid.append(vf)
            all_maxsnr.append(ms)
        print(f"{name}: valid_frac mean={np.mean(all_valid):.3f} "
              f"max={np.max(all_valid):.3f} | max_snr mean={np.mean(all_maxsnr):.2f} "
              f"worst={np.max(all_maxsnr):.2f} (threshold 2.5)")


def run_prefix_invariance(n=20000, cut=14000):
    """Features at rows <= cut must be identical with/without future data."""
    rng = np.random.default_rng(3)
    t = np.arange(n)
    r = (0.01 * np.sin(2 * np.pi * t / 60 + 0.7)
         + rng.normal(0, 0.002, n))
    engine = OscillationStateFeatures(scales=(15, 30, 60, 120, 240))
    full = engine.compute(pd.DataFrame({"log_return_1": r,
                                        "close": np.cumsum(r) + 100}))
    part = engine.compute(pd.DataFrame({"log_return_1": r[:cut],
                                        "close": np.cumsum(r[:cut]) + 100}))
    worst = 0.0
    for col in full.columns:
        if not col.startswith("osc_"):
            continue
        d = np.max(np.abs(full[col].iloc[:cut].to_numpy()
                          - part[col].to_numpy()))
        worst = max(worst, d)
    print(f"== PREFIX INVARIANCE == max abs diff over {cut} rows: {worst:.3e}")
    print("  PASS" if worst == 0.0 else "  FAIL (non-causal component found)")


if __name__ == "__main__":
    run_prefix_invariance()
    run_null_gate()
