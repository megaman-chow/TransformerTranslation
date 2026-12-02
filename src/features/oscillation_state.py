"""
Causal oscillation-state feature engine (Model B inputs).

For each candidate period (in 1-minute rows), estimates a local
sinusoidal component via complex demodulation followed by a causal
exponential moving average. Everything is trailing-only: every value at
row t uses rows <= t.

Per scale p we emit:
    osc_{p}m_amp        component amplitude in return units (2*|Z|)
    osc_{p}m_phase_sin  sin of component phase
    osc_{p}m_phase_cos  cos of component phase
    osc_{p}m_phase_vel  smoothed instantaneous angular frequency (rad/row)
    osc_{p}m_period     estimated period in rows, clipped to sane range
    osc_{p}m_snr        coherent-phasor SNR: |EMA(Z)| / (1.05*env - |EMA(Z)|),
                        self-normalizing so coloured noise cannot fake a peak
    osc_{p}m_valid      1 when warm-up passed and SNR exceeds threshold

Reference: docs/BTC_Market_State_AB_Comparison_Blueprint.txt section 05.
"""

import numpy as np
import pandas as pd

# (stat name, column suffix) in emission order
OSC_STATS = ("amp", "phase_sin", "phase_cos", "phase_vel", "period", "snr", "valid")


def get_oscillation_columns(scales):
    return [f"osc_{p}m_{s}" for p in scales for s in OSC_STATS]


def _causal_ema(x, alpha):
    """Exact causal exponential moving average: y[t] = a*x[t] + (1-a)*y[t-1]."""
    y = np.empty_like(x)
    acc = x.dtype.type(0) if hasattr(x.dtype, "type") else 0
    b = 1.0 - alpha
    for i in range(len(x)):
        acc = alpha * x[i] + b * acc
        y[i] = acc
    return y


class OscillationStateFeatures:
    """Compute causal per-scale oscillation state features."""

    def __init__(
        self,
        scales=(15, 30, 60, 120, 240),
        snr_threshold=2.5,
        noise_window=512,
        warmup_mult=2.0,
        surrogate=False,
        surrogate_seed=1234,
    ):
        self.scales = tuple(scales)
        self.snr_threshold = snr_threshold
        self.noise_window = noise_window
        self.warmup_mult = warmup_mult
        # N2 null control: derive oscillation features from a
        # phase-randomized surrogate of the returns (spectrum preserved,
        # phase coherence destroyed). Intentionally non-causal — it is a
        # control, never a deployed feature.
        self.surrogate = surrogate
        self.surrogate_seed = surrogate_seed

    @staticmethod
    def _phase_randomize(r, seed):
        rng = np.random.default_rng(seed)
        spec = np.fft.rfft(r)
        phases = rng.uniform(0, 2 * np.pi, len(spec))
        phases[0] = 0.0
        if len(r) % 2 == 0:
            phases[-1] = 0.0
        sur = np.fft.irfft(np.abs(spec) * np.exp(1j * phases), n=len(r))
        return sur - sur.mean()

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add oscillation columns to a DataFrame with a 'close' column."""
        df = df.copy()
        if "log_return_1" in df.columns:
            r = df["log_return_1"].to_numpy(dtype=np.float64)
        else:
            close = df["close"].to_numpy(dtype=np.float64)
            r = np.log(close[1:] / close[:-1])
            r = np.concatenate([[0.0], r])
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        if self.surrogate:
            r = self._phase_randomize(r, self.surrogate_seed)

        abs_r = np.abs(r)
        n = len(r)
        t = np.arange(n, dtype=np.float64)

        for p in self.scales:
            cols = self._estimate_scale(r, abs_r, t, p, n)
            for suffix, values in cols.items():
                df[f"osc_{p}m_{suffix}"] = values
        return df

    def _estimate_scale(self, r, abs_r, t, period, n):
        omega = 2.0 * np.pi / period
        # Demodulate: shift the candidate band to DC, then causal-lowpass.
        z = r * np.exp(-1j * omega * t)
        # EMA time constant ~ period/4, clamped for stability.
        alpha = float(np.clip(4.0 / period, 0.02, 0.5))
        Z = _causal_ema(z, alpha)
        # Mean demodulated magnitude: |z_t| == |r_t|, so one real EMA gives
        # the local envelope floor for this scale's bandwidth.
        env = _causal_ema(abs_r, alpha)
        # Re-modulate to recover the component's analytic-ish signal.
        S = Z * np.exp(1j * omega * t)

        amp = 2.0 * np.abs(S)
        phase = np.angle(S)
        phase_unwrapped = np.unwrap(phase)
        dphase = np.diff(phase_unwrapped, prepend=phase_unwrapped[0])
        # Instantaneous angular frequency, lightly smoothed.
        alpha_f = float(np.clip(8.0 / period, 0.03, 0.4))
        inst_freq = _causal_ema(dphase, alpha_f)

        # Self-normalized SNR: |EMA(Z)| is the coherent (phase-locked)
        # phasor magnitude; env tracks the total demodulated power including
        # noise. For pure noise the phasor cancels (A << env); for a stable
        # sinusoid A approaches env, so snr = A / (1.05*env - A) stays
        # bounded and needs no assumed noise colour.
        coherent = np.abs(Z)
        floor = 1.05 * env - coherent + 1e-12
        snr = coherent / floor

        warmup = int(self.warmup_mult * period)
        valid = ((snr > self.snr_threshold) & (np.arange(n) >= warmup)).astype(np.float64)

        inst_period = 2.0 * np.pi / np.clip(inst_freq, 1e-3, np.pi)
        inst_period = np.clip(inst_period, 1.0, 4096.0)

        return {
            "amp": amp,
            "phase_sin": np.sin(phase),
            "phase_cos": np.cos(phase),
            "phase_vel": inst_freq,
            "period": inst_period,
            "snr": snr,
            "valid": valid,
        }

    def neutral_columns(self, n_rows):
        """Neutral (all-zero) oscillation columns for Model A slot-matching."""
        return {
            f"osc_{p}m_{s}": np.zeros(n_rows, dtype=np.float64)
            for p in self.scales
            for s in OSC_STATS
        }
