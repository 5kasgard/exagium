"""Time-series anomaly window generator: fixed seeds, no download."""
import numpy as np


def generate(seed, n, length=64, rate=0.1, scale=2.0):
    """Return (X, y): n windows, each a noisy sinusoid; y marks injected anomalies.

    Each row is a sinusoid with period, phase and amplitude drawn per row.
    y = 1 for round(rate*n) rows (chosen by the same rng), each given one
    anomaly at a random position: a spike (+-4 sd x scale), a level shift (+3 sd x scale,
    rest of window) or a frequency change (rest of window, double period).
    scale=2 since K202 (experiment anomaly_scale, run 50122469876: H1, the smallest (0,64) scale that clears
    majority is s=2); scale=1 reproduces the K192 windows. The scale draws no random numbers, so labels and
    positions are the same at every scale.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    period = rng.uniform(8.0, 24.0, size=n)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
    amp = rng.uniform(0.5, 2.0, size=n)
    sd = 0.3
    X = amp[:, None] * np.sin(2.0 * np.pi * t[None, :] / period[:, None] + phase[:, None])
    X += rng.normal(scale=sd, size=X.shape)

    y = np.zeros(n, dtype=np.uint8)
    k = int(round(rate * n))
    if k:
        for i in rng.choice(n, size=k, replace=False):
            pos = int(rng.integers(0, length))
            kind = int(rng.integers(0, 3))
            if kind == 0:
                X[i, pos] += rng.choice([-1.0, 1.0]) * 4.0 * sd * scale
            elif kind == 1:
                X[i, pos:] += 3.0 * sd * scale
            else:
                tt = t[pos:]
                X[i, pos:] = (amp[i] * np.sin(2.0 * np.pi * tt / (2.0 * period[i]) + phase[i])
                              + rng.normal(scale=sd, size=tt.size))
            y[i] = 1

    X = np.clip(np.round((X + 4.0) / 8.0 * 255.0), 0, 255).astype(np.uint8)
    return X, y
