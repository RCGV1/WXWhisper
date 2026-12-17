import numpy as np
from scipy.signal import butter, sosfilt


def degrade(x, seed):
    r = np.random.default_rng(seed)
    t = np.arange(len(x)) / 16000
    x = x / (x.std() + 1e-6) * 0.13
    x *= 1 - r.uniform(0.2, 0.65) * np.sin(np.pi * r.uniform(0.3, 2) * t) ** 2
    for _ in range(1 + len(x) // 130000):
        i = int(r.integers(len(x)))
        x[i : i + int(r.integers(250, 1700))] *= 0.03
    x = np.clip(x, -0.24, 0.24)
    n = r.standard_normal(len(x))
    n = sosfilt(
        butter(3, [200, 3700], fs=16000, btype="bandpass", output="sos"),
        np.diff(n, prepend=0) + n * 0.35,
    )
    x += n / (n.std() + 1e-6) * x.std() * 10 ** (-r.uniform(7, 17) / 20)
    i = int(r.integers(len(x)))
    x[i : i + 600] += n[i : i + 600] * 0.12
    x += r.uniform(0.001, 0.009) * np.sin(
        2 * np.pi * r.choice([60, 120, 180, 1000]) * t
    )
    return np.clip(x, -1, 1).astype("f")
