from typing import Tuple

import numpy as np
from numpy.fft import rfft


def rolling_stats(windowed: np.ndarray) -> np.ndarray:
    # windowed: (num, win, ch)
    mean = np.mean(windowed, axis=1, keepdims=True)
    std = np.std(windowed, axis=1, keepdims=True)
    return np.concatenate([mean, std], axis=1)


def deltas(windowed: np.ndarray) -> np.ndarray:
    d = np.diff(windowed, axis=1)
    pad = np.zeros((d.shape[0], 1, d.shape[2]), dtype=d.dtype)
    d = np.concatenate([pad, d], axis=1)
    return d


def fft_power_bands(windowed: np.ndarray, sample_rate_hz: float, bands: Tuple[Tuple[float, float], ...] = ((0.0, 1.0), (1.0, 3.0), (3.0, 10.0))) -> np.ndarray:
    # Magnitude spectrum per window/channel
    spec = np.abs(rfft(windowed, axis=1))
    num_bins = spec.shape[1]
    freqs = np.linspace(0, sample_rate_hz / 2, num_bins)
    band_features = []
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        power = np.sum(spec[:, mask, :], axis=1, keepdims=True)
        band_features.append(power)
    return np.concatenate(band_features, axis=1)


def concat_features(*features: np.ndarray) -> np.ndarray:
    # Align on min windows and channels
    mins = min(f.shape[0] for f in features)
    feats = [f[:mins] for f in features]
    return np.concatenate(feats, axis=1)


