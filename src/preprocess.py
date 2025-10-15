from typing import Dict, Tuple

import numpy as np


def interpolate_nans(values: np.ndarray) -> np.ndarray:
    if values.ndim != 1:
        raise ValueError("interpolate_nans expects 1D array")
    v = values.astype(float).copy()
    n = v.size
    isnan = np.isnan(v)
    if not isnan.any():
        return v
    idx = np.arange(n)
    v[isnan] = np.interp(idx[isnan], idx[~isnan], v[~isnan])
    return v


def standardize(values: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, float, float]:
    mean = float(np.mean(values))
    std = float(np.std(values) + eps)
    return (values - mean) / std, mean, std


def window_array(values: np.ndarray, window_size: int, step: int) -> np.ndarray:
    if values.ndim != 1:
        raise ValueError("window_array expects 1D array")
    if window_size <= 0 or step <= 0:
        raise ValueError("window_size and step must be positive")
    num = 1 + max(0, (len(values) - window_size) // step)
    if num <= 0:
        return np.empty((0, window_size), dtype=values.dtype)
    shape = (num, window_size)
    strides = (values.strides[0] * step, values.strides[0])
    windows = np.lib.stride_tricks.as_strided(values, shape=shape, strides=strides)
    return windows.copy()


def multi_channel_window(data: Dict[str, np.ndarray], window_size: int, step: int) -> np.ndarray:
    channels = []
    for key in sorted(data.keys()):
        cleaned = interpolate_nans(np.asarray(data[key], dtype=float))
        channels.append(window_array(cleaned, window_size, step))
    # Align by min number of windows
    min_windows = min(ch.shape[0] for ch in channels) if channels else 0
    stacked = [ch[:min_windows] for ch in channels]
    if not stacked:
        return np.empty((0, window_size, 0))
    return np.stack(stacked, axis=-1)  # (num_windows, window, channels)


