import argparse
from pathlib import Path
from typing import Deque
from collections import deque

import numpy as np
import torch

from .simulator import SensorSimulator
from .preprocess import multi_channel_window
from .features import rolling_stats, deltas, fft_power_bands, concat_features
from .model import Autoencoder, reconstruction_error
from .detector import AnomalyDetector


def build_features(windows: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    feats = [
        windows,
        rolling_stats(windows),
        deltas(windows),
        fft_power_bands(windows, sample_rate_hz),
    ]
    X = concat_features(*feats)
    return X.reshape(X.shape[0], -1)


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    # Load artifacts
    mean = np.load(Path(args.load_dir) / "scaler_mean.npy")
    std = np.load(Path(args.load_dir) / "scaler_std.npy")
    detector = AnomalyDetector.load(Path(args.load_dir) / "detector.json")

    # Initialize model
    input_dim = mean.shape[1]
    model = Autoencoder(input_dim=input_dim, latent_dim=args.latent).to(device)
    state = torch.load(Path(args.load_dir) / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    sim = SensorSimulator(seed=args.seed, sample_rate_hz=args.sample_rate)

    buffer: Deque[dict] = deque(maxlen=args.window)
    t = 0
    while True:
        s = sim.step()
        buffer.append(s)
        t += 1
        if len(buffer) < args.window:
            continue

        # Convert buffer to arrays
        data = {
            "current": np.array([b["current"] for b in buffer], dtype=float),
            "temperature": np.array([b["temperature"] for b in buffer], dtype=float),
            "vibration": np.array([b["vibration"] for b in buffer], dtype=float),
        }
        windows = multi_channel_window(data, window_size=args.window, step=args.window)
        X = build_features(windows, args.sample_rate)
        Xn = (X - mean) / std
        xt = torch.from_numpy(Xn).float().to(device)
        with torch.no_grad():
            xhat = model(xt)
            score = float(reconstruction_error(xt, xhat).item())
        is_anom = detector.is_anomaly(score)
        status = "ANOMALY" if is_anom else "normal"
        # Attribution based on raw window segment only
        input_dim = xt.shape[1]
        num_channels = int(windows.shape[2])
        raw_len = args.window * num_channels
        difvec = (xt - xhat).abs().cpu().numpy().reshape(-1)
        raw_dif = difvec[:raw_len].reshape(args.window, num_channels)
        per_channel = raw_dif.mean(axis=0)
        channel_names = sorted(list(data.keys()))
        channel = channel_names[int(np.argmax(per_channel))]
        print(f"t={t} score={score:.6f} thresh={detector.threshold:.6f} -> {status} | top={channel}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--sample_rate", type=float, default=50.0)
    p.add_argument("--load_dir", type=str, default="artifacts")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())


