import argparse
from pathlib import Path

import numpy as np
import torch
from torch import optim

from .simulator import generate_series
from .preprocess import multi_channel_window
from .features import rolling_stats, deltas, fft_power_bands, concat_features
from .model import Autoencoder, reconstruction_error
from .detector import AnomalyDetector


def build_features(windows: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    feats = [
        windows,  # raw
        rolling_stats(windows),
        deltas(windows),
        fft_power_bands(windows, sample_rate_hz),
    ]
    X = concat_features(*feats)
    # Flatten (num, time*ch + derived)
    return X.reshape(X.shape[0], -1)


def train(args: argparse.Namespace) -> None:
    steps = args.steps
    window = args.window
    step = args.step
    sample_rate = args.sample_rate

    series = generate_series(steps=steps, seed=args.seed)
    windows = multi_channel_window(series, window_size=window, step=step)
    X = build_features(windows, sample_rate)

    # Standardize
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8
    Xn = (X - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = Autoencoder(input_dim=Xn.shape[1], latent_dim=args.latent).to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr)

    X_tensor = torch.from_numpy(Xn).float().to(device)
    num = X_tensor.shape[0]
    batch = args.batch
    for epoch in range(args.epochs):
        perm = torch.randperm(num, device=device)
        losses = []
        for i in range(0, num, batch):
            idx = perm[i : i + batch]
            xb = X_tensor.index_select(0, idx)
            xhat = model(xb)
            loss = torch.mean((xb - xhat) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"epoch {epoch+1}/{args.epochs} loss={np.mean(losses):.6f}")

    # Calibration
    with torch.no_grad():
        xhat = model(X_tensor)
        scores = reconstruction_error(X_tensor, xhat).detach().cpu().numpy()
    detector = AnomalyDetector(alpha=args.alpha)
    threshold = detector.calibrate(scores)
    print(f"calibrated threshold: {threshold:.6f}")

    # Save artifacts
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    np.save(out / "scaler_mean.npy", mean)
    np.save(out / "scaler_std.npy", std)
    detector.save(out / "detector.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--step", type=int, default=16)
    p.add_argument("--sample_rate", type=float, default=50.0)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=3.5)
    p.add_argument("--save_dir", type=str, default="artifacts")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())


