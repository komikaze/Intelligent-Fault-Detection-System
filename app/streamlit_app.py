import time
from collections import deque
from pathlib import Path

import numpy as np
import streamlit as st
import torch

from src.simulator import SensorSimulator
from src.preprocess import multi_channel_window
from src.features import rolling_stats, deltas, fft_power_bands, concat_features
from src.model import Autoencoder, reconstruction_error
from src.detector import AnomalyDetector


def build_features(win_arr: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    feats = [
        win_arr,
        rolling_stats(win_arr),
        deltas(win_arr),
        fft_power_bands(win_arr, sample_rate_hz),
    ]
    feats_flat = concat_features(*feats)
    return feats_flat.reshape(feats_flat.shape[0], -1)


st.set_page_config(page_title="Fault Detection MVP", layout="wide")
st.title("Intelligent Fault Detection - MVP")

colA, colB = st.columns(2)
with colA:
    sample_rate = st.slider("Sample rate (Hz)", 10, 200, 50, 5)
    window = st.slider("Window", 32, 512, 128, 16)
    latent = st.slider("Latent dim", 8, 128, 32, 8)
with colB:
    alpha = st.slider("Threshold alpha", 1.0, 8.0, 3.5, 0.5)
    load_dir = st.text_input("Artifacts dir", "artifacts")

placeholder = st.empty()
chart_current = st.line_chart()
chart_temp = st.line_chart()
chart_vib = st.line_chart()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if "state" not in st.session_state:
    # Load artifacts and simulator 
    mean = np.load(Path(load_dir) / "scaler_mean.npy")
    std = np.load(Path(load_dir) / "scaler_std.npy")
    detector = AnomalyDetector.load(Path(load_dir) / "detector.json")
    model = Autoencoder(input_dim=mean.shape[1], latent_dim=latent).to(device)
    state = torch.load(Path(load_dir) / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    sim = SensorSimulator(sample_rate_hz=sample_rate)
    st.session_state.state = {
        "mean": mean,
        "std": std,
        "detector": detector,
        "model": model,
        "sim": sim,
        "curr": [],
        "temp": [],
        "vib": [],
        "buf": deque(maxlen=window),
    }

state = st.session_state.state
state["detector"].alpha = alpha

# Single step per rerun to avoid overly tight loops lol
s = state["sim"].step()
state["buf"].append(s)
state["curr"].append(s["current"])
state["temp"].append(s["temperature"])
state["vib"].append(s["vibration"])

chart_current.add_rows({"current": state["curr"][-50:]})
chart_temp.add_rows({"temperature": state["temp"][-50:]})
chart_vib.add_rows({"vibration": state["vib"][-50:]})

if len(state["buf"]) >= window:
    data = {
        "current": np.array([b["current"] for b in state["buf"]], dtype=float),
        "temperature": np.array([b["temperature"] for b in state["buf"]], dtype=float),
        "vibration": np.array([b["vibration"] for b in state["buf"]], dtype=float),
    }
    win = multi_channel_window(data, window_size=window, step=window)
    X_feat = build_features(win, sample_rate)
    Xn = (X_feat - state["mean"]) / state["std"]
    xt = torch.from_numpy(Xn).float().to(device)
    with torch.no_grad():
        xhat = state["model"](xt)
        score = float(reconstruction_error(xt, xhat).item())
    is_anom = state["detector"].is_anomaly(score)
    status = "ANOMALY" if is_anom else "normal"
    placeholder.markdown(f"**score**: {score:.6f} | **thresh**: {state['detector'].threshold:.6f} | **status**: {status}")

from streamlit_autorefresh import st_autorefresh
st_autorefresh(interval=100, key="autorefresh")


