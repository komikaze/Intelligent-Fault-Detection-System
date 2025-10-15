import math
import random
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Tuple

import numpy as np


@dataclass
class FaultConfig:
    drift_prob: float = 0.0005  # probability per step to start a drift
    spike_prob: float = 0.0008  # probability per step to emit a spike
    noise_increase_prob: float = 0.0005  # probability to increase noise regime
    drift_rate_range: Tuple[float, float] = (-0.002, 0.002)
    spike_magnitude_range: Tuple[float, float] = (3.0, 8.0)
    noise_sigma_range: Tuple[float, float] = (0.5, 2.0)
    drift_duration_steps: Tuple[int, int] = (300, 1500)


class SensorSimulator:
    """Simulate multi-sensor time series with occasional faults.

    Sensors: temperature, vibration, current. Each has base dynamics with noise
    and intermittent fault modes: drift, spikes, and elevated noise.
    """

    def __init__(
        self,
        seed: Optional[int] = 42,
        fault_config: Optional[FaultConfig] = None,
        sample_rate_hz: float = 50.0,
    ) -> None:
        self.random = random.Random(seed)
        np.random.seed(seed if seed is not None else None)
        self.cfg = fault_config or FaultConfig()
        self.dt = 1.0 / sample_rate_hz
        self.t = 0.0

        # State for each sensor
        self.temp_base = 40.0
        self.vib_base = 0.0
        self.curr_base = 5.0

        self.temp_noise_sigma = 0.2
        self.vib_noise_sigma = 0.5
        self.curr_noise_sigma = 0.1

        # Drift states: (remaining_steps, rate_per_step)
        self.temp_drift: Tuple[int, float] = (0, 0.0)
        self.vib_drift: Tuple[int, float] = (0, 0.0)
        self.curr_drift: Tuple[int, float] = (0, 0.0)

    def _maybe_start_drift(self) -> Tuple[int, float]:
        if self.random.random() < self.cfg.drift_prob:
            steps = self.random.randint(*self.cfg.drift_duration_steps)
            rate = self.random.uniform(*self.cfg.drift_rate_range)
            return steps, rate
        return 0, 0.0

    def _maybe_spike(self, magnitude_range: Tuple[float, float]) -> float:
        return (
            self.random.uniform(*magnitude_range) * (1 if self.random.random() < 0.5 else -1)
            if self.random.random() < self.cfg.spike_prob
            else 0.0
        )

    def _maybe_increase_noise(self, sigma: float) -> float:
        if self.random.random() < self.cfg.noise_increase_prob:
            return sigma + self.random.uniform(*self.cfg.noise_sigma_range)
        return sigma

    def step(self) -> Dict[str, float]:
        # Update drifts
        if self.temp_drift[0] == 0:
            self.temp_drift = self._maybe_start_drift()
        if self.vib_drift[0] == 0:
            self.vib_drift = self._maybe_start_drift()
        if self.curr_drift[0] == 0:
            self.curr_drift = self._maybe_start_drift()

        # Apply drift per step
        temp_drift_delta = self.temp_drift[1]
        vib_drift_delta = self.vib_drift[1]
        curr_drift_delta = self.curr_drift[1]

        if self.temp_drift[0] > 0:
            self.temp_drift = (self.temp_drift[0] - 1, self.temp_drift[1])
        if self.vib_drift[0] > 0:
            self.vib_drift = (self.vib_drift[0] - 1, self.vib_drift[1])
        if self.curr_drift[0] > 0:
            self.curr_drift = (self.curr_drift[0] - 1, self.curr_drift[1])

        # Base dynamics
        self.t += self.dt
        circ = math.sin(2 * math.pi * 0.2 * self.t)

        # Maybe increase noise regimes
        self.temp_noise_sigma = max(0.05, self._maybe_increase_noise(self.temp_noise_sigma))
        self.vib_noise_sigma = max(0.1, self._maybe_increase_noise(self.vib_noise_sigma))
        self.curr_noise_sigma = max(0.02, self._maybe_increase_noise(self.curr_noise_sigma))

        temp = (
            self.temp_base
            + 0.5 * circ
            + temp_drift_delta
            + np.random.normal(0, self.temp_noise_sigma)
            + self._maybe_spike(self.cfg.spike_magnitude_range)
        )

        vib = (
            self.vib_base
            + 0.8 * math.sin(2 * math.pi * 3.0 * self.t)  # vibration fundamental
            + 0.3 * math.sin(2 * math.pi * 7.0 * self.t)
            + vib_drift_delta
            + np.random.normal(0, self.vib_noise_sigma)
            + 0.0  # no spike by default; handled via _maybe_spike if triggered
        )
        vib += self._maybe_spike((1.0, 3.0))

        curr = (
            self.curr_base
            + 0.2 * circ
            + curr_drift_delta
            + np.random.normal(0, self.curr_noise_sigma)
            + self._maybe_spike((0.5, 1.5))
        )

        return {"temperature": float(temp), "vibration": float(vib), "current": float(curr)}

    def stream(self) -> Iterator[Dict[str, float]]:
        while True:
            yield self.step()


def generate_series(steps: int, seed: Optional[int] = 42) -> Dict[str, np.ndarray]:
    sim = SensorSimulator(seed=seed)
    data = {"temperature": [], "vibration": [], "current": []}
    for _ in range(steps):
        s = sim.step()
        for k in data.keys():
            data[k].append(s[k])
    return {k: np.asarray(v, dtype=float) for k, v in data.items()}


