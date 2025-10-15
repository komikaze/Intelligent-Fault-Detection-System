import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def robust_threshold(scores: np.ndarray, alpha: float = 3.5) -> float:
    # Median + alpha * MAD (scaled to std via 1.4826)
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med))) * 1.4826
    return med + alpha * max(mad, 1e-8)


@dataclass
class DetectorState:
    threshold: float
    alpha: float


class AnomalyDetector:
    def __init__(self, alpha: float = 3.5) -> None:
        self.alpha = alpha
        self.threshold: float = 0.0

    def calibrate(self, scores: np.ndarray) -> float:
        self.threshold = robust_threshold(scores, self.alpha)
        return self.threshold

    def is_anomaly(self, score: float) -> bool:
        return score > self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"threshold": self.threshold, "alpha": self.alpha}, indent=2))

    @staticmethod
    def load(path: str | Path) -> "AnomalyDetector":
        data = json.loads(Path(path).read_text())
        det = AnomalyDetector(alpha=float(data.get("alpha", 3.5)))
        det.threshold = float(data["threshold"])
        return det


