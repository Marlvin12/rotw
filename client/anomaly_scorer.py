"""
Converts raw reconstruction error into a calibrated alert with severity levels.
Threshold is set per-node based on the 99th percentile of normal traffic scores,
so each node adapts to its own baseline — a hospital's "normal" differs from a campus.
"""
import numpy as np
from typing import List


class AnomalyScorer:
    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold
        self.baseline_scores: List[float] = []
        self.calibrated = False

    def calibrate(self, normal_scores) -> float:
        """
        Set the detection threshold from a baseline of normal-traffic scores.

        Uses the 99th percentile so that the expected false-positive rate is ~1%
        on normal traffic. Called after each local training round.

        Args:
            normal_scores: reconstruction errors on known-normal data
        Returns:
            The newly set threshold
        """
        if hasattr(normal_scores, "numpy"):
            normal_scores = normal_scores.numpy()
        scores = np.array(normal_scores, dtype=np.float32)
        self.baseline_scores = scores.tolist()
        self.threshold = float(np.percentile(scores, 99))
        self.calibrated = True
        print(f"[scorer] Calibrated. Threshold (99th pct): {self.threshold:.6f} "
              f"| Mean normal score: {scores.mean():.6f}")
        return self.threshold

    def evaluate(self, score: float) -> dict:
        """
        Classify a reconstruction error score into an alert level.

        Levels:
          NORMAL    — below threshold
          SUSPICIOUS — 1×–1.5× threshold (possible anomaly, low confidence)
          WARNING   — 1.5×–3× threshold (likely attack)
          CRITICAL  — >3× threshold (high-confidence attack)
        """
        t = self.threshold
        if score > t * 3:
            return {
                "label": "CRITICAL",
                "alert": True,
                "confidence": round(min(0.99, score / (t * 3)), 3),
                "severity": 3,
            }
        elif score > t * 1.5:
            return {
                "label": "WARNING",
                "alert": True,
                "confidence": round(min(0.85, score / (t * 2)), 3),
                "severity": 2,
            }
        elif score > t:
            return {
                "label": "SUSPICIOUS",
                "alert": True,
                "confidence": round(min(0.65, score / t), 3),
                "severity": 1,
            }
        else:
            return {
                "label": "NORMAL",
                "alert": False,
                "confidence": round(max(0.0, 1.0 - (score / (t + 1e-9))), 3),
                "severity": 0,
            }

    def batch_evaluate(self, scores) -> list:
        """Evaluate a list or array of scores."""
        if hasattr(scores, "__iter__"):
            return [self.evaluate(float(s)) for s in scores]
        return [self.evaluate(float(scores))]
