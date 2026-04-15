"""
Global model state management for the aggregation server.
In production: persist to Redis or a database between restarts.
"""
import sys
import torch
from typing import Dict, List, Tuple

sys.path.append("../client")
from model import get_model

_DEFAULT_CONFIG = {
    "n_features": 12,
    "hidden_dim": 64,
    "seq_len": 20,
    "n_layers": 2,
    "dropout": 0.2,
}


class GlobalModelStore:
    def __init__(self):
        # Initialize with a fresh model's weights
        model = get_model(_DEFAULT_CONFIG)
        self.global_weights: Dict[str, torch.Tensor] = dict(model.state_dict())
        self.pending_submissions: List[Tuple[str, dict, int]] = []
        self.current_round: int = 0
        self.total_submissions: int = 0

    def add_submission(self, node_id: str, weights: dict, n_samples: int):
        # One submission per node per round — replace if re-submitted
        self.pending_submissions = [
            s for s in self.pending_submissions if s[0] != node_id
        ]
        self.pending_submissions.append((node_id, weights, n_samples))
        self.total_submissions += 1

    def flush_submissions(self) -> List[Tuple[str, dict, int]]:
        """Return all pending submissions and clear the queue."""
        submissions = list(self.pending_submissions)
        self.pending_submissions = []
        return submissions

    def update_global_model(self, new_weights: dict):
        self.global_weights = new_weights
        self.current_round += 1
