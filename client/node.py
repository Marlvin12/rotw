"""
Federated client node.
Each node runs locally on a network segment, trains on its own traffic,
and communicates with the aggregation server via HTTP — never sending raw data.

Usage:
    python node.py --node-id node-hospital --server http://localhost:8000
    python node.py --node-id node-bank     --server http://localhost:8000 --rounds 20
"""
import argparse
import time
import torch
import requests
import numpy as np

from model import get_model
from trainer import train_local, get_model_weights
from anomaly_scorer import AnomalyScorer

DEFAULT_CONFIG = {
    "n_features": 12,
    "hidden_dim": 64,
    "seq_len": 20,
    "n_layers": 2,
    "dropout": 0.2,
    "local_epochs": 5,
    "lr": 1e-3,
    "batch_size": 64,
    "max_grad_norm": 1.0,
    "noise_multiplier": 0.5,
    "anomaly_threshold": 0.05,
}


class FederatedNode:
    def __init__(self, node_id: str, server_url: str, config: dict = None):
        self.node_id = node_id
        self.server_url = server_url
        self.config = config or DEFAULT_CONFIG
        self.model = get_model(self.config)
        self.scorer = AnomalyScorer()
        print(f"[{node_id}] Node initialized. Server: {server_url}")

    # ── Data loading ──────────────────────────────────────────────

    def load_local_data(self, pcap_path: str = None) -> torch.Tensor:
        """
        Load and preprocess local network traffic into feature sequences.
        In production: parse real PCAP with feature_extractor.py.
        Here: generates synthetic data with node-specific distribution.
        """
        if pcap_path:
            from feature_extractor import extract_features
            raw = extract_features(pcap_path, window_size=self.config["seq_len"])
            return torch.tensor(raw, dtype=torch.float32)

        # Synthetic normal traffic with node-specific bias
        N = 2000
        seq_len = self.config["seq_len"]
        n_features = self.config["n_features"]
        rng = np.random.default_rng(seed=hash(self.node_id) % 2**31)

        # Each node has a different baseline pattern (simulates different environments)
        node_mean = rng.uniform(-0.5, 0.5, n_features)
        data = rng.normal(node_mean, 0.8, (N, seq_len, n_features)).astype(np.float32)

        # Add temporal correlations within sequences
        for i in range(1, seq_len):
            data[:, i, :] = 0.7 * data[:, i, :] + 0.3 * data[:, i - 1, :]

        return torch.tensor(data)

    def inject_attack_traffic(self, data: torch.Tensor, attack_ratio: float = 0.05) -> torch.Tensor:
        """
        Inject anomalous (attack) sequences for testing detection.
        Attack traffic has dramatically different statistical properties.
        """
        n_attack = int(len(data) * attack_ratio)
        attack_data = data.clone()
        indices = torch.randperm(len(data))[:n_attack]

        # Simulate DDoS: massive packet bursts (high bytes/s feature)
        attack_data[indices, :, 5] += 10.0   # bytes_per_sec spike
        attack_data[indices, :, 6] += 8.0    # pkts_per_sec spike
        attack_data[indices, :, 7] += 5.0    # SYN flood
        attack_data[indices] += torch.randn_like(attack_data[indices]) * 2.0

        return attack_data, indices

    # ── Federation ────────────────────────────────────────────────

    def pull_global_model(self) -> int:
        """Download latest global model weights from server."""
        try:
            response = requests.get(f"{self.server_url}/model", timeout=10)
            data = response.json()
            weights = {k: torch.tensor(v) for k, v in data["weights"].items()}
            self.model.load_state_dict(weights)
            print(f"[{self.node_id}] Pulled global model (round {data['round']})")
            return data["round"]
        except Exception as e:
            print(f"[{self.node_id}] Could not pull model: {e}")
            return -1

    def push_local_weights(self, weights: dict, n_samples: int) -> dict:
        """
        Upload locally-trained weights to aggregation server.
        IMPORTANT: raw traffic data is never sent — only model parameters.
        """
        payload = {
            "node_id": self.node_id,
            "n_samples": n_samples,
            "weights": {k: v.tolist() for k, v in weights.items()},
        }
        try:
            response = requests.post(
                f"{self.server_url}/submit", json=payload, timeout=60
            )
            result = response.json()
            print(f"[{self.node_id}] Weights submitted. Server: {result['status']}")
            return result
        except Exception as e:
            print(f"[{self.node_id}] Could not submit weights: {e}")
            return {}

    def run_round(self, pcap_path: str = None) -> dict:
        """
        Execute one complete federation round:
          1. Pull latest global model
          2. Train locally with DP-SGD on local traffic
          3. Push updated weights to server
        """
        # Step 1: sync with global model
        self.pull_global_model()

        # Step 2: load and train on local data
        data = self.load_local_data(pcap_path)
        print(f"[{self.node_id}] Training on {len(data)} sequences...")

        updated_model, loss = train_local(
            self.model,
            data,
            epochs=self.config["local_epochs"],
            lr=self.config["lr"],
            batch_size=self.config["batch_size"],
            max_grad_norm=self.config["max_grad_norm"],
            noise_multiplier=self.config["noise_multiplier"],
        )
        print(f"[{self.node_id}] Local training complete. Loss: {loss:.6f}")

        # Calibrate anomaly threshold on this round's normal data
        scores = updated_model.anomaly_score(data).numpy()
        self.scorer.calibrate(scores)

        # Step 3: push weights (never raw data)
        weights = get_model_weights(updated_model)
        result = self.push_local_weights(weights, n_samples=len(data))
        self.model = updated_model

        return {"loss": loss, "threshold": self.scorer.threshold, **result}

    # ── Inference ─────────────────────────────────────────────────

    def detect(self, flow_sequence: torch.Tensor) -> dict:
        """
        Run anomaly detection on a live flow sequence.
        Input:  (seq_len, n_features) tensor
        Output: dict with score, label, alert flag, confidence
        """
        score_tensor = self.model.anomaly_score(flow_sequence.unsqueeze(0))
        score = score_tensor.item()
        alert = self.scorer.evaluate(score)
        return {
            "node_id": self.node_id,
            "score": round(score, 6),
            "threshold": round(self.scorer.threshold, 6),
            **alert,
        }

    def run_detection_demo(self, n_normal: int = 10, n_attack: int = 5):
        """Demo: show detection on synthetic normal vs attack traffic."""
        print(f"\n[{self.node_id}] === Detection Demo ===")
        data = self.load_local_data()
        attack_data, attack_idx = self.inject_attack_traffic(data)

        # Score normal samples
        for i in range(n_normal):
            result = self.detect(data[i])
            print(f"  Normal  | score={result['score']:.4f} | {result['label']}")

        # Score attack samples
        for i in attack_idx[:n_attack]:
            result = self.detect(attack_data[i])
            print(f"  ATTACK  | score={result['score']:.4f} | {result['label']} {'<-- CAUGHT' if result['alert'] else '<-- MISSED'}")


def main():
    parser = argparse.ArgumentParser(description="FIDS Federated Node")
    parser.add_argument("--node-id", required=True, help="Unique node identifier")
    parser.add_argument("--server", default="http://localhost:8000", help="Aggregation server URL")
    parser.add_argument("--rounds", type=int, default=5, help="Number of federation rounds")
    parser.add_argument("--pcap", default=None, help="Path to local PCAP file")
    parser.add_argument("--demo", action="store_true", help="Run detection demo after training")
    args = parser.parse_args()

    node = FederatedNode(args.node_id, args.server)

    for round_num in range(1, args.rounds + 1):
        print(f"\n[{args.node_id}] === Federation Round {round_num}/{args.rounds} ===")
        node.run_round(args.pcap)
        time.sleep(1)

    if args.demo:
        node.run_detection_demo()


if __name__ == "__main__":
    main()
