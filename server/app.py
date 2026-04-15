"""
FastAPI aggregation server.
Collects weight submissions from nodes, runs FedAvg once enough clients have submitted.

Endpoints:
  GET  /model      — nodes pull the current global model
  POST /submit     — nodes push locally-trained weights
  POST /aggregate  — manually trigger aggregation
  GET  /status     — federation round status
"""
import sys
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

sys.path.append("../client")

from fedavg import fedavg, detect_byzantine, check_model_drift
from global_model import GlobalModelStore

app = FastAPI(title="FIDS Aggregation Server", version="1.0.0")
store = GlobalModelStore()

MIN_CLIENTS_PER_ROUND = 2  # aggregate when at least this many clients have submitted


class WeightSubmission(BaseModel):
    node_id: str
    n_samples: int
    weights: Dict[str, Any]  # JSON-serialized state dict


@app.get("/model")
async def get_global_model():
    """Nodes call this to download the current global model weights."""
    return {
        "round": store.current_round,
        "weights": {k: v.tolist() for k, v in store.global_weights.items()},
    }


@app.post("/submit")
async def submit_weights(submission: WeightSubmission):
    """
    Node submits locally-trained weights after a round of DP-SGD.
    Raw traffic data is NEVER sent — only model parameters.
    """
    weights = {k: torch.tensor(v) for k, v in submission.weights.items()}
    store.add_submission(submission.node_id, weights, submission.n_samples)
    n_ready = len(store.pending_submissions)

    print(f"[server] Received weights from {submission.node_id} "
          f"({submission.n_samples} samples). {n_ready} clients ready.")

    # Auto-aggregate once we have enough clients
    if n_ready >= MIN_CLIENTS_PER_ROUND:
        result = await _run_aggregation()
        return {"status": "accepted_and_aggregated", **result}

    return {"status": "accepted", "clients_ready": n_ready, "needed": MIN_CLIENTS_PER_ROUND}


@app.post("/aggregate")
async def aggregate():
    """Manually trigger aggregation (useful for testing)."""
    return await _run_aggregation()


async def _run_aggregation() -> dict:
    submissions = store.flush_submissions()
    if not submissions:
        raise HTTPException(status_code=400, detail="No submissions to aggregate")

    # Byzantine detection: flag and remove suspected poisoned nodes
    client_data = [(w, n) for _, w, n in submissions]
    suspect_indices = detect_byzantine(client_data)
    if suspect_indices:
        node_ids = [submissions[i][0] for i in suspect_indices]
        print(f"[server] WARNING: Byzantine nodes suspected: {node_ids}. Excluding.")
        submissions = [s for i, s in enumerate(submissions) if i not in suspect_indices]
        client_data = [(w, n) for _, w, n in submissions]

    if not client_data:
        raise HTTPException(status_code=400, detail="All clients flagged as Byzantine")

    # FedAvg aggregation
    old_weights = dict(store.global_weights)
    new_weights = fedavg(client_data, add_server_noise=True, server_noise_std=0.001)

    # Drift monitoring
    if old_weights:
        drift = check_model_drift(old_weights, new_weights)
        print(f"[server] Round {store.current_round + 1} complete. "
              f"Drift: {drift:.4f} | Clients: {len(client_data)}")

    store.update_global_model(new_weights)
    return {
        "round": store.current_round,
        "clients_aggregated": len(client_data),
        "byzantine_excluded": len(suspect_indices) if suspect_indices else 0,
    }


@app.get("/status")
async def status():
    return {
        "round": store.current_round,
        "pending_clients": len(store.pending_submissions),
        "total_submissions": store.total_submissions,
        "min_clients_per_round": MIN_CLIENTS_PER_ROUND,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
