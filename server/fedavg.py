"""
FedAvg aggregation with Byzantine detection and optional server-side DP.
Aggregates model weights from N clients into a single global model.
"""
import torch
from typing import List, Tuple, Dict


def fedavg(
    client_weights: List[Tuple[Dict[str, torch.Tensor], int]],
    add_server_noise: bool = False,
    server_noise_std: float = 0.001,
) -> Dict[str, torch.Tensor]:
    """
    Federated Averaging (McMahan et al. 2017).

    Computes: theta_global = sum_k (n_k / n_total) * theta_k
    where n_k = number of training samples at client k.

    Args:
        client_weights: list of (state_dict, num_samples) tuples
        add_server_noise: whether to add Gaussian noise post-aggregation
        server_noise_std: std of server-level noise for additional DP

    Returns:
        Aggregated global state dict
    """
    total_samples = sum(n for _, n in client_weights)
    global_weights: Dict[str, torch.Tensor] = {}

    for state_dict, n_samples in client_weights:
        weight = n_samples / total_samples
        for key, param in state_dict.items():
            if key not in global_weights:
                global_weights[key] = torch.zeros_like(param, dtype=torch.float32)
            global_weights[key] += weight * param.float()

    # Optional server-level noise for additional privacy budget
    if add_server_noise:
        for key in global_weights:
            global_weights[key] += torch.randn_like(global_weights[key]) * server_noise_std

    return global_weights


def check_model_drift(
    old_weights: Dict[str, torch.Tensor],
    new_weights: Dict[str, torch.Tensor],
) -> float:
    """
    Measures average L2 distance between rounds.
    Large drift signals a possible poisoning attack or training instability.
    """
    total_drift = 0.0
    n_params = 0
    for key in old_weights:
        if key in new_weights:
            diff = (new_weights[key].float() - old_weights[key].float()).norm(2).item()
            total_drift += diff ** 2
            n_params += 1
    return (total_drift / n_params) ** 0.5 if n_params > 0 else 0.0


def detect_byzantine(
    client_weights: List[Tuple[Dict[str, torch.Tensor], int]],
    threshold: float = 5.0,
) -> List[int]:
    """
    Simple Byzantine fault detection using coordinate-wise median.

    Clients whose flattened weight vector is more than `threshold` L2 units
    from the median are flagged as potential poisoned/Byzantine nodes.

    More advanced alternatives: FLTrust, Krum, Bulyan.

    Returns indices of suspected Byzantine clients.
    """
    if len(client_weights) < 3:
        return []  # Need at least 3 clients to detect outliers

    vectors = []
    for state_dict, _ in client_weights:
        flat = torch.cat([v.float().flatten() for v in state_dict.values()])
        vectors.append(flat)

    stacked = torch.stack(vectors)
    median = stacked.median(dim=0).values
    distances = torch.norm(stacked - median, dim=1)

    suspect_indices = [i for i, d in enumerate(distances) if d.item() > threshold]
    return suspect_indices
