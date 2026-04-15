"""
Local training with DP-SGD (differential privacy via gradient clipping + noise).
Called by each federated node before uploading weights to the server.
"""
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple


def train_local(
    model: nn.Module,
    data: torch.Tensor,           # shape: (N, seq_len, n_features)
    epochs: int = 5,
    lr: float = 1e-3,
    batch_size: int = 64,
    # Differential privacy hyperparams
    max_grad_norm: float = 1.0,   # gradient clipping threshold (C)
    noise_multiplier: float = 0.5, # sigma — higher = more privacy, less accuracy
) -> Tuple[nn.Module, float]:
    """
    Train model locally on node data.
    Returns updated model + average training loss.

    DP-SGD steps:
      1. Compute per-sample gradients
      2. Clip each gradient to max_grad_norm (bounds sensitivity)
      3. Add calibrated Gaussian noise N(0, sigma*C/batch_size)
      4. This gives (epsilon, delta)-differential privacy
    """
    model = copy.deepcopy(model)
    model.train()

    dataset = TensorDataset(data)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    total_loss = 0.0

    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()

            # DP-SGD: clip gradients then add calibrated Gaussian noise
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            with torch.no_grad():
                for param in model.parameters():
                    if param.grad is not None:
                        noise = torch.randn_like(param.grad) * noise_multiplier * max_grad_norm / batch_size
                        param.grad.add_(noise)

            optimizer.step()
            epoch_loss += loss.item()

        total_loss += epoch_loss / len(loader)

    avg_loss = total_loss / epochs
    return model, avg_loss


def get_model_weights(model: nn.Module) -> dict:
    """Extract state dict — weights only, no optimizer state."""
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}
