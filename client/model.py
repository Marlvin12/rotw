"""
LSTM Autoencoder for local anomaly detection.
Input:  (batch, seq_len, n_features) — sequences of network flow records
Output: reconstructed sequence + anomaly score (mean reconstruction error)
"""
import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int = 12, hidden_dim: int = 64, seq_len: int = 20, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # Encoder: compress the sequence into a latent vector
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # Decoder: reconstruct the sequence from the latent vector
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor):
        # Encode: run LSTM over input sequence
        _, (hidden, cell) = self.encoder(x)

        # Repeat latent vector across time steps for decoder input
        latent = hidden[-1].unsqueeze(1).repeat(1, self.seq_len, 1)

        # Decode: reconstruct the original sequence
        decoded, _ = self.decoder(latent, (hidden, cell))
        reconstruction = self.output_layer(decoded)
        return reconstruction

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Returns per-sample mean squared reconstruction error."""
        with torch.no_grad():
            reconstruction = self.forward(x)
            scores = torch.mean((reconstruction - x) ** 2, dim=(1, 2))
        return scores


def get_model(config: dict) -> LSTMAutoencoder:
    return LSTMAutoencoder(
        n_features=config.get("n_features", 12),
        hidden_dim=config.get("hidden_dim", 64),
        seq_len=config.get("seq_len", 20),
        n_layers=config.get("n_layers", 2),
        dropout=config.get("dropout", 0.2),
    )
