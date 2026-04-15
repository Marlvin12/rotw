# FIDS — Federated Intrusion Detection System

AI-powered network anomaly detection using federated learning.
Raw traffic never leaves each node. Only model weights are shared.

## Architecture
- **Local model**: LSTM Autoencoder trained on normal traffic per node
- **Anomaly detection**: high reconstruction error → attack flag
- **Federation**: FedAvg aggregation with DP-SGD + Byzantine detection
- **Privacy**: differential privacy at both client and server level

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Start aggregation server
cd server && uvicorn app:app --port 8000

# Start client nodes (each in a separate terminal)
cd client
python node.py --node-id node-hospital --server http://localhost:8000
python node.py --node-id node-bank     --server http://localhost:8000
python node.py --node-id node-campus   --server http://localhost:8000
```

## Dataset
Download CICIDS2017 from https://www.unb.ca/cic/datasets/ids-2017.html
Place CSVs in ./data/ and run: python data/preprocess.py

## Key hyperparameters (config.yaml)
| Param | Default | Effect |
|---|---|---|
| noise_multiplier | 0.5 | Higher = more privacy, less accuracy |
| max_grad_norm | 1.0 | DP clipping threshold |
| local_epochs | 5 | More epochs = better local fit but more drift |
| hidden_dim | 64 | Model capacity |

## What to demo
1. Start 3 nodes with synthetic data → watch global model converge
2. Inject attack traffic at one node → see alert fire locally
3. Show the server never sees raw packets — only weight tensors
4. Enable Byzantine mode → one node sends poisoned weights → server detects and excludes it
