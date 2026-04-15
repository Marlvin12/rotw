"""
Loader and preprocessor for the CICIDS2017 dataset.
Download from: https://www.unb.ca/cic/datasets/ids-2017.html

The dataset contains labeled network flows with 80 features.
We use 12 features aligned with our real-time feature extractor.

Attack types in the dataset:
  BENIGN, DDoS, DoS Hulk, DoS GoldenEye, DoS Slowloris, DoS Slowhttptest,
  PortScan, FTP-Patator, SSH-Patator, Bot, Web Attack - Brute Force,
  Web Attack - XSS, Web Attack - Sql Injection, Infiltration, Heartbleed

Usage:
    X_train, X_test, y_test = load_cicids("./MachineLearningCVE/")
    # Then: node.scorer.calibrate(model.anomaly_score(X_train))
    # And:  scores = model.anomaly_score(X_test)
    #       metrics = evaluate(scores, y_test, threshold)
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score


# Subset of CICIDS2017 columns that map to our 12 real-time features
FEATURE_COLS = [
    " Packet Length Mean",
    " Packet Length Std",
    " Flow IAT Mean",
    " Flow IAT Std",
    " Flow Duration",
    " Flow Bytes/s",
    " Flow Packets/s",
    " SYN Flag Count",
    " RST Flag Count",
    " URG Flag Count",
    " min_seg_size_forward",
    " act_data_pkt_fwd",
]
LABEL_COL = " Label"


def load_cicids(data_dir: str, seq_len: int = 20, max_rows: int = None) -> tuple:
    """
    Load and preprocess CICIDS2017 CSVs.

    Returns:
        X_train: normal traffic sequences (N, seq_len, 12) — for autoencoder training
        X_test:  all test sequences (M, seq_len, 12)
        y_test:  binary labels (0=normal, 1=attack) for evaluation
        label_names: list of attack type names in X_test
    """
    csv_files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    print(f"Loading {len(csv_files)} files from {data_dir}...")
    dfs = []
    for fname in csv_files:
        df = pd.read_csv(
            os.path.join(data_dir, fname),
            encoding="latin1",
            low_memory=False,
            nrows=max_rows,
        )
        df.columns = df.columns.str.strip()
        dfs.append(df)
        print(f"  Loaded {fname}: {len(df)} rows")

    df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows: {len(df)}")

    # Clean: replace inf/nan
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[c.strip() for c in FEATURE_COLS])

    # Strip column name whitespace (CICIDS has leading spaces)
    rename = {c: c.strip() for c in df.columns}
    df = df.rename(columns=rename)
    feature_cols_stripped = [c.strip() for c in FEATURE_COLS]

    # Binary labels: BENIGN=0, everything else=1
    label_col = LABEL_COL.strip()
    df["binary_label"] = (df[label_col].str.strip() != "BENIGN").astype(int)
    attack_type_labels = df[label_col].str.strip().values

    # Z-score normalization
    scaler = StandardScaler()
    features = scaler.fit_transform(df[feature_cols_stripped].values.astype(np.float32))
    labels = df["binary_label"].values

    # Train only on BENIGN traffic (unsupervised: autoencoder learns normal)
    normal_mask = labels == 0
    normal_features = features[normal_mask]
    print(f"Normal: {normal_mask.sum()} | Attack: {(~normal_mask).sum()} "
          f"({labels.mean():.2%} attack rate)")

    X_train = _make_sequences(normal_features, seq_len)
    X_test = _make_sequences(features, seq_len)
    y_test = labels[seq_len - 1:]
    label_names = attack_type_labels[seq_len - 1:]

    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    return X_train, X_test, y_test, label_names


def _make_sequences(data: np.ndarray, seq_len: int) -> np.ndarray:
    """Convert a flat feature matrix into overlapping sequences."""
    sequences = []
    for i in range(len(data) - seq_len + 1):
        sequences.append(data[i : i + seq_len])
    return np.array(sequences, dtype=np.float32)


def evaluate(scores: np.ndarray, y_true: np.ndarray, threshold: float) -> dict:
    """
    Evaluate anomaly detection performance.

    Args:
        scores:    reconstruction error per sample
        y_true:    ground-truth binary labels (0=normal, 1=attack)
        threshold: detection threshold

    Returns:
        dict of evaluation metrics
    """
    y_pred = (scores > threshold).astype(int)

    metrics = {
        "auc_roc":   round(roc_auc_score(y_true, scores), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "threshold": round(float(threshold), 6),
        "attack_rate": round(float(y_true.mean()), 4),
        "detection_rate": round(float(y_pred[y_true == 1].mean()), 4),
        "false_positive_rate": round(float(y_pred[y_true == 0].mean()), 4),
    }

    print("\n=== Detection Metrics ===")
    for k, v in metrics.items():
        print(f"  {k:24s}: {v}")
    return metrics
