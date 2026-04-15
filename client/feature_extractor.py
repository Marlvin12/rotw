"""
Extracts 12 statistical features per network flow window from PCAP files.
Uses dpkt for packet parsing (faster), falls back to scapy.

Feature vector (12 dimensions):
  0  mean_pkt_len       Mean packet length (bytes)
  1  std_pkt_len        Std dev of packet lengths
  2  mean_iat           Mean inter-arrival time (ms)
  3  std_iat            Std dev of inter-arrival time (ms)
  4  flow_duration      Window duration (seconds)
  5  bytes_per_sec      Total bytes / duration
  6  pkts_per_sec       Total packets / duration
  7  syn_ratio          SYN packets / total packets
  8  rst_ratio          RST packets / total packets
  9  udp_ratio          UDP packets / total packets
 10  small_pkt_ratio    Packets < 100 bytes / total
 11  large_pkt_ratio    Packets > 1400 bytes / total
"""
import numpy as np
from typing import List


def extract_features(pcap_path: str, window_size: int = 20) -> np.ndarray:
    """
    Parse a PCAP file and return sequences of shape (N, window_size, 12).
    Each row is a sliding window of `window_size` consecutive 1-second flow windows.
    """
    try:
        packets = _parse_with_dpkt(pcap_path)
    except (ImportError, Exception):
        try:
            packets = _parse_with_scapy(pcap_path)
        except ImportError:
            raise RuntimeError(
                "Install a packet parser: pip install dpkt  OR  pip install scapy"
            )

    flow_windows = _group_into_windows(packets, window_secs=1.0)
    if not flow_windows:
        raise ValueError(f"No parseable flows found in {pcap_path}")

    feature_matrix = np.array(
        [_window_to_features(w) for w in flow_windows], dtype=np.float32
    )

    # Z-score normalize across the session
    mean = feature_matrix.mean(axis=0, keepdims=True)
    std = feature_matrix.std(axis=0, keepdims=True) + 1e-8
    feature_matrix = (feature_matrix - mean) / std

    # Build sliding window sequences
    sequences = []
    for i in range(len(feature_matrix) - window_size + 1):
        sequences.append(feature_matrix[i : i + window_size])

    return np.array(sequences, dtype=np.float32)


def _window_to_features(window: dict) -> List[float]:
    lengths = window["lengths"]
    iats = window["iats"]
    duration = max(window["duration"], 1e-9)
    n = len(lengths) + 1e-9

    return [
        float(np.mean(lengths)) if lengths else 0.0,
        float(np.std(lengths)) if len(lengths) > 1 else 0.0,
        float(np.mean(iats)) if iats else 0.0,
        float(np.std(iats)) if len(iats) > 1 else 0.0,
        duration,
        sum(lengths) / duration,
        len(lengths) / duration,
        window["syn_count"] / n,
        window["rst_count"] / n,
        window["udp_count"] / n,
        sum(1 for l in lengths if l < 100) / n,
        sum(1 for l in lengths if l > 1400) / n,
    ]


def _parse_with_dpkt(pcap_path: str) -> list:
    import dpkt
    packets = []
    with open(pcap_path, "rb") as f:
        pcap = dpkt.pcap.Reader(f)
        for ts, buf in pcap:
            try:
                eth = dpkt.ethernet.Ethernet(buf)
                if not isinstance(eth.data, dpkt.ip.IP):
                    continue
                ip = eth.data
                is_tcp = isinstance(ip.data, dpkt.tcp.TCP)
                is_udp = isinstance(ip.data, dpkt.udp.UDP)
                flags = int(ip.data.flags) if is_tcp else 0
                proto = "TCP" if is_tcp else "UDP" if is_udp else "OTHER"
                packets.append({"ts": ts, "len": len(buf), "proto": proto, "flags": flags})
            except Exception:
                continue
    return packets


def _parse_with_scapy(pcap_path: str) -> list:
    from scapy.all import rdpcap, TCP, UDP, IP
    pkts = rdpcap(pcap_path)
    packets = []
    for pkt in pkts:
        if IP not in pkt:
            continue
        proto = "TCP" if TCP in pkt else "UDP" if UDP in pkt else "OTHER"
        flags = int(pkt[TCP].flags) if TCP in pkt else 0
        packets.append({"ts": float(pkt.time), "len": len(pkt), "proto": proto, "flags": flags})
    return packets


def _group_into_windows(packets: list, window_secs: float = 1.0) -> list:
    """Group packets into fixed-size time windows."""
    if not packets:
        return []

    windows = []
    current = _new_window(packets[0]["ts"])

    for pkt in packets:
        if pkt["ts"] - current["start"] > window_secs:
            current["duration"] = pkt["ts"] - current["start"]
            windows.append(current)
            current = _new_window(pkt["ts"])
        else:
            if current["last_ts"] is not None:
                iat_ms = (pkt["ts"] - current["last_ts"]) * 1000.0
                current["iats"].append(iat_ms)
            current["lengths"].append(pkt["len"])
            current["syn_count"] += 1 if (pkt["flags"] & 0x02) else 0
            current["rst_count"] += 1 if (pkt["flags"] & 0x04) else 0
            current["udp_count"] += 1 if pkt["proto"] == "UDP" else 0
            current["last_ts"] = pkt["ts"]

    if current["lengths"]:
        current["duration"] = window_secs
        windows.append(current)

    return windows


def _new_window(start_ts: float) -> dict:
    return {
        "start": start_ts, "last_ts": None, "duration": 0.0,
        "lengths": [], "iats": [],
        "syn_count": 0, "rst_count": 0, "udp_count": 0,
    }
