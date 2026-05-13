import argparse
import numpy as np
import pandas as pd
from scapy.all import rdpcap, IP, TCP, UDP, ICMP
from collections import defaultdict
from tqdm import tqdm


# =========================
# FLOW IDENTIFICATION
# =========================
def get_flow_key(pkt) -> tuple | None:
    """
    Identifies flow based on 4-tuple:
    (src_ip, dst_ip, protocol, dport)
    
    The Engine.py generates random sports for each pack, therefore,
    sport is NOT included in the key - otherwise all packages It would be a separate flow.
    The dport is stable (80, 443, 53, etc.).
    If the packet is not IP-based, it will return None (skipped).

    """
    if not pkt.haslayer(IP):
        return None

    src_ip = pkt[IP].src
    dst_ip = pkt[IP].dst

    if pkt.haslayer(TCP):
        proto = "TCP"
        dport = pkt[TCP].dport

    elif pkt.haslayer(UDP):
        dport_val = pkt[UDP].dport
        sport_val = pkt[UDP].sport
        if dport_val == 443 or sport_val == 443:
            proto = "QUIC"
        else:
            proto = "UDP"
        dport = dport_val

    elif pkt.haslayer(ICMP):
        proto = "ICMP"
        dport = 0

    else:
        return None

    return (src_ip, dst_ip, proto, dport)


# =========================
# FLOW STATISTICS CALCULATION
# =========================
def compute_flow_stats(pkts: list, src_ip: str, dst_ip: str, proto: str) -> dict | None:
    """
    Calculates flow statistics from a packing list.
    If there are less than 2 packs, it returns None.
    """
    if len(pkts) < 2:
        return None

    timestamps = np.array([p[0] for p in pkts])
    sizes      = np.array([p[1] for p in pkts])

    order      = np.argsort(timestamps)
    timestamps = timestamps[order]
    sizes      = sizes[order]

    duration = timestamps[-1] - timestamps[0]
    if duration == 0:
        duration = 1e-6

    total_bytes   = sizes.sum()
    total_packets = len(pkts)

    bytes_per_sec   = total_bytes   / duration
    packets_per_sec = total_packets / duration

    iats = np.diff(timestamps)

    flow_iat_mean = iats.mean()
    flow_iat_std  = iats.std() if len(iats) > 1 else 0.0
    fwd_iat_mean  = flow_iat_mean
    bwd_iat_mean  = 0.0

    IDLE_THRESHOLD = flow_iat_mean * 2

    active_periods = []
    idle_periods   = []
    current_active_start = timestamps[0]

    for i, iat in enumerate(iats):
        if iat > IDLE_THRESHOLD:
            active_periods.append(timestamps[i] - current_active_start)
            idle_periods.append(iat)
            current_active_start = timestamps[i + 1]

    active_periods.append(timestamps[-1] - current_active_start)

    active_arr = np.array(active_periods)
    idle_arr   = np.array(idle_periods) if idle_periods else np.array([0.0])

    return {
        "Source IP":      src_ip,
        "Destination IP": dst_ip,
        "Protocol":       proto,
        "Flow Duration":  duration,
        "Flow Bytes/s":   bytes_per_sec,
        "Flow Packets/s": packets_per_sec,
        "Flow IAT Mean":  flow_iat_mean,
        "Flow IAT Std":   flow_iat_std,
        "Fwd IAT Mean":   fwd_iat_mean,
        "Bwd IAT Mean":   bwd_iat_mean,
        "Active Mean":    active_arr.mean(),
        "Active Std":     active_arr.std() if len(active_arr) > 1 else 0.0,
        "Idle Mean":      idle_arr.mean(),
        "Idle Std":       idle_arr.std()   if len(idle_arr)   > 1 else 0.0,
    }


# =========================
# FLOW AGGREGATION
# =========================
def aggregate_flows(packets) -> list[dict]:
    """
    Packet list -> flow list with total run time aggregation.
    
    All packets of all combinations (src_ip, dst_ip, proto, dport)
    It is collected into a single flow for the entire duration of the PCAP.
    The longer the Engine.py runs, the more packets fall into a flow, and the richer the IAT statistics will be.
    """

    flow_buckets = defaultdict(list)

    for pkt in tqdm(packets, desc="Parsing packets", unit="pkt"):
        key = get_flow_key(pkt)
        if key is None:
            continue
        ts   = float(pkt.time)
        size = len(pkt)
        flow_buckets[key].append((ts, size))

    rows = []

    for key, pkts in tqdm(flow_buckets.items(), desc="Aggregating flows", unit="flow"):
        src_ip, dst_ip, proto, dport = key

        stats = compute_flow_stats(pkts, src_ip, dst_ip, proto)
        if stats is not None:
            rows.append(stats)

    return rows


# =========================
# MAINLINE CONVERSION
# =========================
def pcap_to_csv(pcap_path: str, csv_path: str) -> pd.DataFrame:
    """
    Scan PCAP file -> total time flow aggregation -> CSV backup.
    """
    print(f"Reading PCAP: {pcap_path}")
    packets = rdpcap(pcap_path)
    print(f"  Loaded {len(packets)} packets")

    print("Aggregating flows...")
    rows = aggregate_flows(packets)
    print(f"  Extracted {len(rows)} flows (>= 2 packets)")

    if not rows:
        raise ValueError(
            "No flows extracted. In PCAP, each flow consists of only 1 packet."
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"Saved to: {csv_path}")

    print(f"\n--- Summary ---")
    print(f"Flows:        {len(df)}")
    print(f"Protocols:    {df['Protocol'].value_counts().to_dict()}")
    print(f"Avg duration: {df['Flow Duration'].mean():.3f}s")
    print(f"Avg bytes/s:  {df['Flow Bytes/s'].mean():.1f}")
    print(f"Avg IAT Std:  {df['Flow IAT Std'].mean():.4f}  (0 = only 2 packet/flow)")
    print(f"Zero IAT Std: {(df['Flow IAT Std'] == 0).sum()} / {len(df)} flows")

    return df


# =========================
# CLI
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PCAP -> CSV"
    )
    parser.add_argument(
        "--pcap",
        default="traffic2.pcap",
        help="Input PCAP file (default: traffic2.pcap)"
    )
    parser.add_argument(
        "--csv",
        default="data.csv",
        help="Output CSV file (default: data.csv)"
    )

    args = parser.parse_args()

    pcap_to_csv(args.pcap, args.csv)