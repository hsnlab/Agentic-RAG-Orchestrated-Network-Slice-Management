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
    4-tuple alapján azonosítja a flow-t:
    (src_ip, dst_ip, protocol, dport)

    Az Engine.py minden csomaghoz véletlenszerű sport-ot generál,
    ezért a sport NEM szerepel a kulcsban – különben minden csomag
    külön flow lenne. A dport stabil (80, 443, 53 stb.).

    Ha a csomag nem IP alapú, None-t ad vissza (kihagyjuk).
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
        # QUIC / HTTP3 megkülönböztetés port alapján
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
# FLOW STATISZTIKA SZÁMÍTÁS
# =========================
def compute_flow_stats(pkts: list, src_ip: str, dst_ip: str, proto: str) -> dict | None:
    """
    Egy (flow_key, időablak) csomaglistából kiszámolja a flow statisztikákat.
    Ha kevesebb mint 2 csomag van, None-t ad vissza.
    """
    if len(pkts) < 2:
        return None

    timestamps = np.array([p[0] for p in pkts])
    sizes      = np.array([p[1] for p in pkts])

    # Időrendbe rendezés
    order      = np.argsort(timestamps)
    timestamps = timestamps[order]
    sizes      = sizes[order]

    # --- Alap metrikák ---
    duration = timestamps[-1] - timestamps[0]
    if duration == 0:
        duration = 1e-6

    total_bytes   = sizes.sum()
    total_packets = len(pkts)

    bytes_per_sec   = total_bytes   / duration
    packets_per_sec = total_packets / duration

    # --- IAT ---
    iats = np.diff(timestamps)

    flow_iat_mean = iats.mean()
    flow_iat_std  = iats.std() if len(iats) > 1 else 0.0
    fwd_iat_mean  = flow_iat_mean   # egyirányú forgalom
    bwd_iat_mean  = 0.0             # Engine.py nem generál visszairányú forgalmat

    # --- Active / Idle periódusok ---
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
# IDŐABLAKOS FLOW AGGREGÁCIÓ
# =========================
def aggregate_flows_windowed(packets, window_sec: float = 30.0) -> list[dict]:
    """
    Packet-lista → flow-lista időablakos aggregációval.

    Minden (src_ip, dst_ip, proto, dport) kombináció csomagjait
    `window_sec` másodperces ablakokra osztja fel. Minden ablak
    egy önálló flow-sorként jelenik meg a CSV-ben.

    Előnyök a teljes-idő aggregációhoz képest:
    - Több sor → több tanítási minta
    - Minden ablakban több csomag → valódi IAT Std értékek
    - Időbeli változás megjelenik a gráfban
    """

    # 1. lépés: csomagok gyűjtése flow_key szerint
    flow_buckets = defaultdict(list)

    for pkt in tqdm(packets, desc="Parsing packets", unit="pkt"):
        key = get_flow_key(pkt)
        if key is None:
            continue
        ts   = float(pkt.time)
        size = len(pkt)
        flow_buckets[key].append((ts, size))

    rows = []

    # 2. lépés: minden flow-t időablakokra vágunk
    for key, pkts in tqdm(flow_buckets.items(), desc="Windowing flows", unit="flow"):
        src_ip, dst_ip, proto, dport = key

        # Időrendbe rendezés
        pkts.sort(key=lambda x: x[0])

        if not pkts:
            continue

        t_start  = pkts[0][0]
        t_end    = pkts[-1][0]
        n_windows = max(1, int((t_end - t_start) / window_sec) + 1)

        # Ablakhatárok
        boundaries = [t_start + i * window_sec for i in range(n_windows + 1)]

        for i in range(len(boundaries) - 1):
            w_start = boundaries[i]
            w_end   = boundaries[i + 1]

            # Az ablakba eső csomagok
            window_pkts = [p for p in pkts if w_start <= p[0] < w_end]

            stats = compute_flow_stats(window_pkts, src_ip, dst_ip, proto)
            if stats is not None:
                rows.append(stats)

    return rows


# =========================
# FŐVONALBELI KONVERZIÓ
# =========================
def pcap_to_csv(pcap_path: str, csv_path: str, window_sec: float = 30.0) -> pd.DataFrame:
    """
    PCAP fájl beolvasása → időablakos flow aggregáció → CSV mentés.

    Args:
        pcap_path:  bemeneti .pcap fájl elérési útja
        csv_path:   kimeneti .csv fájl elérési útja
        window_sec: időablak mérete másodpercben (default: 30)

    Returns:
        df: az elkészített DataFrame
    """
    print(f"Reading PCAP: {pcap_path}")
    packets = rdpcap(pcap_path)
    print(f"  Loaded {len(packets)} packets")

    print(f"Aggregating flows (window={window_sec}s)...")
    rows = aggregate_flows_windowed(packets, window_sec=window_sec)
    print(f"  Extracted {len(rows)} flow-windows (>= 2 packets each)")

    if not rows:
        raise ValueError(
            "No flows extracted. Próbálj kisebb window_sec értéket, "
            "vagy futtasd tovább az Engine.py-t!"
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"Saved to: {csv_path}")

    print(f"\n--- Summary ---")
    print(f"Flow-windows:  {len(df)}")
    print(f"Protocols:     {df['Protocol'].value_counts().to_dict()}")
    print(f"Avg duration:  {df['Flow Duration'].mean():.3f}s")
    print(f"Avg bytes/s:   {df['Flow Bytes/s'].mean():.1f}")
    print(f"Avg IAT Std:   {df['Flow IAT Std'].mean():.4f}  (0 = csak 2 csomag/ablak)")
    print(f"Zero IAT Std:  {(df['Flow IAT Std'] == 0).sum()} / {len(df)} sorok")

    return df


# =========================
# CLI
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PCAP → CSV időablakos flow aggregátor (Engine.py outputhoz)"
    )
    parser.add_argument(
        "--pcap",
        default="traffic2.pcap",
        help="Bemeneti PCAP fájl (default: traffic2.pcap)"
    )
    parser.add_argument(
        "--csv",
        default="data.csv",
        help="Kimeneti CSV fájl (default: data.csv)"
    )
    parser.add_argument(
        "--window",
        type=float,
        default=30.0,
        help="Időablak mérete másodpercben (default: 30)"
    )

    args = parser.parse_args()

    pcap_to_csv(args.pcap, args.csv, window_sec=args.window)