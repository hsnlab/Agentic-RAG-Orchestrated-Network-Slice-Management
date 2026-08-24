import argparse
import numpy as np
import pandas as pd


def convert_ns3_to_pipeline(input_path: str, output_path: str):
    df = pd.read_csv(input_path)

    required = [
        "generated_flow_id",
        "iot_node",
        "gateway_ip",
        "protocol",
        "profile",
        "slice_label",
        "packet_size_bytes",
        "data_rate_bps",
        "on_mean_s",
        "off_mean_s",
        "duration_s",
        "start_s",
        "source_port",
        "destination_port",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing ns-3 columns: {missing}")

    out = pd.DataFrame()

    # ------------------------------------------------------------
    # Identity / topology
    # ------------------------------------------------------------

    out["Source IP"] = df["iot_node"].apply(
        lambda x: f"10.1.{int(x) + 1}.1"
    )

    out["Destination IP"] = df["gateway_ip"]

    out["Protocol"] = (
        df["protocol"]
        .astype(str)
        .str.upper()
        .map({
            "TCP": 6,
            "UDP": 17,
        })
        .fillna(0)
        .astype(int)
    )

    out["Source Port"] = df["source_port"]
    out["Destination Port"] = df["destination_port"]

    # ------------------------------------------------------------
    # Time
    # ------------------------------------------------------------

    # A pipeline Timestamp kell, mert clean_data() idő szerint rendezi
    # a flow-kat.
    base_time = pd.Timestamp("2026-01-01 00:00:00")

    out["Timestamp"] = (
        base_time
        + pd.to_timedelta(df["start_s"], unit="s")
    )

    # ------------------------------------------------------------
    # Basic flow statistics
    # ------------------------------------------------------------

    out["Flow Duration"] = df["duration_s"]

    out["Flow Bytes/s"] = (
        df["data_rate_bps"] / 8.0
    )

    out["Flow Packets/s"] = (
        df["data_rate_bps"]
        / 8.0
        / df["packet_size_bytes"].replace(0, np.nan)
    ).fillna(0)

    # ------------------------------------------------------------
    # Packet statistics
    # ------------------------------------------------------------

    out["Pkt Len Mean"] = df["packet_size_bytes"]

    # Synthetic traffic: packet size is fixed per generated flow.
    out["Pkt Len Std"] = 0.0
    out["Pkt Len Var"] = 0.0

    # Approximate total bytes in the flow.
    total_bytes = (
        df["data_rate_bps"]
        / 8.0
        * df["duration_s"]
    )

    out["TotLen Fwd Pkts"] = total_bytes
    out["TotLen Bwd Pkts"] = 0.0

    # ------------------------------------------------------------
    # Inter-arrival statistics
    # ------------------------------------------------------------

    # Approximate packet interval from packet rate.
    packet_rate = out["Flow Packets/s"].replace(0, np.nan)

    iat = (
        1.0 / packet_rate
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    out["Flow IAT Mean"] = iat
    out["Flow IAT Std"] = 0.0

    out["Bwd IAT Mean"] = 0.0
    out["Bwd IAT Std"] = 0.0

    # ------------------------------------------------------------
    # Active / idle
    # ------------------------------------------------------------

    out["Active Mean"] = df["on_mean_s"]
    out["Active Std"] = 0.0

    out["Idle Mean"] = df["off_mean_s"]
    out["Idle Std"] = 0.0

    # ------------------------------------------------------------
    # Preserve ns-3 information
    # ------------------------------------------------------------

    # Ezeket a pipeline nem használja feature-ként,
    # de hasznosak debugginghoz.
    out["ns3_flow_id"] = df["generated_flow_id"]
    out["ns3_iot_node"] = df["iot_node"]
    out["profile"] = df["profile"]
    out["Slice"] = df["slice_label"]

    # ------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.fillna(0)

    out.to_csv(output_path, index=False)

    print(f"Converted {len(out)} flows")
    print(f"Output: {output_path}")
    print()
    print("Slice distribution:")

    if "slice_label" in out.columns:
        print(out["slice_label"].value_counts())
    elif "Slice" in out.columns:
        print(out["Slice"].value_counts())
    else:
        print("No slice column in output.")
    print()
    print("Columns:")
    for col in out.columns:
        print(f"  {col}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input",
        nargs="?",
        default="iot_generated_flows.csv"
    )

    parser.add_argument(
        "output",
        nargs="?",
        default="iot_flows.csv"
    )

    args = parser.parse_args()

    convert_ns3_to_pipeline(
        args.input,
        args.output
    )