"""
Batch PCAP -> CSV converter.

Converts all traffic_*.pcap files in the repo root
to individual CSV files in GNN/data_csv/.

Usage:
    python convert_all.py                         # auto-detect all pcap files
    python convert_all.py --pcap_dir /custom/path # custom pcap directory
    python convert_all.py --csv_dir /custom/path  # custom csv output directory
"""

import argparse
import sys
from pathlib import Path

# Add GNN directory to path so pcap_to_csv can be imported
sys.path.append(str(Path(__file__).parent))
from pcap_to_csv import pcap_to_csv


def convert_all(pcap_dir: str, csv_dir: str):
    pcap_dir = Path(pcap_dir)
    csv_dir  = Path(csv_dir)

    # Create output directory if it doesn't exist
    csv_dir.mkdir(parents=True, exist_ok=True)

    # Find all traffic_*.pcap files
    pcap_files = sorted(pcap_dir.glob("traffic_*.pcap"))

    if not pcap_files:
        print(f"No traffic_*.pcap files found in: {pcap_dir.resolve()}")
        return

    print(f"Found {len(pcap_files)} PCAP file(s):")
    for f in pcap_files:
        print(f"  {f.name}")
    print(f"\nOutput directory: {csv_dir.resolve()}\n")

    results = []

    for pcap_path in pcap_files:
        # traffic_AGV_normal.pcap -> AGV_normal.csv
        csv_name = pcap_path.stem.replace("traffic_", "") + ".csv"
        csv_path = csv_dir / csv_name

        print(f"{'='*50}")
        print(f"Converting: {pcap_path.name} -> {csv_name}")
        print(f"{'='*50}")

        try:
            df = pcap_to_csv(str(pcap_path), str(csv_path))
            results.append((pcap_path.name, csv_name, len(df), "OK"))
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append((pcap_path.name, csv_name, 0, f"ERROR: {e}"))

        print()

    # Summary table
    print("="*65)
    print("CONVERSION SUMMARY")
    print("="*65)
    print(f"{'PCAP':<30} {'CSV':<25} {'Flows':>6}  {'Status'}")
    print("-"*65)
    for pcap_name, csv_name, n_flows, status in results:
        print(f"{pcap_name:<30} {csv_name:<25} {n_flows:>6}  {status}")
    print("="*65)
    print(f"\nCSVs saved to: {csv_dir.resolve()}")
    print("Update GNN/config.py -> ACTIVE_CSV to switch dataset.")


if __name__ == "__main__":
    repo_root = Path(__file__).parent.parent
    gnn_dir   = Path(__file__).parent

    parser = argparse.ArgumentParser(
        description="Batch PCAP -> CSV converter for all robot/scenario combinations"
    )
    parser.add_argument(
        "--pcap_dir",
        default=str(repo_root),
        help=f"Directory containing traffic_*.pcap files (default: repo root)"
    )
    parser.add_argument(
        "--csv_dir",
        default=str(gnn_dir / "data_csv"),
        help="Directory to write CSV files into (default: GNN/data_csv/)"
    )

    args = parser.parse_args()
    convert_all(args.pcap_dir, args.csv_dir)