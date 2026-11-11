"""
datasets.py
============
The flow datasets the benchmark can run on, each with the windowing that
suits its size. Every dataset is a CICFlowMeter export (either column
naming scheme - preprocessing.standardize_column_names maps both), so all
of them go through the same preprocessing, graphs and targets.

Add a dataset by adding an entry to DATASETS. Its fused model needs an
LSTM trained on it first, on the same flows (`python datasets.py` prints
the commands for every dataset):

    python datasets.py export <name> <flows.csv>      # if it filters flows
    python network_traffic_model.py --data <flows.csv> --save-path <lstm_checkpoint>
"""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

import gnn_config

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Dataset:
    name: str
    path: Path
    description: str
    # Flows per graph window, seconds of future traffic each target covers,
    # and flows between window starts (overlapping when < window_size).
    window_size: int
    horizon_seconds: float
    stride: int
    # LSTM the fused model takes its context from - trained on this dataset.
    lstm_checkpoint: Path
    # Flows to or from these IPs are dropped before preprocessing.
    exclude_ips: tuple = field(default=())
    # A NAT address that re-captures UE flows (e.g. a UPF's N6 side): its
    # flows that repeat a UE flow (UE IPs start with ue_prefix) are dropped,
    # so each UE flow is counted once; its other flows stay.
    nat_ip: str | None = None
    ue_prefix: str | None = None
    # Values of the CSV's "Capture" column whose flows are dropped.
    exclude_captures: tuple = field(default=())
    # Share of raw flows preprocessing keeps (duplicates, sparse rows,
    # outliers go), a little under the worst 120-flow stretch of the test
    # period. The orchestrator reads window / keep_ratio raw flows, so a
    # window survives preprocessing.
    keep_ratio: float = 0.9

    @property
    def filters_flows(self) -> bool:
        return bool(self.exclude_ips or self.nat_ip or self.exclude_captures)

    def raw(self) -> pd.DataFrame:
        """The CSV's flows, columns standardized, after exclude_ips and the
        NAT de-duplication - before any preprocessing."""
        from preprocessing import load_data, standardize_column_names
        if not self.path.exists():
            raise FileNotFoundError(f"{self.name}: no data at {self.path}")
        raw = standardize_column_names(load_data(str(self.path)))
        if self.exclude_captures:
            drop = raw["Capture"].isin(self.exclude_captures)
            print(f"[{self.name}] dropping the {int(drop.sum())} flows of captures {list(self.exclude_captures)}")
            raw = raw[~drop]
        if self.exclude_ips:
            keep = ~(raw["Source IP"].isin(self.exclude_ips) | raw["Destination IP"].isin(self.exclude_ips))
            print(f"[{self.name}] dropping {int((~keep).sum())} flows to/from {list(self.exclude_ips)}")
            raw = raw[keep]
        if self.nat_ip:
            raw = drop_nat_duplicates(raw, self.nat_ip, self.ue_prefix, self.name)
        return raw

    def load(self):
        """(flows, pkt_len_max): the preprocessed flows in time order, as the
        GNN and the LSTM see them (fusion.load_canonical_df with slice
        labels), and the largest packet length in the training period (the
        first 80% of those flows, graph_builder's train split) - the flow
        meter bound the consistency constraints use for this capture."""
        from preprocessing import parse_timestamps, preprocess_df
        raw = self.raw()
        df = preprocess_df(raw, filter_outliers=True, include_slice_label=True)

        train_end = pd.Timestamp(df["Timestamp"].iloc[int(len(df) * 0.8)])
        in_train = parse_timestamps(raw["Timestamp"]) < train_end
        pkt_len_max = float(raw.loc[in_train, "Pkt Len Max"].max())
        print(f"[{self.name}] largest packet in the training period (before {train_end}): "
              f"{pkt_len_max:g} B")
        return df, pkt_len_max


def drop_nat_duplicates(raw: pd.DataFrame, nat_ip: str, ue_prefix: str, name: str = "") -> pd.DataFrame:
    """Drop the NAT address's flows that repeat a UE flow: same ports,
    protocol, peer and second, with the NAT address where the UE's was."""
    def side(ip):
        return ip.where(~(ip.eq(nat_ip) | ip.str.startswith(ue_prefix)), "UE")

    key = pd.Series(list(zip(side(raw["Source IP"]), raw["Source Port"], side(raw["Destination IP"]),
                             raw["Destination Port"], raw["Protocol"], raw["Timestamp"])), index=raw.index)
    is_nat = raw["Source IP"].eq(nat_ip) | raw["Destination IP"].eq(nat_ip)
    is_ue = raw["Source IP"].str.startswith(ue_prefix) | raw["Destination IP"].str.startswith(ue_prefix)
    duplicate = is_nat & ~is_ue & key.isin(set(key[is_ue]))
    print(f"[{name}] dropping {int(duplicate.sum())} of the {int(is_nat.sum())} flows of NAT address "
          f"{nat_ip} that repeat a UE flow ({ue_prefix}*)")
    return raw[~duplicate]


DATASETS = {
    d.name: d for d in [
        Dataset(
            name="variot",
            path=ROOT / "Engine" / "iot_flows.csv",
            description="VARIoT legitimate IoT data (Telecom SudParis): 14 smart-home devices on a "
                        "LAN, 2022-11-01..08, 245k flows. Not 5G.",
            window_size=1500, horizon_seconds=600.0, stride=250,
            lstm_checkpoint=gnn_config.OUTPUT_DIR / "lstm_weights.pt",
        ),
        Dataset(
            name="5g-cgad",
            path=ROOT / "benign_labeled.csv",
            description="5G Core GTP-U Attack Dataset, benign flows only: Open5GS + UERANSIM, "
                        "30 UEs (10.45.0.x), 2 h, 9.6k flows before de-duplication.",
            # 2 hours, 4.2k flows after de-duplication and preprocessing:
            # VARIoT's 1500 flows / 600 s would leave no test windows. Bursty
            # traffic makes the purge gap wide; settings whose gap doesn't fit
            # get graph_builder's fallback (few windows). Train/val/test
            # windows of the 4205 flows, purged:
            #   60 flows / 20 s / stride 5  -> 629 / 23 / 49
            #   60 flows / 30 s / stride 5  -> 627 / 14 / 44
            #   80 flows / 20 s / stride 8  -> 391 / 7 / 25
            #   100 flows / 30 s, any stride -> fallback (25 / 3 / 4)
            window_size=60, horizon_seconds=20.0, stride=5,
            lstm_checkpoint=gnn_config.OUTPUT_DIR / "5g-cgad" / "lstm_weights.pt",
            # 10.42.0.64, the UPF's NAT address, is in 73% of the flows; its
            # copies of UE flows go, its own flows stay. Its packets are
            # coalesced segments (multiples of 1348 B, up to 10.8 kB), hence
            # load()'s per-capture packet bound instead of 1460.
            nat_ip="10.42.0.64", ue_prefix="10.45.",
            # Many exact repeats (UERANSIM sessions): 42-60% kept, mean 52%.
            keep_ratio=0.35,
        ),
        Dataset(
            name="5g-nidd",
            path=ROOT / "5g_nidd_benign.csv",
            description="5G-NIDD (Univ. of Oulu, real 5G testbed, 2 base stations), benign flows "
                        "only, re-extracted with CICFlowMeter by prepare_5g_nidd.py: 20 sessions "
                        "of 10-30 min on 2 days (26 and 29 Aug 2022), the SSH captures left out.",
            # 12.3k flows after preprocessing, 128 IPs, no NAT hub; largest
            # training packet 1424 B. Train/val/test windows, purged:
            #   60 flows / 20 s / stride 5   -> 1913 / 147 / 190
            #   100 flows / 30 s / stride 10 -> 946 / 57 / 84
            #   150 flows / 30 s / stride 15 -> 620 / 28 / 49
            #   200 flows / 60 s / stride 20 -> 453 / 5 / 28
            # Same as 5G-CGAD, so the two 5G datasets compare directly.
            window_size=60, horizon_seconds=20.0, stride=5,
            lstm_checkpoint=gnn_config.OUTPUT_DIR / "5g-nidd" / "lstm_weights.pt",
            # The SSH captures were recorded on their own a week later (7 Sep),
            # with other UE addresses (10.155.7.x): kept, they'd be 60% of the
            # test split, all users never seen in training.
            exclude_captures=("SSH_BS1_nogtp", "SSH_BS2_nogtp"),
            # 82-100% kept, mean 91%.
            keep_ratio=0.75,
        ),
    ]
}


def get(name: str) -> Dataset:
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"unknown dataset {name!r} - one of {sorted(DATASETS)}") from None


def training_windows(dataset: str | None = None, data_path: str | None = None,
                     window_size: int | None = None, horizon_seconds: float | None = None,
                     stride: int | None = None) -> dict:
    """The windowed graphs a standalone model (train_ahstgnn.py,
    train_mgae.py) trains on, no LSTM: a DATASETS entry's flows and
    windowing, or a CSV (data_path, default gnn_config's) with
    train_fused.py's windowing. Explicit window settings win. Returns a dict:
    source, window_size, horizon_seconds, stride, train/val/test (graphs),
    frames ((feature_df, target_df) per window, per split), ip_to_idx,
    node/edge/target scalers."""
    from fusion import load_canonical_df
    from graph_builder import build_windowed_graphs_from_df, split_window_pairs

    if dataset:
        d = get(dataset)
        df, _ = d.load()
        defaults, source = (d.window_size, d.horizon_seconds, d.stride), f"dataset {d.name}"
    else:
        df = load_canonical_df(data_path, filter_outliers=True)
        # Just the file name: the checkpoint stores it, and a full path
        # would carry the training machine's folders.
        defaults, source = (1500, 600.0, 250), Path(data_path or gnn_config.DATA_PATH).name
    window_size = window_size or defaults[0]
    horizon_seconds = horizon_seconds or defaults[1]
    stride = stride or defaults[2]
    print(f"=== {source}: window {window_size} flows, horizon {horizon_seconds:g} s, stride {stride}")

    train_g, val_g, test_g, ip_to_idx, ns, es, ts = build_windowed_graphs_from_df(
        df, window_size=window_size, horizon_seconds=horizon_seconds, stride=stride)
    pairs, _, splits = split_window_pairs(df, window_size, horizon_seconds=horizon_seconds, stride=stride)
    return dict(source=source, window_size=window_size, horizon_seconds=horizon_seconds, stride=stride,
                train=train_g, val=val_g, test=test_g,
                frames=tuple([pairs[k] for k in sel] for sel in splits),
                ip_to_idx=ip_to_idx, node_scaler=ns, edge_scaler=es, target_scaler=ts)


def model_dir(dataset: str | None):
    """Where a dataset's trained models go - and where the orchestrator
    looks for them (ORCH_DATASET): outputs/ for VARIoT (and gnn_config's
    CSV), outputs/<dataset>/ for the others."""
    return gnn_config.OUTPUT_DIR if dataset in (None, "variot") else gnn_config.OUTPUT_DIR / dataset


def add_window_args(parser):
    """The data and windowing options train_ahstgnn.py / train_mgae.py share."""
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=None,
                        help="A datasets.py entry (its CSV, filters and windowing). "
                             "Default: --data-path, or gnn_config's CSV.")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--window-size", type=int, default=None, help="default: the dataset's, else 1500")
    parser.add_argument("--horizon-seconds", type=float, default=None, help="default: the dataset's, else 600")
    parser.add_argument("--stride", type=int, default=None, help="default: the dataset's, else 250")


def lstm_commands(dataset: Dataset, lstm_checkpoint) -> str:
    """Shell commands that train the dataset's LSTM on the same flows the
    benchmark uses (exported first when the dataset filters any)."""
    data = dataset.path
    lines = []
    if dataset.filters_flows:
        data = gnn_config.OUTPUT_DIR / dataset.name / "flows.csv"
        lines.append(f"python datasets.py export {dataset.name} \"{data}\"")
    lines.append(f"python network_traffic_model.py --data \"{data}\" --save-path \"{lstm_checkpoint}\"")
    return "\n".join("  " + line for line in lines)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="List the datasets, or export one's filtered flows.")
    sub = parser.add_subparsers(dest="cmd")
    export = sub.add_parser("export", help="Write the flows the benchmark uses (after exclude_ips and "
                                           "the NAT de-duplication) as a CSV, e.g. to train the LSTM on.")
    export.add_argument("dataset", choices=sorted(DATASETS))
    export.add_argument("out")
    args = parser.parse_args()
    if args.cmd == "export":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        flows = get(args.dataset).raw()
        flows.to_csv(out, index=False)
        print(f"Wrote {len(flows)} flows to {out}")
    else:
        for d in DATASETS.values():
            print(f"{d.name}: {d.description}\n  {d.path}\n  window {d.window_size} flows, horizon "
                  f"{d.horizon_seconds:g} s, stride {d.stride}; LSTM {d.lstm_checkpoint}")
            print("  train its LSTM:\n" + lstm_commands(d, d.lstm_checkpoint))
