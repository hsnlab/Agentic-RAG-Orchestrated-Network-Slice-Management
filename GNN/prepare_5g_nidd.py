"""
prepare_5g_nidd.py
==================
Benign CICFlowMeter flows from the 5G-NIDD captures (Samarakoon et al.,
arXiv 2212.01298; https://etsin.fairdata.fi/dataset/9d13ef28-2ca7-44b0-9950-225359afac65),
for datasets.py's "5g-nidd".

5G-NIDD publishes Argus flows; we re-run CICFlowMeter on its GTP-removed
captures (BS1_GTP_removed.zip, "BS2 GTP removed.zip") so the flows have
the same features as our other datasets. Every capture is one attack
session (one per base station) with the real users' phones generating
benign traffic throughout (paper, Sec. III-B and V-A), so the benign flows
are the ones that touch neither the attack target nor an attacker.

Neither IP is in the dataset's README; from the flows:
  - Target: 10.41.150.68 (the MEC server) - the destination of nearly all
    flows in every DoS capture, absent from the attack-free SSH captures.
  - Attackers: the Raspberry Pis sit behind 5G modems, so they get UE
    addresses (10.155.15.x) that change between sessions and belong to
    benign phones in other sessions - a fixed attacker list would drop
    real users. So per capture: whoever sent a flow to the target in that
    capture (one IP per capture; two in UDPflood_BS1, which also recorded
    BS2's attacker). Benign phones never contact the target.
Dropped per capture: flows to/from the target and all flows of that
capture's attackers. The ICMP flood leaves no flows (CICFlowMeter builds
TCP/UDP flows only). Some sessions were recorded at both base stations
(UDPflood: 66k shared flows), so flows with the same 5-tuple and timestamp
are kept once.

Steps (each skipped when its output already exists):
  1. .pcapng -> .pcap (CICFlowMeter's file check accepts classic pcap only)
  2. CICFlowMeter (the official Java one, ahlashkari/CICFlowMeter, built
     with installDist) on every capture
  3. merge, tag the capture and base station, keep the benign flows

    python prepare_5g_nidd.py --pcap-dir <data>/5g-nidd/pcap \
        --work-dir <data>/5g-nidd/work \
        --cfm <CICFlowMeter>/build/install/CICFlowMeter/bin/cfm.bat \
        --java-home <JDK 8> --out ../5g_nidd_benign.csv
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

import pandas as pd


def pcapng_to_pcap(src: Path, dst: Path):
    """Stream the packets of a pcapng into a classic pcap, unchanged (one
    link type - the captures have a single interface)."""
    from scapy.utils import RawPcapNgReader, RawPcapWriter
    reader = RawPcapNgReader(str(src))
    tmp = dst.with_suffix(".part")
    writer, linktype, n = None, None, 0
    for pkt, meta in reader:
        lt = meta.linktype  # interface blocks are read lazily, so per packet
        if writer is None:
            linktype = lt
            writer = RawPcapWriter(str(tmp), linktype=lt, nano=False, sync=False)
            writer.write_header(None)  # write_packet doesn't write the global header
        elif lt != linktype:
            raise ValueError(f"{src.name}: link types {linktype} and {lt}, can't write one pcap")
        sec, usec = divmod(((meta.tshigh << 32) | meta.tslow) * 1_000_000 // meta.tsresol, 1_000_000)
        writer.write_packet(pkt, sec=sec, usec=usec, caplen=len(pkt), wirelen=meta.wirelen)
        n += 1
    writer.close()
    reader.close()
    tmp.replace(dst)
    print(f"  {src.name}: {n} packets -> {dst.name}")


def run_cicflowmeter(cfm: Path, java_home: Path, pcap_dir: Path, out_dir: Path):
    env = dict(os.environ, JAVA_HOME=str(java_home),
               # English month/AM-PM names in the Timestamp column
               CFM_OPTS="-Duser.language=en -Duser.country=US")
    out_dir.mkdir(parents=True, exist_ok=True)
    # cfm.bat resolves ../lib/native against its own folder
    subprocess.run([str(cfm), str(pcap_dir), str(out_dir)], cwd=cfm.parent, env=env, check=True)


TARGET = "10.41.150.68"
FLOW_KEY = ["Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp"]


def benign_flows(flow_dir: Path, target: str = TARGET) -> pd.DataFrame:
    frames, total = [], 0
    for csv in sorted(flow_dir.glob("*.csv")):
        df = pd.read_csv(csv, low_memory=False)
        df.columns = df.columns.str.strip()
        name = re.sub(r"\.pcap.*$", "", csv.name)
        src, dst = df["Src IP"], df["Dst IP"]
        attackers = set(src[dst.eq(target)])
        attack = src.eq(target) | dst.eq(target) | src.isin(attackers) | dst.isin(attackers)
        print(f"  {name:<22} {len(df):>7} flows, attackers {sorted(attackers) or '-'}: "
              f"{int((~attack).sum())} benign")
        df = df[~attack].copy()
        df["Capture"] = name
        df["Base Station"] = "BS1" if "BS1" in name else "BS2"
        frames.append(df)
        total += len(attack)
    benign = pd.concat(frames, ignore_index=True)
    n = len(benign)
    benign = benign.drop_duplicates(FLOW_KEY)
    print(f"{total} flows in {len(frames)} captures -> {n} benign, {len(benign)} after dropping "
          f"{n - len(benign)} recorded at both base stations")
    benign["Label"] = "Benign"
    return benign


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pcap-dir", type=Path, required=True, help="Where the zips were extracted (searched recursively).")
    p.add_argument("--work-dir", type=Path, required=True, help="Converted pcaps and CICFlowMeter CSVs go here.")
    p.add_argument("--cfm", type=Path, required=True, help="CICFlowMeter's bin/cfm.bat (or bin/cfm).")
    p.add_argument("--java-home", type=Path, required=True, help="A Java 8 JDK/JRE, 64-bit.")
    p.add_argument("--target", default=TARGET, help="The attacked server's IP.")
    p.add_argument("--out", type=Path, help="Benign flows CSV (leave out to stop after CICFlowMeter).")
    args = p.parse_args()

    pcap_dir, flow_dir = args.work_dir / "pcap", args.work_dir / "flows"
    pcap_dir.mkdir(parents=True, exist_ok=True)
    print("1. pcapng -> pcap")
    for src in sorted(args.pcap_dir.rglob("*.pcapng")):
        dst = pcap_dir / (src.stem + ".pcap")
        if not dst.exists():
            pcapng_to_pcap(src, dst)
    print("2. CICFlowMeter")
    if not any(flow_dir.glob("*.csv")):
        run_cicflowmeter(args.cfm, args.java_home, pcap_dir, flow_dir)
    if not args.out:
        print(f"Flows in {flow_dir}; rerun with --out for the benign CSV.")
        raise SystemExit
    print("3. benign flows")
    benign = benign_flows(flow_dir, args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    benign.to_csv(args.out, index=False)
    print(f"Wrote {len(benign)} benign flows to {args.out}")
