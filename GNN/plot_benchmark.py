"""
plot_benchmark.py
=================
Figures of the GNN comparison from benchmark.py's results
(outputs/benchmark/<dataset>_stride<N>.json). Only the graph models are
plotted - GraphSAGE, AHSTGNN, the NetFlow masked graph autoencoder and the
fused GNN+LSTM at each consistency weight; the non-graph baselines are left
out, except as a dashed reference line in the MAE figure (persistence or
historical mean, whichever is better; --no-baseline drops it). Bars are the
mean over seeds, error bars one standard deviation.

    python plot_benchmark.py                      # every dataset in outputs/benchmark
    python plot_benchmark.py --dataset 5g-cgad 5g-nidd --format png

Writes to outputs/benchmark/plots/:
  mae            served MAE (log1p) per dataset
  r2             R^2 (log1p) per dataset
  inconsistent   share of predictions breaking the moment constraints
  zero           share of all-zero predictions, against the ground truth
  tradeoff       MAE against inconsistent %, per dataset
  per_target     MAE per target, per dataset (heatmap)
  lambda         the fused model's consistency weight: MAE change, inconsistent %, slice accuracy
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gnn_config

BENCH_DIR = gnn_config.OUTPUT_DIR / "benchmark"
DATASET_ORDER = ["variot", "5g-cgad", "5g-nidd"]
DATASET_NAMES = {"variot": "VARIoT", "5g-cgad": "5G-CGAD", "5g-nidd": "5G-NIDD"}

# benchmark.py row label -> (short name, colour, hatch). Categorical slots in
# fixed order; the fused model's weights are one violet family, light to
# dark with growing lambda, plus hatching so they don't rely on shade alone.
GNN_ROWS = {
    "GraphSAGE, no LSTM": ("GraphSAGE", "#1baf7a", ""),
    "AHSTGNN (Wang et al. 2023), adapted": ("AHSTGNN", "#2a78d6", ""),
    "NetFlow masked graph autoencoder (2026), re-implemented": ("NetFlow MGAE", "#eb6834", ""),
}
FUSED = re.compile(r"Fused GNN\+LSTM \(two-stage\), lambda=(.+)")
FUSED_SHADES = ["#a89ef0", "#6250d6", "#3a2c94", "#231a5e"]
FUSED_HATCHES = ["", "//", "xx", ".."]
BASELINES = ["Persistence", "Historical mean"]

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHORT_TARGETS = {"TotLen Fwd Pkts": "Fwd bytes", "TotLen Bwd Pkts": "Bwd bytes",
                 "Flow IAT Mean": "IAT mean", "Flow IAT Std": "IAT std",
                 "Pkt Len Mean": "Pkt len mean", "Pkt Len Std": "Pkt len std",
                 "Pkt Len Var": "Pkt len var"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(names):
    """{dataset: json} in DATASET_ORDER, newest file per dataset."""
    found = {}
    for path in sorted(BENCH_DIR.glob("*_stride*.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(path.read_text(encoding="utf-8"))
        found[d["dataset"]] = d
    if names:
        missing = [n for n in names if n not in found]
        if missing:
            raise SystemExit(f"no results for {missing} in {BENCH_DIR}")
        found = {n: found[n] for n in names}
    order = [n for n in DATASET_ORDER if n in found] + sorted(set(found) - set(DATASET_ORDER))
    return {n: found[n] for n in order}


def models(rows):
    """[(row label, short name, colour, hatch)] of the graph models present."""
    out = [(label, *spec) for label, spec in GNN_ROWS.items() if label in rows]
    fused = sorted(((float(m.group(1)), label) for label in rows if (m := FUSED.match(label))))
    for i, (weight, label) in enumerate(fused):
        out.append((label, f"Fused, λ={weight:g}", FUSED_SHADES[min(i, 3)], FUSED_HATCHES[min(i, 3)]))
    return out


def stat(runs, key):
    vals = np.array([r[key] for r in runs], dtype=float)
    return vals.mean(), (vals.std() if len(vals) > 1 else 0.0)


def bars(ax, rows, key, fmt="{:.3f}", scale=1.0):
    ms = models(rows)
    x = np.arange(len(ms))
    means, stds = zip(*(stat(rows[label], key) for label, *_ in ms))
    means, stds = np.array(means) * scale, np.array(stds) * scale
    for i, (_, name, colour, hatch) in enumerate(ms):
        ax.bar(x[i], means[i], 0.72, yerr=stds[i], color=colour, hatch=hatch, edgecolor="white",
               linewidth=0.8, error_kw={"elinewidth": 0.8, "capsize": 2.5, "ecolor": INK_2})
    # Values under the axis labels, so they never collide with error bars
    # or reference lines.
    for i, m in enumerate(means):
        ax.annotate(fmt.format(m), (x[i], 0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7, color="white",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc=ms[i][2], ec="none"))
    ax.set_xticks(x, [name for _, name, *_ in ms], rotation=35, ha="right")
    ax.set_xlim(-0.6, len(ms) - 0.4)
    return means, stds


def save(fig, out_dir, name, formats):
    for f in formats:
        fig.savefig(out_dir / f"{name}.{f}")
    plt.close(fig)
    print(f"  {name}: " + ", ".join(str(out_dir / f"{name}.{f}") for f in formats))


def ref_line(ax, value, text):
    """Dashed reference line, labelled inside the panel at its left end."""
    ax.axhline(value, color=INK_2, linestyle="--", linewidth=1)
    ax.annotate(text, (0, value), xycoords=("axes fraction", "data"), xytext=(3, 2),
                textcoords="offset points", ha="left", va="bottom", fontsize=7, color=INK_2,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8)
                ).set_in_layout(False)


def panels(data, title, ylabel):
    fig, axes = plt.subplots(1, len(data), figsize=(3.3 * len(data), 3.6), squeeze=False,
                             layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    for ax, (name, d) in zip(axes[0], data.items()):
        ax.set_title(f"{DATASET_NAMES.get(name, name)}  ({d['horizon_seconds']:g} s horizon)",
                     loc="left", color=INK)
    axes[0][0].set_ylabel(ylabel)
    return fig, axes[0]


def plot_mae(data, out, formats, baseline):
    fig, axes = panels(data, "Served MAE (log1p) - lower is better", "MAE")
    for ax, d in zip(axes, data.values()):
        means, stds = bars(ax, d["rows"], "mae")
        lo = (means - stds).min()
        if baseline:
            base = [(stat(d["rows"][b], "mae")[0], b) for b in BASELINES if b in d["rows"]]
            if base:
                value, label = min(base)
                ref_line(ax, value, f"{label} {value:.3f}")
                lo = min(lo, value)
        # Zoom in: the differences are small next to the values themselves
        # (room at the bottom for the value labels).
        hi = max((means + stds).max(), lo)
        ax.set_ylim(max(0, lo - (hi - lo) * 0.6), hi + (hi - lo) * 0.15)
    save(fig, out, "mae", formats)


def plot_simple(data, out, formats, key, name, title, ylabel, fmt, scale=1.0, truth=False):
    fig, axes = panels(data, title, ylabel)
    for ax, d in zip(axes, data.values()):
        means, _ = bars(ax, d["rows"], key, fmt, scale)
        if truth:
            ref_line(ax, d["truth_zero_pct"], f"ground truth {d['truth_zero_pct']:.1f}%")
        if (means >= 0).all():
            ax.set_ylim(bottom=0)  # error bars of shares near 0 would reach below it
    save(fig, out, name, formats)


def plot_tradeoff(data, out, formats):
    fig, axes = panels(data, "Accuracy against consistency - lower left is better",
                       "Inconsistent predictions (%)")
    for ax, d in zip(axes, data.values()):
        ax.grid(True, axis="both")
        ax.margins(x=0.25, y=0.1)
        points = []
        for label, short, colour, _ in models(d["rows"]):
            (mx, sx), (my, sy) = stat(d["rows"][label], "mae"), stat(d["rows"][label], "inconsistent_pct")
            ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt="o", ms=7, color=colour, mec="white", mew=1.5,
                        elinewidth=0.8, ecolor=colour, capsize=2, alpha=0.9)
            points.append((my, mx, short))
        # Labels top to bottom, nudged apart vertically where points crowd.
        y_lo, y_hi = ax.get_ylim()
        x_lo, x_hi = ax.get_xlim()
        # Labels right of their point, pushed down where points crowd, each
        # joined to its point by a leader line.
        last = None
        for my, mx, short in sorted(points, reverse=True):
            y = my if last is None else min(my, last - (y_hi - y_lo) * 0.08)
            x = mx + (x_hi - x_lo) * 0.06
            ax.annotate(short, (mx, my), xytext=(x, y), fontsize=7, color=INK, ha="left",
                        va="center", annotation_clip=False,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8),
                        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6, shrinkA=0, shrinkB=4))
            last = y
        ax.set_xlabel("Served MAE (log1p)")
    save(fig, out, "tradeoff", formats)


def plot_per_target(data, out, formats):
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 3.2), squeeze=False,
                             layout="constrained")
    fig.suptitle("MAE per target (log1p) - darker is worse within each dataset", x=0.01, ha="left",
                 fontsize=11, color=INK)
    for i, (ax, (name, d)) in enumerate(zip(axes[0], data.items())):
        ms = models(d["rows"])
        targets = list(d["rows"][ms[0][0]][0]["mae_per_target"])
        m = np.array([[np.mean([r["mae_per_target"][t] for r in d["rows"][label]]) for t in targets]
                      for label, *_ in ms])
        # Colour per column (target): each target has its own scale.
        rel = (m - m.min(0)) / np.maximum(m.max(0) - m.min(0), 1e-12)
        ax.imshow(rel, cmap="Blues", vmin=-0.15, vmax=1.15, aspect="auto")
        for r in range(m.shape[0]):
            for c in range(m.shape[1]):
                ax.text(c, r, f"{m[r, c]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if rel[r, c] > 0.6 else INK)
        ax.set_xticks(range(len(targets)), [SHORT_TARGETS.get(t, t) for t in targets],
                      rotation=40, ha="right")
        ax.set_yticks(range(len(ms)), [s for _, s, *_ in ms] if i == 0 else [])
        ax.grid(False)
        ax.tick_params(length=0)
        ax.set_title(DATASET_NAMES.get(name, name), loc="left", color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, out, "per_target", formats)


def plot_lambda(data, out, formats):
    colours = ["#2a78d6", "#eb6834", "#1baf7a"]
    markers = ["o", "s", "^"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), layout="constrained")
    fig.suptitle("Fused GNN+LSTM: effect of the consistency weight λ", x=0.01, ha="left",
                 fontsize=11, color=INK)
    for k, (name, d) in enumerate(data.items()):
        fused = sorted((float(m.group(1)), label) for label in d["rows"] if (m := FUSED.match(label)))
        if not fused:
            continue
        w = [f"{x:g}" for x, _ in fused]
        mae = np.array([stat(d["rows"][label], "mae")[0] for _, label in fused])
        inc = [stat(d["rows"][label], "inconsistent_pct") for _, label in fused]
        acc = [stat(d["rows"][label], "slice_acc") for _, label in fused]
        style = dict(color=colours[k % 3], marker=markers[k % 3], ms=7, mec="white", mew=1.5,
                     linewidth=2, label=DATASET_NAMES.get(name, name))
        axes[0].plot(w, 100 * (mae / mae[0] - 1), **style)
        axes[1].errorbar(w, [m for m, _ in inc], yerr=[s for _, s in inc], capsize=2, elinewidth=0.8,
                         **style)
        axes[2].errorbar(w, [100 * m for m, _ in acc], yerr=[100 * s for _, s in acc], capsize=2,
                         elinewidth=0.8, **style)
    axes[0].axhline(0, color=INK_2, linewidth=0.8)
    for ax, title, ylabel in zip(axes, ["MAE change vs. λ=0", "Inconsistent predictions",
                                        "Slice classification accuracy"],
                                 ["%", "%", "%"]):
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("λ")
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, out, "lambda", formats)


def main():
    parser = argparse.ArgumentParser(description="Plot the GNN comparison from benchmark.py's results.")
    parser.add_argument("--dataset", nargs="+", default=None, help="default: every dataset found")
    parser.add_argument("--format", nargs="+", default=["png", "pdf"])
    parser.add_argument("--out-dir", default=str(BENCH_DIR / "plots"))
    parser.add_argument("--no-baseline", action="store_true",
                        help="leave the simple-baseline line out of the MAE figure")
    args = parser.parse_args()

    data = load(args.dataset)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Datasets: {', '.join(data)}")
    plot_mae(data, out, args.format, not args.no_baseline)
    plot_simple(data, out, args.format, "r2", "r2", "R² (log1p) - higher is better", "R²", "{:.3f}")
    plot_simple(data, out, args.format, "inconsistent_pct", "inconsistent",
                "Predictions breaking the moment constraints - lower is better", "%", "{:.1f}")
    plot_simple(data, out, args.format, "zero_pct", "zero",
                "All-zero predictions - closer to the ground truth is better", "%", "{:.1f}", truth=True)
    plot_tradeoff(data, out, args.format)
    plot_per_target(data, out, args.format)
    plot_lambda(data, out, args.format)


if __name__ == "__main__":
    main()
