"""
Seed stability analysis for GraphSAGE model.

Runs the same configuration multiple times with different random seeds
to measure how stable the model is across different initializations.

Usage:
    python seed_stability.py              # default 10 seeds
    python seed_stability.py --runs 20   # custom number of runs
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv

from config import validate
from graph_builder import build_graph_splits, inverse_target_scaler


# =========================
# MODEL (same as train_gnn.py)
# =========================
class GraphSAGEModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=3, dropout=0.3, use_batchnorm=True):
        super().__init__()

        self.dropout       = dropout
        self.use_batchnorm = use_batchnorm

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            if self.use_batchnorm:
                x = bn(x)
            x = F.relu(x)
            if i < len(self.convs) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x)


# =========================
# HELPERS
# =========================
def compute_loss(pred, y, mask):
    return F.mse_loss(pred[mask], y[mask])


def compute_metrics(pred, y, mask, scaler):
    pred_orig = inverse_target_scaler(pred[mask], scaler)
    y_orig    = inverse_target_scaler(y[mask],    scaler)
    mae       = torch.mean(torch.abs(pred_orig - y_orig)).item()
    rmse      = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2)).item()
    return mae, rmse


# =========================
# SINGLE SEED RUN
# =========================
def run_with_seed(seed, train_data, val_data, test_data, target_scaler,
                  config: dict, checkpoint_path="stability_best.pt"):
    """Train and evaluate with a specific random seed."""

    torch.manual_seed(seed)

    model     = GraphSAGEModel(
        in_channels     = train_data.num_node_features,
        hidden_channels = config["hidden_channels"],
        out_channels    = 1,
        num_layers      = config["num_layers"],
        dropout         = config["dropout"],
        use_batchnorm   = config["use_batchnorm"],
    )
    base_lr       = config["lr"]
    warmup_epochs = config.get("warmup_epochs", 100)

    # Start with very small lr — warmup will increase it gradually
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = base_lr / warmup_epochs,
        weight_decay = config["weight_decay"],
    )

    # min_lr raised to 1e-5 to prevent lr collapsing near-zero
    # which caused premature early stopping for bad seeds (e.g. seed=256)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode     = "min",
        factor   = 0.5,
        patience = 50,
        min_lr   = 1e-5,
    )

    best_val_loss    = float("inf")
    patience_counter = 0

    for epoch in range(1, config["epochs"] + 1):

        # Warmup: linearly increase lr from ~0 to base_lr over warmup_epochs
        if epoch <= warmup_epochs:
            warmup_lr = base_lr * epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        # Train
        model.train()
        optimizer.zero_grad()
        out  = model(train_data.x, train_data.edge_index)
        loss = compute_loss(out, train_data.y, train_data.train_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),
                                       max_norm=config["grad_clip"])
        optimizer.step()

        # Validate
        model.eval()
        with torch.no_grad():
            val_out  = model(val_data.x, val_data.edge_index)
            val_loss = compute_loss(val_out, val_data.y,
                                    val_data.train_mask).item()

        # Only step scheduler after warmup is complete
        if epoch > warmup_epochs:
            scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1

        if patience_counter >= config["patience"]:
            break

    # Reload best checkpoint and evaluate
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.eval()

    with torch.no_grad():
        test_out          = model(test_data.x, test_data.edge_index)
        test_mae, test_rmse = compute_metrics(
            test_out, test_data.y, test_data.train_mask, target_scaler
        )
        val_mae, val_rmse = compute_metrics(
            model(val_data.x, val_data.edge_index),
            val_data.y, val_data.train_mask, target_scaler
        )

    return {
        "seed":      seed,
        "val_mae":   val_mae,
        "val_rmse":  val_rmse,
        "test_mae":  test_mae,
        "test_rmse": test_rmse,
        "stopped_epoch": epoch,
    }


# =========================
# STABILITY REPORT
# =========================
def print_report(results: list, metric: str = "test_mae"):
    values = [r[metric] for r in results]
    mean   = np.mean(values)
    std    = np.std(values)
    min_v  = np.min(values)
    max_v  = np.max(values)
    cv     = (std / mean) * 100  # coefficient of variation

    print(f"\n{'='*55}")
    print(f"SEED STABILITY REPORT  ({metric})")
    print(f"{'='*55}")
    print(f"  Runs:   {len(results)}")
    print(f"  Mean:   {mean:.4f}")
    print(f"  Std:    {std:.4f}")
    print(f"  Min:    {min_v:.4f}  (seed={results[np.argmin(values)]['seed']})")
    print(f"  Max:    {max_v:.4f}  (seed={results[np.argmax(values)]['seed']})")
    print(f"  CV:     {cv:.1f}%  (std/mean — lower is more stable)")
    print(f"\n  Per-seed results:")
    print(f"  {'Seed':>6}  {'Val MAE':>9}  {'Test MAE':>10}  {'Test RMSE':>11}  {'Epoch':>6}")
    print(f"  {'-'*50}")
    for r in sorted(results, key=lambda x: x["seed"]):
        print(f"  {r['seed']:>6}  {r['val_mae']:>9.4f}  "
              f"{r['test_mae']:>10.4f}  {r['test_rmse']:>11.4f}  "
              f"{r['stopped_epoch']:>6}")

    print(f"\n  Stability assessment:")
    if cv < 5:
        print(f"  CV {cv:.1f}% → Excellent — results are highly consistent")
    elif cv < 15:
        print(f"  CV {cv:.1f}% → Good — minor seed sensitivity")
    elif cv < 30:
        print(f"  CV {cv:.1f}% → Moderate — consider averaging over seeds")
    else:
        print(f"  CV {cv:.1f}% → High sensitivity — model is unstable, "
              f"investigate architecture or data")
    print(f"{'='*55}")


# =========================
# MAIN
# =========================
def run_stability(n_runs: int = 10, output_csv: str = "stability_results.csv"):

    data_path = validate()
    print(f"Active dataset: {data_path}")
    print("Loading graphs...")

    train_data, val_data, test_data, _, _, _, target_scaler = \
        build_graph_splits(data_path)

    # Mirror these from train_gnn.py
    config = {
        "hidden_channels": 64,
        "num_layers":      1,
        "dropout":         0.1,
        "lr":              0.005,
        "weight_decay":    0.0001,
        "grad_clip":       0.5,
        "use_batchnorm":   True,
        "epochs":          10000,
        "patience":        150,
        "warmup_epochs":   10,
    }

    print(f"\nConfig: {config}")
    print(f"Running {n_runs} seeds...\n")

    seeds   = [0, 7, 42, 99, 123, 256, 512, 1024, 2026, 9999][:n_runs]
    results = []

    for i, seed in enumerate(seeds, 1):
        print(f"[{i:02d}/{n_runs}] seed={seed}", end=" ... ", flush=True)
        result = run_with_seed(
            seed, train_data, val_data, test_data,
            target_scaler, config
        )
        results.append(result)
        print(f"val_mae={result['val_mae']:.4f}  "
              f"test_mae={result['test_mae']:.4f}")

    # Print report
    print_report(results, metric="test_mae")

    # Save CSV
    output_path = Path(__file__).parent / output_csv
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")

    # Cleanup
    import os
    if os.path.exists("stability_best.pt"):
        os.remove("stability_best.pt")


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Seed stability analysis for GraphSAGE"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of seeds to test (max 10, default: 10)"
    )
    parser.add_argument(
        "--output",
        default="stability_results.csv",
        help="Output CSV filename (default: stability_results.csv)"
    )
    args = parser.parse_args()

    run_stability(n_runs=min(args.runs, 10), output_csv=args.output)