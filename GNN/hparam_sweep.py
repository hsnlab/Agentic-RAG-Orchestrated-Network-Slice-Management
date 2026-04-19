"""
Hyperparameter sweep for GraphSAGE model.

Searches over: learning rate, hidden dimensions, dropout, num_layers.
Results are saved to sweep_results.csv and printed as a summary table.

Usage:
    python hparam_sweep.py              # full sweep
    python hparam_sweep.py --quick      # small grid for quick testing
"""

import argparse
import csv
import itertools
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv

from config import validate
from graph_builder import build_graph_splits, inverse_target_scaler


# =========================
# FLEXIBLE GRAPHSAGE MODEL
# Parameterized num_layers (previously hardcoded to 3)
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
# LOSS + METRICS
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
# SINGLE RUN
# =========================
def run_single(train_data, val_data, test_data, target_scaler,
               in_channels, hidden_channels, num_layers,
               dropout, lr, weight_decay, grad_clip=1.0,
               use_batchnorm=True,
               epochs=200, patience=20,
               checkpoint_path="sweep_best.pt"):
    """
    Train and evaluate one hyperparameter configuration.
    Returns a dict with val and test metrics.
    """
    torch.manual_seed(42)

    model     = GraphSAGEModel(in_channels, hidden_channels, 1,
                               num_layers=num_layers, dropout=dropout,
                               use_batchnorm=use_batchnorm)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr, weight_decay=weight_decay)
    # Store grad_clip for use in training loop
    _grad_clip = grad_clip

    best_val_loss    = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        optimizer.zero_grad()
        out  = model(train_data.x, train_data.edge_index)
        loss = compute_loss(out, train_data.y, train_data.train_mask)
        loss.backward()
        # Gradient clipping — prevents exploding gradients in deep GNNs
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=_grad_clip)
        optimizer.step()

        # --- Validate ---
        model.eval()
        with torch.no_grad():
            val_out  = model(val_data.x, val_data.edge_index)
            val_loss = compute_loss(val_out, val_data.y,
                                    val_data.train_mask).item()

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    # Reload best checkpoint
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.eval()

    with torch.no_grad():
        val_out              = model(val_data.x,  val_data.edge_index)
        test_out             = model(test_data.x, test_data.edge_index)

        val_mae,  val_rmse  = compute_metrics(val_out,  val_data.y,
                                               val_data.train_mask,  target_scaler)
        test_mae, test_rmse = compute_metrics(test_out, test_data.y,
                                               test_data.train_mask, target_scaler)

    return {
        "val_loss":  best_val_loss,
        "val_mae":   val_mae,
        "val_rmse":  val_rmse,
        "test_mae":  test_mae,
        "test_rmse": test_rmse,
        "stopped_epoch": epoch,
    }


# =========================
# SWEEP GRID
# =========================
FULL_GRID = {
    "lr":             [0.01, 0.001, 0.0001],
    "hidden_channels":[32, 64, 128],
    "num_layers":     [2, 3, 4],
    "dropout":        [0.1, 0.3, 0.5],
    "weight_decay":   [0.0, 1e-4],
    "grad_clip":      [0.5, 1.0],
    "use_batchnorm":  [True, False],
}

QUICK_GRID = {
    "lr":             [0.01, 0.001],
    "hidden_channels":[32, 64],
    "num_layers":     [2, 3],
    "dropout":        [0.1, 0.3],
    "weight_decay":   [0.0, 1e-4],
    "grad_clip":      [1.0],
    "use_batchnorm":  [True, False],
}


# =========================
# MAIN SWEEP
# =========================
def run_sweep(grid: dict, output_csv: str = "sweep_results.csv"):
    data_path = validate()
    print(f"Active dataset: {data_path}")
    print("Loading graphs...")

    train_data, val_data, test_data, _, _, _, target_scaler = \
        build_graph_splits(data_path)

    in_channels = train_data.num_node_features

    # All combinations
    keys   = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    total  = len(combos)

    print(f"\nSweep: {total} combinations\n")

    results = []
    best_val_mae = float("inf")
    best_config  = None

    for i, values in enumerate(combos, 1):
        config = dict(zip(keys, values))

        print(f"[{i:03d}/{total}] lr={config['lr']} | "
              f"hidden={config['hidden_channels']} | "
              f"layers={config['num_layers']} | "
              f"dropout={config['dropout']} | "
              f"wd={config['weight_decay']} | "
              f"bn={config['use_batchnorm']}", end=" ... ", flush=True)

        t0 = time.time()
        metrics = run_single(
            train_data, val_data, test_data, target_scaler,
            in_channels         = in_channels,
            hidden_channels     = config["hidden_channels"],
            num_layers          = config["num_layers"],
            dropout             = config["dropout"],
            lr                  = config["lr"],
            weight_decay        = config["weight_decay"],
            grad_clip           = config["grad_clip"],
            use_batchnorm       = config["use_batchnorm"],
        )
        elapsed = time.time() - t0

        row = {**config, **metrics, "time_s": round(elapsed, 1)}
        results.append(row)

        print(f"val_mae={metrics['val_mae']:.2f}  "
              f"test_mae={metrics['test_mae']:.2f}  "
              f"({elapsed:.1f}s)")

        if metrics["val_mae"] < best_val_mae:
            best_val_mae = metrics["val_mae"]
            best_config  = row

    # Sort by val_mae
    results.sort(key=lambda x: x["val_mae"])

    # Save CSV
    output_path = Path(__file__).parent / output_csv
    fieldnames  = list(results[0].keys())
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Print top 5
    print(f"\n{'='*75}")
    print("TOP 5 CONFIGURATIONS (by val MAE)")
    print(f"{'='*75}")
    print(f"{'lr':>8} {'hidden':>7} {'layers':>7} {'dropout':>8} "
          f"{'wd':>8} {'val_mae':>9} {'test_mae':>10} {'test_rmse':>11}")
    print(f"{'-'*75}")
    for r in results[:5]:
        print(f"{r['lr']:>8} {r['hidden_channels']:>7} {r['num_layers']:>7} "
              f"{r['dropout']:>8} {r['weight_decay']:>8} "
              f"{r['val_mae']:>9.2f} {r['test_mae']:>10.2f} "
              f"{r['test_rmse']:>11.2f}")

    print(f"\n{'='*75}")
    print("BEST CONFIGURATION")
    print(f"{'='*75}")
    for k, v in best_config.items():
        print(f"  {k}: {v}")

    print(f"\nFull results saved to: {output_path}")
    print("Copy the best config into train_gnn.py to use it.")

    # Cleanup temp checkpoint
    if os.path.exists("sweep_best.pt"):
        os.remove("sweep_best.pt")

    return results, best_config


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hyperparameter sweep for GraphSAGE"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller grid for quick testing"
    )
    parser.add_argument(
        "--output",
        default="sweep_results.csv",
        help="Output CSV filename (default: sweep_results.csv)"
    )
    args = parser.parse_args()

    grid = QUICK_GRID if args.quick else FULL_GRID
    run_sweep(grid, output_csv=args.output)