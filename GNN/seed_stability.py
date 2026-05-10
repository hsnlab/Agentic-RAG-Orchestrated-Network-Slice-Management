"""
Seed stability analysis for GraphSAGE model.

Reads model architecture and training config from a trained_model.pt
checkpoint — no manual config duplication needed.

Each seed run re-trains from scratch using the same architecture and
hyperparameters, measuring how stable results are across initializations.

Usage:
    python seed_stability.py
    python seed_stability.py --runs 5
    python seed_stability.py --model path/to/trained_model.pt
    python seed_stability.py --output my_results.csv
"""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv

from config import validate
from graph_builder import build_windowed_graphs, inverse_target_scaler


# =========================
# MODEL
# =========================
class GraphSAGEModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=3, dropout=0.3, use_batchnorm=True):
        super().__init__()

        self.dropout       = dropout
        self.use_batchnorm = use_batchnorm
        self.convs         = nn.ModuleList()
        self.bns           = nn.ModuleList()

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
# CHECKPOINT BETÖLTÉS
# =========================
def load_config_from_checkpoint(model_path: str) -> dict:
    """
    Reads model architecture config and training hyperparameters
    from a trained_model.pt checkpoint.

    Returns a unified config dict used by run_with_seed().
    """
    print(f"Loading config from checkpoint: {model_path}")
    checkpoint = torch.load(model_path, weights_only=False)

    if "model_config" not in checkpoint:
        raise KeyError(
            f"'model_config' not found in checkpoint '{model_path}'. "
            "Re-train the model with train_gnn.py first."
        )

    cfg = checkpoint["model_config"]

    # Training hyperparams: read from checkpoint if saved, else use defaults
    # that match train_gnn.py
    train_cfg = checkpoint.get("train_config", {})

    config = {
        # Architecture — from model_config
        "in_channels":     cfg["in_channels"],
        "hidden_channels": cfg["hidden_channels"],
        "num_layers":      cfg["num_layers"],
        "dropout":         cfg["dropout"],
        "use_batchnorm":   cfg["use_batchnorm"],
        # Window size — from checkpoint if saved
        "window_size":     checkpoint.get("window_size", 1000),
        # Training hyperparams — from train_config if saved, else defaults
        "lr":              train_cfg.get("lr",              0.0015),
        "weight_decay":    train_cfg.get("weight_decay",    0.0001),
        "grad_clip":       train_cfg.get("grad_clip",       0.5),
        "batch_size":      train_cfg.get("batch_size",      16),
        "epochs":          train_cfg.get("epochs",          10000),
        "patience":        train_cfg.get("patience",        150),
        "warmup_epochs":   train_cfg.get("warmup_epochs",   100),
    }

    print(f"  Architecture: hidden={config['hidden_channels']} | "
          f"layers={config['num_layers']} | dropout={config['dropout']} | "
          f"batchnorm={config['use_batchnorm']}")
    print(f"  Training:     lr={config['lr']} | wd={config['weight_decay']} | "
          f"batch={config['batch_size']} | patience={config['patience']} | "
          f"warmup={config['warmup_epochs']}")
    print(f"  Window size:  {config['window_size']}")

    return config


# =========================
# LOSS + METRICS
# =========================
def compute_loss(pred, y, mask):
    return F.mse_loss(pred[mask], y[mask])


@torch.no_grad()
def evaluate(model, graphs, scaler):
    model.eval()
    all_preds, all_true = [], []
    total_loss = 0.0

    for data in graphs:
        out  = model(data.x, data.edge_index)
        loss = compute_loss(out, data.y, data.train_mask)
        total_loss += loss.item()
        all_preds.append(out[data.train_mask])
        all_true.append(data.y[data.train_mask])

    preds     = torch.cat(all_preds)
    true      = torch.cat(all_true)
    pred_orig = inverse_target_scaler(preds, scaler)
    y_orig    = inverse_target_scaler(true,  scaler)
    mae       = torch.mean(torch.abs(pred_orig - y_orig)).item()
    rmse      = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2)).item()
    loss      = total_loss / max(len(graphs), 1)

    return loss, mae, rmse


# =========================
# SINGLE SEED RUN
# =========================
def run_with_seed(seed, train_graphs, val_graphs, test_graphs,
                  target_scaler, config: dict):
    """
    Re-trains the model from scratch with the given seed,
    using architecture and hyperparameters from config.
    """
    torch.manual_seed(seed)

    model = GraphSAGEModel(
        in_channels     = config["in_channels"],
        hidden_channels = config["hidden_channels"],
        out_channels    = 1,
        num_layers      = config["num_layers"],
        dropout         = config["dropout"],
        use_batchnorm   = config["use_batchnorm"],
    )

    loader        = DataLoader(train_graphs,
                               batch_size=config["batch_size"],
                               shuffle=True)
    base_lr       = config["lr"]
    warmup_epochs = config["warmup_epochs"]

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = base_lr / warmup_epochs,
        weight_decay = config["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode     = "min",
        factor   = 0.5,
        patience = 50,
        min_lr   = 1e-5,
    )

    best_val_loss    = float("inf")
    patience_counter = 0
    best_state       = None
    stopped_epoch    = config["epochs"]

    for epoch in range(1, config["epochs"] + 1):

        # Warmup
        if epoch <= warmup_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr * epoch / warmup_epochs

        # Train one epoch
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            out  = model(batch.x, batch.edge_index)
            loss = compute_loss(out, batch.y, batch.train_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           max_norm=config["grad_clip"])
            optimizer.step()

        # Validate
        val_loss, _, _ = evaluate(model, val_graphs, target_scaler)

        if epoch > warmup_epochs:
            scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            best_state       = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        if patience_counter >= config["patience"]:
            stopped_epoch = epoch
            break

    model.load_state_dict(best_state)
    model.eval()

    _, val_mae,  val_rmse  = evaluate(model, val_graphs,  target_scaler)
    _, test_mae, test_rmse = evaluate(model, test_graphs, target_scaler)

    return {
        "seed":          seed,
        "val_mae":       val_mae,
        "val_rmse":      val_rmse,
        "test_mae":      test_mae,
        "test_rmse":     test_rmse,
        "stopped_epoch": stopped_epoch,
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
    cv     = (std / mean) * 100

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
    print(f"  {'Seed':>6}  {'Val MAE':>9}  {'Test MAE':>10}"
          f"  {'Test RMSE':>11}  {'Epoch':>6}")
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
def run_stability(n_runs: int = 10,
                  model_path: str = None,
                  output_csv: str = "stability_results.csv"):

    # Default: trained_model.pt
    if model_path is None:
        model_path = str(Path(__file__).parent / "trained_model.pt")

    if not Path(model_path).exists():
        print(f"Checkpoint not found: {model_path}")
        print("Run 'python train_gnn.py' first.")
        return

    # Config from checkpoint
    config = load_config_from_checkpoint(model_path)

    # Data loading
    data_path = validate()
    print(f"\nActive dataset: {data_path}")
    print("Building windowed graphs...")

    train_graphs, val_graphs, test_graphs, _, _, _, target_scaler = \
        build_windowed_graphs(data_path, window_size=config["window_size"])

    print(f"  Train windows: {len(train_graphs)}")
    print(f"  Val windows:   {len(val_graphs)}")
    print(f"  Test windows:  {len(test_graphs)}")
    print(f"  Nodes/graph:   {train_graphs[0].num_nodes}")
    print(f"  Features:      {train_graphs[0].num_node_features}")

    # Checking: checkpoint in_channels == actual data feature number
    actual_features = train_graphs[0].num_node_features
    if config["in_channels"] != actual_features:
        raise ValueError(
            f"Feature mismatch: checkpoint expects {config['in_channels']} "
            f"input features, but current data has {actual_features}. "
            "Re-train the model on the current dataset."
        )

    print(f"\nRunning {n_runs} seeds...")
    seeds   = [0, 7, 42, 99, 123, 256, 512, 1024, 2026, 9999][:n_runs]
    results = []

    for i, seed in enumerate(seeds, 1):
        print(f"\n[{i:02d}/{n_runs}] seed={seed}", end=" ... ", flush=True)
        result = run_with_seed(
            seed, train_graphs, val_graphs, test_graphs,
            target_scaler, config,
        )
        results.append(result)
        print(f"val_mae={result['val_mae']:.4f}  "
              f"test_mae={result['test_mae']:.4f}  "
              f"epoch={result['stopped_epoch']}")

    print_report(results, metric="test_mae")

    output_path = Path(__file__).parent / output_csv
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to: {output_path}")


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
        "--model",
        default=None,
        help="Path to trained_model.pt checkpoint (default: same folder as this script)"
    )
    parser.add_argument(
        "--output",
        default="stability_results.csv",
        help="Output CSV filename (default: stability_results.csv)"
    )
    args = parser.parse_args()

    run_stability(
        n_runs     = min(args.runs, 10),
        model_path = args.model,
        output_csv = args.output,
    )