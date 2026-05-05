import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv

from config import validate
from graph_builder import (
    build_graph_splits,
    inverse_target_scaler
)


# =========================
# MODEL
# Flexible num_layers — update after running hparam_sweep.py
# BatchNorm1d applied after each conv layer for training stability.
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

    def forward(self, x, edge_index, edge_weight=None):
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            # SAGEConv does not support edge_weight directly.
            # Apply weights by scaling edge features before aggregation:
            # we pass edge_weight through the data object for reference
            # but aggregation is unweighted at conv level.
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
    pred = pred[mask]
    y    = y[mask]

    pred_orig = inverse_target_scaler(pred, scaler)
    y_orig    = inverse_target_scaler(y,    scaler)

    mae  = torch.mean(torch.abs(pred_orig - y_orig))
    rmse = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2))

    return mae.item(), rmse.item()


# =========================
# TRAIN ONE EPOCH
# =========================
def train_epoch(model, data, optimizer, grad_clip=1.0):
    model.train()
    optimizer.zero_grad()

    out  = model(data.x, data.edge_index)
    loss = compute_loss(out, data.y, data.train_mask)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()

    return loss.item()


# =========================
# EVALUATION
# =========================
@torch.no_grad()
def evaluate(model, data, scaler):
    model.eval()

    out       = model(data.x, data.edge_index)
    loss      = compute_loss(out, data.y, data.train_mask)
    mae, rmse = compute_metrics(out, data.y, data.train_mask, scaler)

    return loss.item(), mae, rmse


# =========================
# TRAINING LOOP (EARLY STOPPING)
# Uses in-memory best state — no temp files written
# =========================
def train_model(model, train_data, val_data, scaler,
                epochs=500, lr=0.001, weight_decay=0.0001,
                patience=50, grad_clip=0.5):
    import copy

    warmup_epochs = 100

    # Start with very small lr — warmup will increase it gradually
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr / warmup_epochs,
                                 weight_decay=weight_decay)

    # min_lr raised to 1e-5 to prevent lr collapsing near-zero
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
    current_lr       = lr / warmup_epochs

    for epoch in range(1, epochs + 1):

        # Warmup: linearly increase lr from ~0 to base_lr
        if epoch <= warmup_epochs:
            warmup_lr = lr * epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        train_loss                  = train_epoch(model, train_data, optimizer, grad_clip=grad_clip)
        val_loss, val_mae, val_rmse = evaluate(model, val_data, scaler)

        # Only step scheduler after warmup
        if epoch > warmup_epochs:
            scheduler.step(val_loss)

        new_lr = optimizer.param_groups[0]["lr"]
        lr_tag = f" | LR: {new_lr:.2e}" if new_lr != current_lr else ""
        current_lr = new_lr

        print(f"Epoch {epoch:03d} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val MAE: {val_mae:.2f} | "
              f"Val RMSE: {val_rmse:.2f}{lr_tag}")

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            best_state       = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model


# =========================
# MAIN RUN
# ⚙️  Update these values based on hparam_sweep.py results
# =========================
def run_training():
    data_path = validate()

    print(f"Active dataset: {data_path}")
    print("Loading graphs...")

    train_data, val_data, test_data, ip_to_idx, node_scaler, edge_scaler, target_scaler = \
        build_graph_splits(data_path)

    print("\nGraph stats:")
    print(f"  Nodes:    {train_data.num_nodes}")
    print(f"  Edges:    {train_data.num_edges}")
    print(f"  Features: {train_data.num_node_features}")

    # Tune these after running hparam_sweep.py
    LR              = 0.0015
    HIDDEN_CHANNELS = 64
    NUM_LAYERS      = 1
    DROPOUT         = 0.1
    WEIGHT_DECAY    = 0.0001
    GRAD_CLIP       = 0.5

    model = GraphSAGEModel(
        in_channels     = train_data.num_node_features,
        hidden_channels = HIDDEN_CHANNELS,
        out_channels    = 1,
        num_layers      = NUM_LAYERS,
        dropout         = DROPOUT,
        use_batchnorm   = True,
    )

    print(f"\nConfig: hidden={HIDDEN_CHANNELS} | layers={NUM_LAYERS} | "
          f"dropout={DROPOUT} | lr={LR} | wd={WEIGHT_DECAY} | grad_clip={GRAD_CLIP}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("\nTraining...")

    model = train_model(
        model, train_data, val_data, target_scaler,
        epochs       = 10000,
        lr           = LR,
        weight_decay = WEIGHT_DECAY,
        patience     = 150,
        grad_clip    = GRAD_CLIP,
    )

    print("\nEvaluating on test set...")
    test_loss, test_mae, test_rmse = evaluate(model, test_data, target_scaler)

    y_all    = inverse_target_scaler(test_data.y, target_scaler)
    y_masked = y_all[test_data.train_mask]
    y_mean   = y_masked.mean().item()
    y_min    = y_masked.min().item()
    y_max    = y_masked.max().item()
    y_std    = y_masked.std().item()

    mae_pct  = (test_mae  / y_mean) * 100 if y_mean > 0 else float("nan")
    rmse_pct = (test_rmse / y_mean) * 100 if y_mean > 0 else float("nan")

    print("\n=== FINAL TEST RESULTS ===")
    print(f"  Dataset:   {data_path}")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test MAE:  {test_mae:.2f} Bytes/s  ({mae_pct:.1f}% of mean)")
    print(f"  Test RMSE: {test_rmse:.2f} Bytes/s  ({rmse_pct:.1f}% of mean)")
    print(f"\n  Target scale (Flow Bytes/s):")
    print(f"    Mean: {y_mean:.2f}")
    print(f"    Std:  {y_std:.2f}")
    print(f"    Min:  {y_min:.2f}")
    print(f"    Max:  {y_max:.2f}")
    print(f"\n  Interpretation:")
    if mae_pct < 5:
        print(f"    MAE {mae_pct:.1f}% of mean → Excellent")
    elif mae_pct < 15:
        print(f"    MAE {mae_pct:.1f}% of mean → Good")
    elif mae_pct < 30:
        print(f"    MAE {mae_pct:.1f}% of mean → Acceptable")
    else:
        print(f"    MAE {mae_pct:.1f}% of mean → Weak — consider more data or tuning")

    # Save trained model and all scalers for orchestration
    print("\nSaving model...")
    torch.save({
        "model_state":    model.state_dict(),
        "model_config": {
            "in_channels":      train_data.num_node_features,
            "hidden_channels":  HIDDEN_CHANNELS,
            "num_layers":       NUM_LAYERS,
            "dropout":          DROPOUT,
            "use_batchnorm":    True,
        },
        "node_scaler":    node_scaler,
        "edge_scaler":    edge_scaler,
        "target_scaler":  target_scaler,
        "ip_to_idx":      ip_to_idx,
    }, "trained_model.pt")
    print("  Saved to: trained_model.pt")


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    run_training()