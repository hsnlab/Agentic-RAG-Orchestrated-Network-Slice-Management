import copy
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv
from torch_geometric.nn import GATConv
from torch_geometric.loader import DataLoader
from pathlib import Path

from gnn_config import validate
from graph_builder import (
    build_windowed_graphs,
    inverse_target_scaler,
)


def get_device():
    """Pick the best available device. Prefers CUDA, then MPS (Apple Silicon),
    then falls back to CPU. Call once and pass the result around — don't
    re-detect inside tight loops."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    return device


# =========================
# MODEL
# =========================
class GraphSAGEModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=1, dropout=0.1, use_batchnorm=True): #heads=4, for GAT
        super().__init__()

        self.dropout       = dropout
        self.use_batchnorm = use_batchnorm
        self.convs         = nn.ModuleList()
        self.bns           = nn.ModuleList()

        self.convs.append(SAGEConv(in_channels, hidden_channels)) #self.convs.append(GATConv(in_channels, hidden_channels // heads, heads=heads)) 
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels)) #self.convs.append(GATConv(hidden_channels, hidden_channels // heads, heads=heads))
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
    #return F.huber_loss(pred[mask], y[mask], delta= 0.25)
    return F.mse_loss(pred[mask], y[mask])


def compute_metrics(pred, y, mask, scaler):
    pred_orig = inverse_target_scaler(pred[mask], scaler)
    y_orig    = inverse_target_scaler(y[mask],    scaler)
    mae       = torch.mean(torch.abs(pred_orig - y_orig)).item()
    rmse      = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2)).item()
    return mae, rmse


# =========================
# TRAIN ONE EPOCH (DataLoader)
# =========================
def train_epoch(model, loader, optimizer, grad_clip=0.5, device=None):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for batch in loader:
        if device is not None:
            batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index)
        loss = compute_loss(out, batch.y, batch.train_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


# =========================
# EVALUATION (list of graphs)
# =========================
@torch.no_grad()
def evaluate(model, graphs, scaler, device=None):
    model.eval()
    all_preds, all_true = [], []
    total_loss = 0.0

    for data in graphs:
        if device is not None:
            data = data.to(device)
        out  = model(data.x, data.edge_index)
        loss = compute_loss(out, data.y, data.train_mask)
        total_loss += loss.item()

        all_preds.append(out[data.train_mask])
        all_true.append(data.y[data.train_mask])

    preds = torch.cat(all_preds)
    true  = torch.cat(all_true)

    pred_orig = inverse_target_scaler(preds, scaler)
    y_orig    = inverse_target_scaler(true,  scaler)

    mae  = torch.mean(torch.abs(pred_orig - y_orig)).item()
    rmse = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2)).item()
    loss = total_loss / max(len(graphs), 1)

    return loss, mae, rmse


# =========================
# TRAINING LOOP
# =========================
def train_model(model, train_graphs, val_graphs, scaler,
                epochs=10000, lr=0.0015, weight_decay=0.0001,
                patience=150, grad_clip=0.5, batch_size=8, device=None):

    if device is None:
        device = get_device()
    model = model.to(device)

    loader    = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    warmup_epochs = 100

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = lr / warmup_epochs,
        weight_decay = weight_decay,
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
    current_lr       = lr / warmup_epochs

    for epoch in range(1, epochs + 1):

        # Warmup
        if epoch <= warmup_epochs:
            warmup_lr = lr * epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        train_loss              = train_epoch(model, loader, optimizer, grad_clip, device=device)
        val_loss, val_mae, val_rmse = evaluate(model, val_graphs, scaler, device=device)

        if epoch > warmup_epochs:
            scheduler.step(val_loss)

        new_lr = optimizer.param_groups[0]["lr"]
        lr_tag = f" | LR: {new_lr:.2e}" if new_lr != current_lr else ""
        current_lr = new_lr

        print(f"Epoch {epoch:04d} | "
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
            print(f"\nEarly stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model


# =========================
# MAIN RUN
# =========================
def run_training():
    data_path = validate()
    device = get_device()

    print(f"Active dataset: {data_path}")
    print("Building windowed graphs...")

    # Tune window_size based on dataset size
    WINDOW_SIZE =750

    train_graphs, val_graphs, test_graphs, \
    ip_to_idx, node_scaler, edge_scaler, target_scaler = \
        build_windowed_graphs(data_path, window_size=WINDOW_SIZE)

    print(f"\nGraph stats (per window):")
    print(f"  Nodes:    {train_graphs[0].num_nodes}")
    print(f"  Edges:    {train_graphs[0].num_edges}")
    print(f"  Features: {train_graphs[0].num_node_features}")
    print(f"  Train windows: {len(train_graphs)}")
    print(f"  Val windows:   {len(val_graphs)}")
    print(f"  Test windows:  {len(test_graphs)}")

    # Tune these after running hparam_sweep.py
    LR              = 0.0015
    HIDDEN_CHANNELS = 64
    NUM_LAYERS      = 3
    DROPOUT         = 0.3
    WEIGHT_DECAY    = 0.0001
    GRAD_CLIP       = 0.5
    BATCH_SIZE      = 16

    model = GraphSAGEModel(
        in_channels     = train_graphs[0].num_node_features,
        hidden_channels = HIDDEN_CHANNELS,
        out_channels    = 1,
        num_layers      = NUM_LAYERS,
        dropout         = DROPOUT,
        use_batchnorm   = True,
    )

    print(f"\nConfig: hidden={HIDDEN_CHANNELS} | layers={NUM_LAYERS} | "
          f"dropout={DROPOUT} | lr={LR} | wd={WEIGHT_DECAY} | "
          f"batch_size={BATCH_SIZE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("\nTraining...")

    model = train_model(
        model, train_graphs, val_graphs, target_scaler,
        epochs       = 10000,
        lr           = LR,
        weight_decay = WEIGHT_DECAY,
        patience     = 150,
        grad_clip    = GRAD_CLIP,
        batch_size   = BATCH_SIZE,
        device       = device,
    )

    print("\nEvaluating on test set...")
    test_loss, test_mae, test_rmse = evaluate(model, test_graphs, target_scaler, device=device)

    # -------------------------------------------------------
    # Collect ALL test predictions in one pass so we can compute
    # every metric from the same tensors.
    # -------------------------------------------------------
    model.eval()
    all_preds_scaled, all_true_scaled = [], []
    with torch.no_grad():
        for data in test_graphs:
            data = data.to(device)
            out = model(data.x, data.edge_index)
            all_preds_scaled.append(out[data.train_mask])
            all_true_scaled.append(data.y[data.train_mask])

    preds_scaled = torch.cat(all_preds_scaled)   # StandardScaler space
    true_scaled  = torch.cat(all_true_scaled)

    # --- log1p space (undo StandardScaler only, keep log1p)  ---------------
    # Safe cross-run comparison metric: can never overflow, directly comparable
    # across models trained with the same scaler.
    pred_log1p = inverse_target_scaler(preds_scaled, target_scaler, apply_expm1=False)
    true_log1p = inverse_target_scaler(true_scaled,  target_scaler, apply_expm1=False)

    mae_log1p    = torch.mean(torch.abs(pred_log1p - true_log1p)).item()
    rmse_log1p   = torch.sqrt(torch.mean((pred_log1p - true_log1p) ** 2)).item()
    median_log1p = torch.median(torch.abs(pred_log1p - true_log1p)).item()
    ss_res_l     = torch.sum((true_log1p - pred_log1p) ** 2)
    ss_tot_l     = torch.sum((true_log1p - true_log1p.mean()) ** 2)
    r2_log1p     = (1 - ss_res_l / ss_tot_l).item() if ss_tot_l > 0 else float("nan")
    p95_log1p    = torch.quantile(torch.abs(pred_log1p - true_log1p), 0.95).item()

    # --- real Bytes/s space (undo StandardScaler + expm1) ------------------
    # Clip in log1p space before expm1 to guard against extreme predictions
    # blowing up to inf/nan on out-of-distribution test data.
    CLIP = 50.0
    pred_orig = torch.from_numpy(
        __import__("numpy").expm1(torch.clamp(pred_log1p, max=CLIP).double().numpy())
    )
    true_orig = torch.from_numpy(
        __import__("numpy").expm1(torch.clamp(true_log1p, max=CLIP).double().numpy())
    )
    frac_clipped = (pred_log1p > CLIP).float().mean().item()

    mae_orig    = torch.mean(torch.abs(pred_orig - true_orig)).item()
    rmse_orig   = torch.sqrt(torch.mean((pred_orig - true_orig) ** 2)).item()
    median_orig = torch.median(torch.abs(pred_orig - true_orig)).item()
    ss_res_o    = torch.sum((true_orig - pred_orig) ** 2)
    ss_tot_o    = torch.sum((true_orig - true_orig.mean()) ** 2)
    r2_orig     = (1 - ss_res_o / ss_tot_o).item() if ss_tot_o > 0 else float("nan")
    p95_orig    = torch.quantile(torch.abs(pred_orig - true_orig).float(), 0.95).item()
    y_mean      = true_orig.mean().item()
    y_std       = true_orig.std().item()
    y_min       = true_orig.min().item()
    y_max       = true_orig.max().item()

    mae_pct    = (mae_orig  / y_mean) * 100 if y_mean > 0 else float("nan")
    rmse_pct   = (rmse_orig / y_mean) * 100 if y_mean > 0 else float("nan")
    median_pct = (median_orig / y_mean) * 100 if y_mean > 0 else float("nan")

    print("\n=== FINAL TEST RESULTS ===")
    print(f"  Dataset:        {data_path}")
    print(f"  Test Loss:      {test_loss:.4f}  (Huber, scaled space)")

    print(f"\n  -- log1p space (undo scaler only — overflow-safe, best for cross-run comparison) --")
    print(f"  MAE:            {mae_log1p:.4f}")
    print(f"  RMSE:           {rmse_log1p:.4f}")
    print(f"  Median AE:      {median_log1p:.4f}")
    print(f"  R²:             {r2_log1p:.4f}")
    print(f"  P95 error:      {p95_log1p:.4f}")

    print(f"\n  -- Bytes/s (undo scaler + expm1, clipped at log1p={CLIP:.0f} before expm1) --")
    if frac_clipped > 0:
        print(f"  Predictions clipped: {100*frac_clipped:.2f}%  "
              f"(those Bytes/s metrics understate true error for clipped predictions)")
    print(f"  MAE:            {mae_orig:.2f} Bytes/s  ({mae_pct:.1f}% of mean)")
    print(f"  Median AE:      {median_orig:.2f} Bytes/s  ({median_pct:.1f}% of mean)")
    print(f"  RMSE:           {rmse_orig:.2f} Bytes/s  ({rmse_pct:.1f}% of mean)")
    print(f"  R²:             {r2_orig:.4f}")
    print(f"  P95 error:      {p95_orig:.2f} Bytes/s")

    print(f"\n  -- Target distribution (real Bytes/s) --")
    print(f"  Mean:           {y_mean:.2f}")
    print(f"  Std:            {y_std:.2f}")
    print(f"  Min:            {y_min:.2f}")
    print(f"  Max:            {y_max:.2f}")
    print(f"  RMSE/Std ratio: {rmse_orig/y_std:.3f}")

    print(f"\n  -- Interpretation --")
    grade = ("Excellent" if mae_pct < 5 else
             "Good"      if mae_pct < 15 else
             "Acceptable" if mae_pct < 30 else
             "Weak")
    print(f"  MAE {mae_pct:.1f}% of mean -> {grade}")

    # Save model
    MODEL_SAVE_PATH = Path(__file__).parent / "trained_model.pt"
    print("\nSaving model...")
    torch.save({
        "model_state":  model.state_dict(),
        "model_config": {
            "in_channels":     train_graphs[0].num_node_features,
            "hidden_channels": HIDDEN_CHANNELS,
            "num_layers":      NUM_LAYERS,
            "dropout":         DROPOUT,
            "use_batchnorm":   True,
        },
        "node_scaler":   node_scaler,
        "edge_scaler":   edge_scaler,
        "target_scaler": target_scaler,
        "ip_to_idx":     ip_to_idx,
        "window_size":   WINDOW_SIZE,
    }, MODEL_SAVE_PATH)
    print(f"  Saved to: {MODEL_SAVE_PATH}")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    run_training()