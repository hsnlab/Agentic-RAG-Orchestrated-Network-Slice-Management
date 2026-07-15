import copy
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv
from torch_geometric.nn import GATConv
from torch_geometric.loader import DataLoader
import numpy as np
from pathlib import Path

from graph_builder import (
    build_windowed_graphs,
    inverse_target_scaler,
)


from fusion import LSTMContextFusion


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


class FusedGraphSAGEModel(nn.Module):
    """
    GraphSAGEModel + LSTM context fusion. Identical conv stack; after the
    last conv+bn+relu, node embeddings are modulated (FiLM, default) or
    concatenated with that window's LSTM context vector before the final
    linear head.

    forward() expects a `context` tensor per call:
      - training via PyG DataLoader batch: pass batch.context (shape
        (batch_size, ctx_dim)) and batch.batch (node->graph index); the
        model gathers context[batch] internally.
      - evaluating a single ungathered Data object: pass data.context
        (shape (1, ctx_dim)) and batch=None; it's broadcast to all nodes.
    """

    def __init__(self, in_channels, hidden_channels, out_channels,
                 lstm_context_dim, num_layers=1, dropout=0.1,
                 use_batchnorm=True, fusion_mode="film"):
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

        self.fusion = LSTMContextFusion(lstm_context_dim, hidden_channels, mode=fusion_mode)
        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, context, batch=None):
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            if self.use_batchnorm:
                x = bn(x)
            x = F.relu(x)
            if i < len(self.convs) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)

        if batch is not None:
            context = context[batch]          # (num_nodes, ctx_dim) per-node gather
        x = self.fusion(x, context)            # context.dim()==1 case handled inside
        return self.lin(x)

# =========================
# LOSS + METRICS
# =========================
def compute_loss(pred, y, mask):
    return F.huber_loss(pred[mask], y[mask], delta= 0.25)
    #return F.mse_loss(pred[mask], y[mask])


def compute_metrics(pred, y, mask, scaler):
    pred_orig = inverse_target_scaler(pred[mask], scaler)
    y_orig    = inverse_target_scaler(y[mask],    scaler)
    mae       = torch.mean(torch.abs(pred_orig - y_orig)).item()
    rmse      = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2)).item()
    return mae, rmse


# =========================
# TRAIN ONE EPOCH (DataLoader)
# =========================
def train_epoch(model, loader, optimizer, grad_clip=0.5, device=None, fused=False):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for batch in loader:
        if device is not None:
            batch = batch.to(device)
        optimizer.zero_grad()
        if fused:
            out = model(batch.x, batch.edge_index, batch.context, batch.batch)
        else:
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
def evaluate(model, graphs, scaler, device=None, fused=False):
    model.eval()
    all_preds, all_true = [], []
    total_loss = 0.0

    for data in graphs:
        if device is not None:
            data = data.to(device)
        if fused:
            out = model(data.x, data.edge_index, data.context, batch=None)
        else:
            out = model(data.x, data.edge_index)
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
                patience=150, grad_clip=0.5, batch_size=8, device=None,
                fused=False):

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

        train_loss              = train_epoch(model, loader, optimizer, grad_clip, device=device, fused=fused)
        val_loss, val_mae, val_rmse = evaluate(model, val_graphs, scaler, device=device, fused=fused)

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

@torch.no_grad()
def evaluate_detailed(model, graphs, scaler, clip_log1p=50.0, device=None, fused=False):
    model.eval()

    all_preds = []
    all_true = []
    total_loss = 0.0

    for data in graphs:
        if device is not None:
            data = data.to(device)

        if fused:
            out = model(data.x, data.edge_index, data.context, batch=None)
        else:
            out = model(data.x, data.edge_index)

        total_loss += compute_loss(
            out,
            data.y,
            data.train_mask
        ).item()

        all_preds.append(out[data.train_mask])
        all_true.append(data.y[data.train_mask])

    preds = torch.cat(all_preds)
    true = torch.cat(all_true)

    pred_log1p = inverse_target_scaler(
        preds,
        scaler,
        apply_expm1=False
    )

    true_log1p = inverse_target_scaler(
        true,
        scaler,
        apply_expm1=False
    )

    abs_err_log = torch.abs(pred_log1p - true_log1p)

    mae_log1p = abs_err_log.mean().item()
    rmse_log1p = torch.sqrt(
        ((pred_log1p - true_log1p) ** 2).mean()
    ).item()

    median_ae_log1p = torch.median(abs_err_log).item()
    p95_log1p = torch.quantile(abs_err_log, 0.95).item()

    ss_res_log = torch.sum(
        (true_log1p - pred_log1p) ** 2
    )

    ss_tot_log = torch.sum(
        (true_log1p - true_log1p.mean()) ** 2
    )

    r2_log1p = (
        (1 - ss_res_log / ss_tot_log).item()
        if ss_tot_log > 0
        else float("nan")
    )

    frac_clipped = (
        pred_log1p > clip_log1p
    ).float().mean().item()

    pred_orig = torch.from_numpy(
        np.expm1(
            torch.clamp(
                pred_log1p,
                max=clip_log1p
            ).double().cpu().numpy()
        )
    )

    true_orig = torch.from_numpy(
        np.expm1(
            torch.clamp(
                true_log1p,
                max=clip_log1p
            ).double().cpu().numpy()
        )
    )

    abs_err = torch.abs(pred_orig - true_orig)

    mae = abs_err.mean().item()

    rmse = torch.sqrt(
        ((pred_orig - true_orig) ** 2).mean()
    ).item()

    median_ae = torch.median(abs_err).item()

    p95 = torch.quantile(abs_err.float(), 0.95).item()

    ss_res = torch.sum(
        (true_orig - pred_orig) ** 2
    )

    ss_tot = torch.sum(
        (true_orig - true_orig.mean()) ** 2
    )

    r2 = (
        (1 - ss_res / ss_tot).item()
        if ss_tot > 0
        else float("nan")
    )

    return {
        "loss": total_loss / max(len(graphs), 1),

        "mae_log1p": mae_log1p,
        "rmse_log1p": rmse_log1p,
        "median_ae_log1p": median_ae_log1p,
        "p95_log1p": p95_log1p,
        "r2_log1p": r2_log1p,

        "mae": mae,
        "rmse": rmse,
        "median_ae": median_ae,
        "p95": p95,
        "r2": r2,

        "y_mean": true_orig.mean().item(),
        "n_windows": len(graphs),
        "frac_clipped_pred": frac_clipped,
    }

def print_results(tag, r):
    print(f"\n=== {tag} ===")
    print(f"  Windows:        {r['n_windows']}")
    print(f"  Loss (scaled):  {r['loss']:.4f}")

    print("\n  -- Log1p space --")
    print(f"  MAE:            {r['mae_log1p']:.4f}")
    print(f"  Median AE:      {r['median_ae_log1p']:.4f}")
    print(f"  RMSE:           {r['rmse_log1p']:.4f}")
    print(f"  R2:             {r['r2_log1p']:.4f}")
    print(f"  P95 error:      {r['p95_log1p']:.4f}")

    print("\n  -- Bytes/s space --")
    print(f"  Predictions clipped: {100*r['frac_clipped_pred']:.2f}%")
    print(f"  MAE:            {r['mae']:.2f} Bytes/s")
    print(f"  Median AE:      {r['median_ae']:.2f} Bytes/s")
    print(f"  RMSE:           {r['rmse']:.2f} Bytes/s")
    print(f"  R2:             {r['r2']:.4f}")
    print(f"  P95 error:      {r['p95']:.2f} Bytes/s")
    print(f"  Target mean:    {r['y_mean']:.2f} Bytes/s")

    if r["y_mean"] > 0:
        print(
            f"  MAE % of mean:  "
            f"{100*r['mae']/r['y_mean']:.1f}%"
        )

# =========================
# MAIN RUN
# =========================
def run_training():
    import gnn_config
    device = get_device()

    print(f"Data source: {gnn_config.DATA_SOURCE}")
    print("Building windowed graphs...")

    # Tune window_size based on dataset size
    WINDOW_SIZE =750

    # data_path=None -> build_windowed_graphs reads gnn_config.DATA_SOURCE
    # ("csv" or "influx") itself, same as fusion.load_canonical_df.
    train_graphs, val_graphs, test_graphs, \
    ip_to_idx, node_scaler, edge_scaler, target_scaler = \
        build_windowed_graphs(data_path=None, window_size=WINDOW_SIZE)

    print(f"\nGraph stats (per window):")
    print(f"  Nodes:    {train_graphs[0].num_nodes}")
    print(f"  Edges:    {train_graphs[0].num_edges}")
    print(f"  Features: {train_graphs[0].num_node_features}")
    print(f"  Train windows: {len(train_graphs)}")
    print(f"  Val windows:   {len(val_graphs)}")
    print(f"  Test windows:  {len(test_graphs)}")

    # Tune these after running hparam_sweep.py
    LR              = 0.0015
    HIDDEN_CHANNELS = 128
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
    results = evaluate_detailed(
        model,
        test_graphs,
        target_scaler,
        device=device,
    )

    print_results("FINAL TEST RESULTS", results)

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