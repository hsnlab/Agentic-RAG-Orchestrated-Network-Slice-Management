import copy
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv
from torch_geometric.nn import GATConv
from torch_geometric.loader import DataLoader
import numpy as np
from pathlib import Path

import gnn_config
from graph_builder import (
    build_windowed_graphs,
    inverse_target_scaler,
    TARGET_COLS,
)
from slice_labeling import SLICE_CLASSES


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

        # Learnable per-target log-variance for uncertainty-weighted
        # multi-task loss (Kendall et al., "Multi-Task Learning Using
        # Uncertainty to Weigh Losses") - see compute_loss's docstring.
        # Zero-init -> exp(-0)=1, so training starts at plain equal
        # weighting and only diverges from that once there's a reason to.
        self.log_vars = nn.Parameter(torch.zeros(out_channels))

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

    Auxiliary slice classification head
    ------------------------------------
    In addition to the `out_channels` regression targets (see
    preprocessing.TARGET_COLUMNS / graph_builder.TARGET_COLS - currently
    TotLen Fwd/Bwd Pkts, Flow IAT Mean/Std, Pkt Len Mean/Std/Var), this
    model also predicts a URLLC/eMBB/mMTC slice class per node, off the
    same fused embedding — see slice_labeling.py for how the training
    targets are derived (device-label + clustering hybrid). forward()
    therefore returns a (reg_out, slice_logits) TUPLE, not a single
    tensor — every fused=True call site in this file
    (train_epoch/evaluate/evaluate_detailed) unpacks it accordingly.
    This is fused-only: GraphSAGEModel (the non-fused model above) is
    unchanged and still returns a single tensor.

    log_vars is now length out_channels + 1 - one learned uncertainty
    weight per regression target (indices 0..out_channels-1, same as
    before) plus one more (index out_channels) for the classification
    task, so all objectives are balanced automatically rather than the
    classification loss being hardcoded to some fixed weight against the
    regression losses. See compute_fused_loss.
    """

    def __init__(self, in_channels, hidden_channels, out_channels,
                 lstm_context_dim, num_layers=1, dropout=0.1,
                 use_batchnorm=True, fusion_mode="film", num_slice_classes=3):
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
        self.slice_head = nn.Linear(hidden_channels, num_slice_classes)

        # See GraphSAGEModel.log_vars - same uncertainty-weighting
        # mechanism, independent set of learned weights (the fused model
        # may reasonably want a different balance than the non-fused one).
        # +1 for the classification task - see class docstring above.
        self.log_vars = nn.Parameter(torch.zeros(out_channels + 1))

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
        return self.lin(x), self.slice_head(x)

# =========================
# LOSS + METRICS
# =========================
def compute_loss(pred, y, mask, log_vars=None):
    """
    Huber loss between prediction and target, restricted to `mask`.

    log_vars: optional learnable per-target log-variance (model.log_vars,
    shape (out_channels,)) for uncertainty-weighted multi-task loss
    (Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh
    Losses": loss_i is weighted by exp(-log_vars[i]), regularized by
    +log_vars[i] so the model can't just set log_vars to +inf to zero out
    a hard target's contribution). Fixed equal-weight summing was fine
    with one target, but with seven targets in very different units and
    of very different difficulty (see preprocessing.TARGET_COLUMNS - e.g.
    Flow IAT Std has consistently been noisier/harder than a volume-shape
    target like Pkt Len Mean across every run so far), a fixed weight
    can't let training back off a hard target once it hits its own noise
    floor while an easier target still has signal left on the table.
    log_vars lets the model learn that trade-off instead of it being
    hardcoded to equal weighting.

    None (default, what evaluate()/evaluate_detailed() still pass) -> the
    original plain equal-weight Huber over every element, so reported
    val/test loss stays a stable, comparable-across-runs number instead
    of drifting with whatever the uncertainty weights currently are -
    only the TRAINING objective (train_epoch) should use log_vars.
    """
    p, t = pred[mask], y[mask]
    if log_vars is None:
        return F.huber_loss(p, t, delta=0.25)

    total = 0.0
    for i in range(p.shape[1]):
        li = F.huber_loss(p[:, i], t[:, i], delta=0.25)
        total = total + torch.exp(-log_vars[i]) * li + log_vars[i]
    return total / p.shape[1]
    #return F.mse_loss(pred[mask], y[mask])


def compute_fused_loss(reg_pred, reg_y, mask, slice_logits, slice_y, slice_mask, log_vars=None):
    """
    Fused-model loss: the same per-column Huber regression loss as
    compute_loss (indices 0..n_reg-1 of log_vars), PLUS a cross-entropy
    slice-classification term (index n_reg of log_vars), combined with
    the same Kendall-et-al. uncertainty weighting - see compute_loss's
    docstring for the mechanism.

    slice_mask may be all-False for a given window/batch (e.g. slice
    labeling wasn't enabled upstream, or every node's device label in
    this window was "Unknown" - see slice_labeling.py). In that case the
    classification term is skipped entirely for that window rather than
    computing cross_entropy on an empty tensor (which would be NaN) -
    the model still trains on every regression target as before.

    log_vars=None (what evaluate()/evaluate_detailed() pass) -> plain
    equal-weight average across whichever terms are actually present,
    same "stable reported number" reasoning as compute_loss.
    """
    p, t = reg_pred[mask], reg_y[mask]
    n_reg = p.shape[1]
    reg_losses = [F.huber_loss(p[:, i], t[:, i], delta=0.25) for i in range(n_reg)]

    has_slice = bool(slice_mask.any())
    if has_slice:
        ce = F.cross_entropy(slice_logits[slice_mask], slice_y[slice_mask])
        all_losses = reg_losses + [ce]
    else:
        all_losses = reg_losses

    if log_vars is None:
        return sum(all_losses) / len(all_losses)

    total = 0.0
    for i, li in enumerate(all_losses):
        total = total + torch.exp(-log_vars[i]) * li + log_vars[i]
    return total / len(all_losses)


def regression_mask(data):
    """Nodes whose regression target is a real measurement - see
    graph_builder.window_to_graph's reg_mask. Falls back to train_mask for
    graphs built without one (e.g. df_to_graph, where features and targets
    come from the same df so every source node has a real target)."""
    return data.reg_mask if "reg_mask" in data else data.train_mask


def compute_slice_accuracy(slice_logits, slice_y, slice_mask):
    """Returns (accuracy, n_valid) over nodes where slice_mask is True, or
    (None, 0) if there are none in this batch/window."""
    if not bool(slice_mask.any()):
        return None, 0
    preds = slice_logits[slice_mask].argmax(dim=1)
    correct = (preds == slice_y[slice_mask]).float().mean().item()
    return correct, int(slice_mask.sum().item())


def compute_metrics(pred, y, mask, scaler):
    """
    Returns {target_name: (mae, rmse)} - one pair per column in
    TARGET_COLS. Kept per-target rather than flattened because the
    targets are in genuinely different units (packet bytes vs
    interarrival time vs packet-length variance) even after
    inverse-scaling; averaging their errors together would be
    dominated by whichever target happens to have the largest raw
    magnitude and wouldn't mean anything physically.
    """
    pred_orig = inverse_target_scaler(pred[mask], scaler)
    y_orig    = inverse_target_scaler(y[mask],    scaler)
    out = {}
    for i, name in enumerate(TARGET_COLS):
        mae  = torch.mean(torch.abs(pred_orig[:, i] - y_orig[:, i])).item()
        rmse = torch.sqrt(torch.mean((pred_orig[:, i] - y_orig[:, i]) ** 2)).item()
        out[name] = (mae, rmse)
    return out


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
        mask = regression_mask(batch)
        if not bool(mask.any()):
            continue  # every window in this batch had an idle horizon
        optimizer.zero_grad()
        if fused:
            reg_out, slice_logits = model(batch.x, batch.edge_index, batch.context, batch.batch)
            loss = compute_fused_loss(
                reg_out, batch.y, mask,
                slice_logits, batch.y_slice, batch.slice_mask,
                log_vars=model.log_vars,
            )
        else:
            out = model(batch.x, batch.edge_index)
            loss = compute_loss(out, batch.y, mask, log_vars=model.log_vars)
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
    all_slice_correct, all_slice_n = 0, 0
    total_loss = 0.0
    n_scored = 0

    for data in graphs:
        mask = regression_mask(data)
        if not bool(mask.any()):
            continue  # idle horizon - no real regression target to score
        n_scored += 1
        if device is not None:
            data = data.to(device)
            mask = mask.to(device)
        if fused:
            out, slice_logits = model(data.x, data.edge_index, data.context, batch=None)
            loss = compute_fused_loss(
                out, data.y, mask,
                slice_logits, data.y_slice, data.slice_mask,
            )
            acc, n_valid = compute_slice_accuracy(slice_logits, data.y_slice, data.slice_mask)
            if acc is not None:
                all_slice_correct += acc * n_valid
                all_slice_n += n_valid
        else:
            out = model(data.x, data.edge_index)
            loss = compute_loss(out, data.y, mask)
        total_loss += loss.item()

        all_preds.append(out[mask])
        all_true.append(data.y[mask])

    preds = torch.cat(all_preds)
    true  = torch.cat(all_true)
    slice_acc = (all_slice_correct / all_slice_n) if all_slice_n > 0 else None

    # De-standardized but still log1p-space (apply_expm1=False) - fine for
    # an epoch-to-epoch training signal since every target column was
    # log1p'd with the same transform, so their de-standardized ranges are
    # roughly comparable (unlike real-unit space, where Bytes/s and IAT
    # differ by orders of magnitude). Full real-unit, per-target numbers
    # are what evaluate_detailed() reports at the end of training - this
    # function only needs to drive early stopping / the printed progress
    # line.
    pred_orig = inverse_target_scaler(preds, scaler)
    y_orig    = inverse_target_scaler(true,  scaler)

    mae_per_target = {
        name: torch.mean(torch.abs(pred_orig[:, i] - y_orig[:, i])).item()
        for i, name in enumerate(TARGET_COLS)
    }
    rmse_per_target = {
        name: torch.sqrt(torch.mean((pred_orig[:, i] - y_orig[:, i]) ** 2)).item()
        for i, name in enumerate(TARGET_COLS)
    }
    # Aggregate (mean across targets) kept for early-stopping / scheduler,
    # which need one scalar - not shown to the user as a "real" MAE/RMSE.
    mae  = sum(mae_per_target.values()) / len(TARGET_COLS)
    rmse = sum(rmse_per_target.values()) / len(TARGET_COLS)
    loss = total_loss / max(n_scored, 1)

    return loss, mae, rmse, mae_per_target, rmse_per_target, slice_acc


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

        train_loss = train_epoch(model, loader, optimizer, grad_clip, device=device, fused=fused)
        val_loss, val_mae, val_rmse, val_mae_per_target, _, val_slice_acc = \
            evaluate(model, val_graphs, scaler, device=device, fused=fused)

        if epoch > warmup_epochs:
            scheduler.step(val_loss)

        new_lr = optimizer.param_groups[0]["lr"]
        lr_tag = f" | LR: {new_lr:.2e}" if new_lr != current_lr else ""
        current_lr = new_lr

        per_target_tag = " | ".join(
            f"{name}: {val_mae_per_target[name]:.4f}" for name in TARGET_COLS
        )
        slice_tag = f" | Val Slice Acc: {val_slice_acc:.3f}" if val_slice_acc is not None else ""
        print(f"Epoch {epoch:04d} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val MAE (avg, log1p): {val_mae:.4f} | "
              f"[{per_target_tag}]{lr_tag}{slice_tag}")

        # Effective per-target loss weight = exp(-log_vars[i]) - how much
        # each target's gradient is currently being scaled by in the
        # TRAINING objective (see compute_loss). Printed periodically
        # (not every epoch, to avoid drowning the line above)
        # see whether the model is learning to down-weight a noisy target
        # (e.g. Flow IAT Std) relative to the others, or whether the
        # weights stay near 1.0 the whole run (in which case uncertainty
        # weighting isn't doing much for this data and equal weighting
        # would've been just as good).
        if epoch % 50 == 0 or epoch == 1:
            weights = torch.exp(-model.log_vars.detach()).cpu()
            weight_tag = " | ".join(
                f"{name}: {weights[i]:.3f}" for i, name in enumerate(TARGET_COLS)
            )
            if fused and len(weights) > len(TARGET_COLS):
                weight_tag += f" | Slice: {weights[len(TARGET_COLS)]:.3f}"
            print(f"           Effective loss weights -> [{weight_tag}]")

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
    all_slice_pred = []
    all_slice_true = []
    total_loss = 0.0
    n_scored = 0

    for data in graphs:
        mask = regression_mask(data)
        if not bool(mask.any()):
            continue  # idle horizon - no real regression target to score
        n_scored += 1
        if device is not None:
            data = data.to(device)
            mask = mask.to(device)

        if fused:
            out, slice_logits = model(data.x, data.edge_index, data.context, batch=None)
            total_loss += compute_fused_loss(
                out, data.y, mask,
                slice_logits, data.y_slice, data.slice_mask,
            ).item()
            if bool(data.slice_mask.any()):
                all_slice_pred.append(slice_logits[data.slice_mask].argmax(dim=1))
                all_slice_true.append(data.y_slice[data.slice_mask])
        else:
            out = model(data.x, data.edge_index)
            total_loss += compute_loss(
                out,
                data.y,
                mask
            ).item()

        all_preds.append(out[mask])
        all_true.append(data.y[mask])

    preds = torch.cat(all_preds)
    true = torch.cat(all_true)

    pred_log1p = inverse_target_scaler(preds, scaler, apply_expm1=False)
    true_log1p = inverse_target_scaler(true,  scaler, apply_expm1=False)

    # Real-unit space: same clip-before-expm1 safety clamp as before,
    # applied per column with the same default (50.0) since expm1(50) is
    # already astronomically large regardless of which target it is - the
    # clamp exists to catch a wildly-off prediction blowing up under
    # expm1, not to encode a target-specific bound.
    pred_orig_full = torch.from_numpy(
        np.expm1(torch.clamp(pred_log1p, max=clip_log1p).double().cpu().numpy())
    )
    true_orig_full = torch.from_numpy(
        np.expm1(torch.clamp(true_log1p, max=clip_log1p).double().cpu().numpy())
    )

    per_target = {}
    for i, name in enumerate(TARGET_COLS):
        pl, tl = pred_log1p[:, i], true_log1p[:, i]
        po, to = pred_orig_full[:, i], true_orig_full[:, i]

        abs_err_log = torch.abs(pl - tl)
        ss_res_log  = torch.sum((tl - pl) ** 2)
        ss_tot_log  = torch.sum((tl - tl.mean()) ** 2)

        abs_err = torch.abs(po - to)
        ss_res  = torch.sum((to - po) ** 2)
        ss_tot  = torch.sum((to - to.mean()) ** 2)

        per_target[name] = {
            "mae_log1p":       abs_err_log.mean().item(),
            "rmse_log1p":      torch.sqrt(((pl - tl) ** 2).mean()).item(),
            "median_ae_log1p": torch.median(abs_err_log).item(),
            "p95_log1p":       torch.quantile(abs_err_log, 0.95).item(),
            "r2_log1p":        (1 - ss_res_log / ss_tot_log).item() if ss_tot_log > 0 else float("nan"),

            "mae":             abs_err.mean().item(),
            "rmse":            torch.sqrt(((po - to) ** 2).mean()).item(),
            "median_ae":       torch.median(abs_err).item(),
            "p95":             torch.quantile(abs_err.float(), 0.95).item(),
            "r2":              (1 - ss_res / ss_tot).item() if ss_tot > 0 else float("nan"),

            "y_mean":          to.mean().item(),
            "frac_clipped_pred": (pl > clip_log1p).float().mean().item(),
        }

    slice_report = None
    if all_slice_pred:
        sp = torch.cat(all_slice_pred).cpu()
        st = torch.cat(all_slice_true).cpu()
        n = len(sp)
        overall_acc = (sp == st).float().mean().item()
        per_class = {}
        for idx, name in enumerate(SLICE_CLASSES):
            true_pos  = ((sp == idx) & (st == idx)).sum().item()
            pred_pos  = (sp == idx).sum().item()
            actual_pos = (st == idx).sum().item()
            precision = true_pos / pred_pos if pred_pos > 0 else float("nan")
            recall    = true_pos / actual_pos if actual_pos > 0 else float("nan")
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall > 0 and not np.isnan(precision) and not np.isnan(recall)
                  else float("nan"))
            per_class[name] = {
                "precision": precision, "recall": recall, "f1": f1,
                "support": actual_pos,
            }
        slice_report = {"accuracy": overall_acc, "n_labeled_nodes": n, "per_class": per_class}

    return {
        "loss": total_loss / max(n_scored, 1),
        "n_windows": n_scored,
        "targets": per_target,   # {target_name: {mae, rmse, r2, ...}} - see per_target above
        "slice": slice_report,   # None if fused=False or no slice-labeled nodes were seen
    }

def print_results(tag, r):
    print(f"\n=== {tag} ===")
    print(f"  Windows:        {r['n_windows']}")
    print(f"  Loss (scaled):  {r['loss']:.4f}")

    for name, t in r["targets"].items():
        print(f"\n  ---- {name} ----")
        print("  -- Log1p space --")
        print(f"    MAE:            {t['mae_log1p']:.4f}")
        print(f"    Median AE:      {t['median_ae_log1p']:.4f}")
        print(f"    RMSE:           {t['rmse_log1p']:.4f}")
        print(f"    R2:             {t['r2_log1p']:.4f}")
        print(f"    P95 error:      {t['p95_log1p']:.4f}")

        print("  -- Real-unit space --")
        print(f"    Predictions clipped: {100*t['frac_clipped_pred']:.2f}%")
        print(f"    MAE:            {t['mae']:.4f}")
        print(f"    Median AE:      {t['median_ae']:.4f}")
        print(f"    RMSE:           {t['rmse']:.4f}")
        print(f"    R2:             {t['r2']:.4f}")
        print(f"    P95 error:      {t['p95']:.4f}")
        print(f"    Target mean:    {t['y_mean']:.4f}")
        if t["y_mean"] > 0:
            print(f"    MAE % of mean:  {100*t['mae']/t['y_mean']:.1f}%")

    if r.get("slice") is not None:
        s = r["slice"]
        print(f"\n  ---- Slice classification (URLLC/eMBB/mMTC) ----")
        print(f"    Labeled nodes:  {s['n_labeled_nodes']}")
        print(f"    Accuracy:       {s['accuracy']:.4f}")
        for name, m in s["per_class"].items():
            print(f"    {name:<7} precision={m['precision']:.3f}  "
                  f"recall={m['recall']:.3f}  f1={m['f1']:.3f}  support={m['support']}")

# =========================
# MAIN RUN
# =========================
def run_training():
    import gnn_config
    device = get_device()

    print(f"Data source: {gnn_config.DATA_SOURCE}")
    print("Building windowed graphs...")

    # Tune window_size based on dataset size
    WINDOW_SIZE = 750
    # MUST match train_fused.py's run_fused_training(horizon_seconds=...)
    # default - otherwise this model and the fused model are trained/scored
    # on different targets (next WINDOW_SIZE flows vs next HORIZON_SECONDS
    # of wall-clock time) and any comparison between them is confounded by
    # that difference, not just by whether fusion helps. See
    # graph_builder.build_windowed_graphs's horizon_seconds docstring.
    HORIZON_SECONDS = 600.0
    # Also keep in sync with train_fused.py's run_fused_training(stride=...)
    # for a fair fused-vs-non-fused comparison - same reasoning as
    # HORIZON_SECONDS above. None = non-overlapping (original behavior).
    STRIDE = None

    # data_path=None -> build_windowed_graphs reads gnn_config.DATA_SOURCE
    # ("csv" or "influx") itself, same as fusion.load_canonical_df.
    train_graphs, val_graphs, test_graphs, \
    ip_to_idx, node_scaler, edge_scaler, target_scaler = \
        build_windowed_graphs(data_path=None, window_size=WINDOW_SIZE,
                              horizon_seconds=HORIZON_SECONDS, stride=STRIDE)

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

    out_channels = train_graphs[0].y.shape[1]  # len(TARGET_COLS) - see preprocessing.TARGET_COLUMNS
    print(f"Prediction targets ({out_channels}): {TARGET_COLS}")

    model = GraphSAGEModel(
        in_channels     = train_graphs[0].num_node_features,
        hidden_channels = HIDDEN_CHANNELS,
        out_channels    = out_channels,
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
    MODEL_SAVE_PATH = gnn_config.OUTPUT_DIR / "trained_model.pt"
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("\nSaving model...")
    torch.save({
        "model_state":  model.state_dict(),
        "model_config": {
            "in_channels":     train_graphs[0].num_node_features,
            "hidden_channels": HIDDEN_CHANNELS,
            "num_layers":      NUM_LAYERS,
            "dropout":         DROPOUT,
            "use_batchnorm":   True,
            "out_channels":    out_channels,
        },
        "node_scaler":   node_scaler,
        "edge_scaler":   edge_scaler,
        "target_scaler": target_scaler,
        "ip_to_idx":     ip_to_idx,
        "window_size":   WINDOW_SIZE,
        "target_cols":   TARGET_COLS,
    }, MODEL_SAVE_PATH)
    print(f"  Saved to: {MODEL_SAVE_PATH}")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    run_training()