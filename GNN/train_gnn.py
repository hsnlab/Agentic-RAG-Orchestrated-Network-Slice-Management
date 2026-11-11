import copy
import functools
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

    def embed(self, x, edge_index, context, batch=None):
        """The fused node embeddings both heads read - train_slice_head
        fits the slice head on these with everything else frozen."""
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            if self.use_batchnorm:
                x = bn(x)
            x = F.relu(x)
            if i < len(self.convs) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)

        if batch is not None:
            context = context[batch]          # (num_nodes, ctx_dim) per-node gather
        return self.fusion(x, context)         # context.dim()==1 case handled inside

    def forward(self, x, edge_index, context, batch=None):
        x = self.embed(x, edge_index, context, batch)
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


# =========================
# MOMENT-CONSISTENCY LOSS
# =========================
# Physical limits of the flow meter that produced the data - measurement
# constants, not fitted or tuned. Both equal iot_flows.csv's own maxima
# (max "Pkt Len Max" = 1460, max "Flow Duration" = 1.2e8 us).
#   PKT_LEN_MAX_BYTES - largest payload one packet can carry: Ethernet MTU
#                       1500 minus 20 B IPv4 + 20 B TCP header (= TCP MSS).
#   FLOW_TIMEOUT_US   - CICFlowMeter's flow timeout (120 s): no flow lasts
#                       longer, so no interarrival time inside one can either.
#   CONSISTENCY_KAPPA - Bessel slack: CICFlowMeter reports SAMPLE variance,
#                       which exceeds the population-variance bounds below by
#                       n/(n-1) <= 2 (n >= 2 samples). The per-flow ratio
#                       peaks at exactly 2.0 in iot_flows.csv, so 2 is tight.
PKT_LEN_MAX_BYTES = 1460.0
FLOW_TIMEOUT_US   = 120_000_000.0
CONSISTENCY_KAPPA = 2.0

CONSISTENCY_CONSTRAINTS = [
    "C1a exact region: v >= E(s)",
    "C1b exact region: v <= r*s",
    "C2 Bhatia-Davis pkt: v <= m + ln(kL)",
    "C3 Bhatia-Davis IAT: 2j <= t + ln(2kT)",
    "C4 range: m <= ln(1+L)",
    "C5 range: t <= ln(1+T)",
    "C6 non-negative: u >= 0",
]


@functools.lru_cache(maxsize=None)
def variance_hull(pkt_len_max=PKT_LEN_MAX_BYTES, kappa=CONSISTENCY_KAPPA):
    """
    Constants of C1's exact region (see consistency_gaps) for packets of at
    most pkt_len_max bytes: (a, h(a), h'(a), r) - the tangent point, value
    and slope where the convex envelope E leaves the curve
    h(s) = ln(1 + (e^s - 1)^2), and the slope r of the upper chord.
    a = 0.754, h'(a) = 2.111, r = 1.99972 for the defaults.
    """
    s_max = np.log1p(np.sqrt(kappa) * pkt_len_max / 2)  # Popoviciu: S <= sqrt(k)*L/2

    def h(s):
        return np.log1p(np.expm1(s) ** 2)

    def dh(s):
        x = np.expm1(s)
        return 2 * x * (1 + x) / (1 + x ** 2)

    # The tangent at a must pass through the curve's end (s_max, h(s_max)).
    # a lies below the inflection ln(2 + sqrt 2), where h is convex, so the
    # tangent's intercept at s_max grows with a and bisection finds it.
    lo, hi = 0.0, np.log(2 + np.sqrt(2))
    for _ in range(100):
        mid = (lo + hi) / 2
        if h(mid) + dh(mid) * (s_max - mid) < h(s_max):
            lo = mid
        else:
            hi = mid
    a = (lo + hi) / 2
    return float(a), float(h(a)), float(dh(a)), float(h(s_max) / s_max)


def consistency_gaps(pred, scaler,
                     pkt_len_max=None,
                     flow_timeout=None,
                     kappa=CONSISTENCY_KAPPA):
    """
    Gaps g of the constraints every real target vector satisfies, with u
    the target in log1p space - shape (n_nodes, 6 + 7): columns 0-5 are
    C1a..C5 of CONSISTENCY_CONSTRAINTS, columns 6.. are C6 for each target
    column. g <= 0 iff the constraint holds.

    Why convex constraints in log1p space: build_node_targets averages the
    log1p'd per-flow values, u_node = mean_f u_f - a convex combination. A
    convex set contains every average of its points, so if every FLOW
    satisfies a convex constraint, every NODE target does too, exactly,
    whatever flows it averages. (Bounds on real-unit moments, e.g.
    "V >= S^2" for real-unit means, do not survive log-space averaging -
    21% of the real targets broke that one.) C1a is the epigraph of a
    convex function; all the others are half-spaces.

    Per-flow facts, with s/v/m/t/j = log1p of Pkt Len Std/Var/Mean and
    Flow IAT Mean/Std (latency/jitter proxies), L/T/k as defined above:

      C1a/b  exact attainable region of (s, v). Per flow V = S^2
             (CICFlowMeter), so every flow lies on the curve
             v = h(s) = ln(1 + (e^s - 1)^2), 0 <= s <= s_max = ln(1 + sqrt(k)*L/2)
             (Popoviciu). A node's (s, v) averages such points, so it lies
             in the curve's convex hull - and nothing tighter is valid,
             since any average of flows can occur. h is convex below
             ln(2 + sqrt 2), concave above, and h(s)/s is increasing, so
             the hull is
                 E(s) <= v <= r*s,   r = h(s_max) / s_max
             with E the convex envelope: h(s) up to the tangent point a,
             then the tangent line through (s_max, h(s_max)) - see
             variance_hull. On the real targets this is ~44% narrower than
             the 2s - ln 2 <= v <= 2s band it replaces, and C1a/C1b
             together also bound s <= s_max (the two lines cross there).
      C2     Bhatia-Davis: values in [0, L] with mean mu have (sample)
             variance <= k*mu*(L - mu) <= k*L*mu, and 1 + k*L*mu <= k*L*(1 + mu)
             -> v <= m + ln(kL)
      C3     same on interarrival times in [0, T]: J^2 <= k*T*tau, plus
             (1+J)^2 <= 2(1+J^2) -> 2j <= t + ln(2kT)
             (jitter can't be large when packets arrive close together)
      C4/C5  a mean of values in [0, L] / [0, T]
      C6     every target is >= 0 (a negative u is clipped to a 0 at inference)

    So the true targets have g <= 0 - zero penalty in
    compute_consistency_loss - and the term can only pull the model away
    from physically impossible predictions, never away from the truth.
    train_model checks this on the actual training targets (preprocessing's
    clipping and zero imputation act per flow and could in principle break it).

    pred is in the model's output space (standardized log1p); scaler is the
    target StandardScaler from graph_builder.fit_target_scaler. C1a is
    convex in pred and the other gaps affine, so the squared-hinge penalty
    is convex in it.

    pkt_len_max / flow_timeout default to the scaler's own (a capture whose
    flow meter differs, e.g. one that coalesces segments, sets them on the
    target scaler of its data - see benchmark.run), else PKT_LEN_MAX_BYTES /
    FLOW_TIMEOUT_US.
    """
    if pkt_len_max is None:
        pkt_len_max = getattr(scaler, "pkt_len_max", PKT_LEN_MAX_BYTES)
    if flow_timeout is None:
        flow_timeout = getattr(scaler, "flow_timeout_us", FLOW_TIMEOUT_US)
    mean  = torch.as_tensor(scaler.mean_,  dtype=pred.dtype, device=pred.device)
    scale = torch.as_tensor(scaler.scale_, dtype=pred.dtype, device=pred.device)
    u = pred * scale + mean  # log1p space, same as the unscaled targets

    def col(name):
        return u[:, TARGET_COLS.index(name)]

    t, j = col("Flow IAT Mean"), col("Flow IAT Std")
    m, s, v = col("Pkt Len Mean"), col("Pkt Len Std"), col("Pkt Len Var")

    # Convex envelope E(s). h is only evaluated at min(s, a): torch.where
    # differentiates both branches, and h of a large s overflows to inf,
    # which would turn the gradient into NaN.
    a, h_a, dh_a, r = variance_hull(pkt_len_max, kappa)
    envelope = torch.where(s <= a,
                           torch.log1p(torch.expm1(s.clamp(max=a)) ** 2),
                           h_a + dh_a * (s - a))

    named = torch.stack([
        envelope - v,
        v - r * s,
        v - m - np.log(kappa * pkt_len_max),
        2 * j - t - np.log(2 * kappa * flow_timeout),
        m - np.log1p(pkt_len_max),
        t - np.log1p(flow_timeout),
    ], dim=1)
    return torch.cat([named, -u], dim=1)


def compute_consistency_loss(pred, mask, scaler, **bounds):
    """
    Moment-consistency penalty: squared hinge on the constraint gaps,
    summed over constraints, averaged over masked nodes -

        L_MC = 1/|N| * sum_{i in N} || max(0, g(u_i)) ||^2

    Needs no target, so `mask` should be train_mask (every node that gets
    a prediction), not reg_mask - the ~35% of nodes that are silent in the
    horizon carry no regression target (see graph_builder.window_to_graph)
    but their predictions still have to be physically possible.
    """
    if not bool(mask.any()):
        return pred.new_zeros(())
    g = consistency_gaps(pred[mask], scaler, **bounds)
    return (F.relu(g) ** 2).sum(dim=1).mean()


@torch.no_grad()
def consistency_violation_rates(pred, scaler, tol=1e-3, **bounds):
    """{constraint: fraction of rows with gap > tol}. C6 counts a row once if
    ANY of its targets is negative. tol (log1p units, ~0.1% relative)
    absorbs float error where a constraint holds with equality, e.g. C1a
    for a single-flow node (it lies on the curve) or C6 for a node whose
    flows all have identical-size packets."""
    if pred.shape[0] == 0:
        return {name: float("nan") for name in CONSISTENCY_CONSTRAINTS}
    g = consistency_gaps(pred, scaler, **bounds) > tol
    n_named = len(CONSISTENCY_CONSTRAINTS) - 1
    rates = {name: g[:, c].float().mean().item()
             for c, name in enumerate(CONSISTENCY_CONSTRAINTS[:n_named])}
    rates[CONSISTENCY_CONSTRAINTS[-1]] = g[:, n_named:].any(dim=1).float().mean().item()
    return rates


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
def train_epoch(model, loader, optimizer, grad_clip=0.5, device=None, fused=False,
                consistency_weight=0.0, scaler=None):
    """consistency_weight > 0 adds consistency_weight * compute_consistency_loss
    (needs the target `scaler`) to the training objective only - evaluate()
    keeps reporting the plain regression loss, so early stopping compares
    the same number with and without the extra term."""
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
            reg_out = model(batch.x, batch.edge_index)
            loss = compute_loss(reg_out, batch.y, mask, log_vars=model.log_vars)
        if consistency_weight > 0:
            loss = loss + consistency_weight * compute_consistency_loss(
                reg_out, batch.train_mask, scaler)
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
                fused=False, consistency_weight=0.0):

    if device is None:
        device = get_device()
    model = model.to(device)

    if consistency_weight > 0:
        # The penalty is only "free" if the real targets satisfy every
        # constraint (see consistency_gaps) - check that on this data
        # instead of assuming it, e.g. for an Influx source whose packet
        # sizes or flow timeout differ from the CICFlowMeter defaults.
        y_true = torch.cat([g.y[regression_mask(g)] for g in train_graphs])
        rates = consistency_violation_rates(y_true, scaler)
        print(f"Moment-consistency loss ON (weight={consistency_weight}) - "
              f"real training targets violating each constraint: "
              + " | ".join(f"{name.split(':')[0]}: {100 * r:.2f}%" for name, r in rates.items()))
        if any(r > 0 for r in rates.values()):
            print("WARNING: some real targets violate the constraints - the penalty "
                  "will fight the regression loss on them. Check PKT_LEN_MAX_BYTES / "
                  "FLOW_TIMEOUT_US against this data source.")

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
    best_epoch       = 0
    patience_counter = 0
    best_state       = None
    current_lr       = lr / warmup_epochs

    for epoch in range(1, epochs + 1):

        # Warmup
        if epoch <= warmup_epochs:
            warmup_lr = lr * epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        train_loss = train_epoch(model, loader, optimizer, grad_clip, device=device, fused=fused,
                                 consistency_weight=consistency_weight, scaler=scaler)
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
            best_epoch       = epoch
            patience_counter = 0
            best_state       = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    # The epoch whose weights are returned - what early stopping actually
    # picked, which can be far from the epoch training stopped at.
    model.best_epoch = best_epoch
    print(f"Restored best epoch {best_epoch} (val loss {best_val_loss:.4f})")
    return model


def train_two_stage(model, train_graphs, val_graphs, scaler, device=None, **train_kwargs):
    """
    Train a FusedGraphSAGEModel in two stages:
      1. train_model on the regression loss only - slice labels hidden, so
         neither the training loss nor early stopping sees the slice
         cross-entropy;
      2. train_slice_head: the slice head alone, on the frozen model.

    Why: training the slice head jointly cost ~20% regression accuracy
    (served MAE 0.308 vs 0.254 without the slice loss - the fusion
    ablation, ablation_fusion.py in git history).
    The cross-entropy competed with the 7 regression losses, and early
    stopping on their average halted training ~100 epochs before the
    regression had converged. train_kwargs go to train_model (fused is
    forced on).
    """
    def hide_slice_labels(graphs):
        out = []
        for g in graphs:
            g = g.clone()
            g.slice_mask = torch.zeros_like(g.slice_mask)  # compute_fused_loss then skips the CE
            out.append(g)
        return out

    print("Stage 1: GNN + fusion on the regression loss only")
    model = train_model(model, hide_slice_labels(train_graphs), hide_slice_labels(val_graphs),
                        scaler, device=device, **{**train_kwargs, "fused": True})
    print("Stage 2: slice head on the frozen model")
    return train_slice_head(model, train_graphs, val_graphs, device=device)


def train_slice_head(model, train_graphs, val_graphs, device=None, epochs=2000, lr=0.01,
                     weight_decay=0.0001, patience=100):
    """
    Stage 2 of train_two_stage: fit ONLY model.slice_head, on the node
    embeddings of the already-trained model. The model stays in eval mode
    (running BatchNorm statistics, no dropout), so the head sees exactly
    the embeddings inference computes, and nothing here can change the
    regression output. Full-batch Adam over every slice-labeled node,
    early stopping on validation cross-entropy - or on training
    cross-entropy if the validation windows carry no slice labels.
    """
    if device is None:
        device = get_device()
    model = model.to(device).eval()

    @torch.no_grad()
    def labeled_embeddings(graphs):
        feats, labels = [], []
        for g in graphs:
            g = g.to(device)
            if bool(g.slice_mask.any()):
                h = model.embed(g.x, g.edge_index, g.context, batch=None)
                feats.append(h[g.slice_mask])
                labels.append(g.y_slice[g.slice_mask])
        return (torch.cat(feats), torch.cat(labels)) if feats else (None, None)

    h_train, y_train = labeled_embeddings(train_graphs)
    if h_train is None:
        print("Stage 2 skipped: no slice-labeled nodes in the training windows.")
        return model
    h_val, y_val = labeled_embeddings(val_graphs)
    if h_val is None:
        print("WARNING: no slice-labeled validation nodes - stopping on training cross-entropy.")
        h_val, y_val = h_train, y_train

    head = model.slice_head
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = F.cross_entropy(head(h_train), y_train)  # h_train carries no graph: only the head learns
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_loss = F.cross_entropy(head(h_val), y_val).item()
        if val_loss < best_loss:
            best_loss, best_state, best_epoch, wait = val_loss, copy.deepcopy(head.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break

    head.load_state_dict(best_state)
    with torch.no_grad():
        val_acc = (head(h_val).argmax(dim=1) == y_val).float().mean().item()
    model.slice_best_epoch = best_epoch
    print(f"Stage 2: best epoch {best_epoch}, val cross-entropy {best_loss:.4f}, "
          f"val accuracy {val_acc:.3f} on {len(y_val)} labeled nodes")
    return model

@torch.no_grad()
def evaluate_detailed(model, graphs, scaler, clip_log1p=50.0, device=None, fused=False):
    model.eval()

    all_preds = []
    all_true = []
    all_slice_pred = []
    all_slice_true = []
    all_served = []  # every node predict_fused.py would report, target or not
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
        all_served.append(out[data.train_mask])

    preds = torch.cat(all_preds)
    true = torch.cat(all_true)

    # Share of predictions that are physically impossible (see
    # consistency_gaps) - over every served node, since that is what the
    # RAG receives, plus the real targets as a sanity check (should be 0).
    consistency = {
        "pred_served": consistency_violation_rates(torch.cat(all_served), scaler),
        "true":        consistency_violation_rates(true, scaler),
    }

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
            # After the clamp to >= 0 predict_fused.py applies (CLAMP_BOUNDS
            # floor; real >= 0 <=> log1p >= 0) - i.e. what the RAG receives.
            "mae_log1p_served": torch.abs(pl.clamp(min=0) - tl).mean().item(),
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
        "consistency": consistency,  # {"pred_served"/"true": {constraint: violation rate}}
    }

def print_results(tag, r):
    print(f"\n=== {tag} ===")
    print(f"  Windows:        {r['n_windows']}")
    print(f"  Loss (scaled):  {r['loss']:.4f}")

    for name, t in r["targets"].items():
        print(f"\n  ---- {name} ----")
        print("  -- Log1p space --")
        print(f"    MAE:            {t['mae_log1p']:.4f}")
        print(f"    MAE (served):   {t['mae_log1p_served']:.4f}")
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

    if r.get("consistency") is not None:
        c = r["consistency"]
        print(f"\n  ---- Physical consistency (violation rate) ----")
        for name in CONSISTENCY_CONSTRAINTS:
            print(f"    {name:<46} predictions={100 * c['pred_served'][name]:6.2f}%  "
                  f"targets={100 * c['true'][name]:6.2f}%")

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