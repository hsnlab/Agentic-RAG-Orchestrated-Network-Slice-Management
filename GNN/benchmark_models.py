"""
benchmark_models.py
===================
Published graph models re-implemented for benchmark.py. Neither was built
for our task (per-node forecasts of the 7 targets for the next horizon,
from a window of CICFlowMeter flows), so each one keeps its published
architecture and training recipe and changes only what our data forces:
inputs, outputs and the train/val/test windows. Every adaptation is listed
in the model's section below - say so in the paper.

  AHSTGNN       Wang et al., "Adaptive Hybrid Spatial-Temporal Graph Neural
                Network for Cellular Traffic Prediction", arXiv 2303.00498
                (China Mobile). Network: the authors' code, unchanged
                (ahstgnn_model.py).
  NetFlow MGAE  "Forecasting individual NetFlows using a predictive masked
                graph autoencoder", arXiv 2604.20483 (2026). No code
                released; re-implemented from the paper.

Both train on the training windows, early-stop on the validation windows
and predict the test windows - the same windows, nodes and targets as
every other method in benchmark.py. Their outputs are in the target
scaler's space; benchmark.py scores them in log1p like the rest.
"""

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import HeteroConv, SAGEConv

from ahstgnn_model import gwnet
from graph_builder import TARGET_COLS
from train_gnn import regression_mask


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_log1p(scaled, scaler):
    return scaled.double().cpu().numpy() * scaler.scale_ + scaler.mean_


def _progress(name, epoch, mae, best, wait, t0, every=10):
    """One line every `every` epochs (and the first): these models train
    silently otherwise, for minutes per seed on VARIoT."""
    if epoch == 0 or (epoch + 1) % every == 0:
        since = f" | {wait} epochs without improvement" if wait is not None else ""
        print(f"  {name} epoch {epoch + 1:>4} | val MAE (scaled) {mae:.4f} | best {best:.4f}{since} | "
              f"{(time.time() - t0) / (epoch + 1):.1f} s/epoch", flush=True)


# ===========================================================================
# AHSTGNN
# ===========================================================================
# Adaptations (the network is the authors' gwnet, unchanged):
#  - Nodes: our IPs (the fixed node set of every window graph) instead of
#    cells. One time step = one window (stride flows apart) instead of a
#    10-minute slot.
#  - Input per node and step: the window's node features (graph x), the
#    node's own values of the 7 target fields in that window (log1p,
#    target-scaled - its "traffic"; the published model forecasts traffic
#    from its own history, like our persistence baseline) and an
#    active-in-window flag. Published: 1 channel (traffic volume).
#  - Recent / daily / weekly branches: our windows have no daily or weekly
#    period (they are counted in flows, and 5G-CGAD covers 2 h), so the
#    three branches get the last SEQ_LEN windows at lags 1, 2 and 4 -
#    the same three-scale structure, without calendar periods.
#  - Output: the 7 targets for the next horizon (out_dim=7, one step)
#    instead of the next 6 traffic values.
#  - Static graph for the GAT (supports[0]): which IPs exchanged a flow in
#    any training window, plus self-loops. The adaptive graph is learned,
#    as published (--addaptadj --randomadj).
#  - Loss: MAE on the nodes with a target (published: masked MAE on all
#    cells). Early stopping on validation MAE (published: fixed epochs).
# Kept: SEQ_LEN 6, nhid 32, skip 256, end 512, 2 blocks x 2 layers, kernel
# 2, 4 GAT heads, dropout 0.3, Adam lr 1e-3, weight decay 1e-4, gradient
# clip 5, batch 64 (train.py / engine.py defaults).

AHSTGNN_SEQ_LEN = 6
AHSTGNN_LAGS = (1, 2, 4)


def _ahstgnn_steps(graphs, frames, ip_to_idx, scaler):
    """(steps, C, N): per window, node features + own target-field values
    + active flag - the per-step input of every node."""
    n = graphs[0].num_nodes
    out = []
    for g, (feat, _) in zip(graphs, frames, strict=True):
        past = np.zeros((n, len(TARGET_COLS)), dtype=np.float32)
        own = feat.groupby("Source IP")[TARGET_COLS].mean()
        idx = own.index.map(ip_to_idx).to_numpy()
        past[idx] = (own.values - scaler.mean_) / scaler.scale_
        active = g.train_mask.cpu().float().unsqueeze(1)
        out.append(torch.cat([g.x.cpu(), torch.from_numpy(past) * active, active], dim=1).T)
    return torch.stack(out)


def _ahstgnn_inputs(steps, idx):
    """The three branches for windows idx: (B, C, N, SEQ_LEN + 1) each, the
    last step being the window itself, zeros before the first window, and
    engine.py's one-step left pad."""
    t = torch.arange(AHSTGNN_SEQ_LEN - 1, -1, -1)
    branches = []
    for lag in AHSTGNN_LAGS:
        src = idx[:, None] - lag * t[None, :]                     # (B, T)
        x = steps[src.clamp(min=0)] * (src >= 0)[..., None, None]  # (B, T, C, N)
        branches.append(F.pad(x.permute(0, 2, 3, 1), (1, 0, 0, 0)))
    return branches


def ahstgnn_cache(train_g, val_g, test_g, frames, ip_to_idx, scaler):
    """Every window's per-step input, targets and masks (train, val, test
    in order), plus the GAT's static adjacency from the training windows."""
    graphs = train_g + val_g + test_g
    frames = [f for split in frames for f in split]
    n = graphs[0].num_nodes
    adj = torch.eye(n)
    for g in train_g:
        e = g.edge_index.cpu()
        adj[e[0], e[1]] = 1.0
    # .cpu(): earlier methods may have moved the graphs to the GPU
    # (PyG's Data.to works in place)
    return dict(
        steps=_ahstgnn_steps(graphs, frames, ip_to_idx, scaler),
        y=torch.stack([g.y.cpu() for g in graphs]),
        reg=torch.stack([regression_mask(g).cpu() for g in graphs]),
        served=torch.stack([g.train_mask.cpu() for g in graphs]),
        adj=adj)


def ahstgnn_network(device, n_nodes, in_dim, adj):
    """The authors' gwnet with the published settings (see above)."""
    return gwnet(device, n_nodes, dropout=0.3, supports=[adj.to(device)], gcn_bool=True,
                 addaptadj=True, aptinit=None, in_dim=in_dim, out_dim=len(TARGET_COLS),
                 residual_channels=32, dilation_channels=32, skip_channels=256,
                 end_channels=512).to(device)


def ahstgnn_forward(model, steps, idx, device):
    """Predictions (B, N, 7) in target-scaler space for windows idx of steps."""
    out = model([x.to(device) for x in _ahstgnn_inputs(steps, idx)])  # (B, 7, N, 1)
    return out[..., 0].transpose(1, 2)


def ahstgnn_batch(n_nodes):
    # Dense GAT attention is (batch, steps, nodes, nodes) per head: the
    # published batch of 64 fits for ~100 nodes; VARIoT's 768 need less.
    return 64 if n_nodes <= 128 else 8


def fit_ahstgnn(c, n_tr, n_va, seed, device, epochs, patience):
    """Trains on windows [0, n_tr) of cache c, early-stops on the next n_va.
    Returns (model with the best validation weights, best val MAE scaled)."""
    splits = (torch.arange(n_tr), torch.arange(n_tr, n_tr + n_va))
    n_nodes = c["steps"].shape[2]
    batch = ahstgnn_batch(n_nodes)

    seed_everything(seed)
    dev = device
    model = ahstgnn_network(dev, n_nodes, c["steps"].shape[1], c["adj"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def forward(idx):
        return ahstgnn_forward(model, c["steps"], idx, dev)

    @torch.no_grad()
    def predict(idx):
        model.eval()
        return torch.cat([forward(idx[i:i + batch]) for i in range(0, len(idx), batch)])

    def val_mae():
        idx = splits[1]
        mask = c["reg"][idx].to(dev)
        return float((predict(idx) - c["y"][idx].to(dev)).abs()[mask].mean())

    print(f"AHSTGNN: {n_tr} train / {n_va} val windows, {n_nodes} nodes, batch {batch}, "
          f"patience {patience}", flush=True)
    t0 = time.time()
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for b in splits[0][torch.randperm(n_tr)].split(batch):
            mask = c["reg"][b].to(dev)
            if not bool(mask.any()):
                continue
            loss = (forward(b) - c["y"][b].to(dev)).abs()[mask].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        mae = val_mae()
        if mae < best:
            best, best_state, wait = mae, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        _progress("AHSTGNN", epoch, mae, best, wait, t0)
        if wait >= patience:
            break
    print(f"AHSTGNN: best val MAE (scaled) {best:.4f}, stopped after epoch {epoch + 1}")
    model.load_state_dict(best_state)
    model.eval()
    return model, best


@torch.no_grad()
def ahstgnn_predict(model, c, idx, device):
    """Predictions (len(idx), N, 7) on the CPU, target-scaler space."""
    model.eval()
    batch = ahstgnn_batch(c["steps"].shape[2])
    return torch.cat([ahstgnn_forward(model, c["steps"], idx[i:i + batch], device).cpu()
                      for i in range(0, len(idx), batch)])


def train_ahstgnn(ctx, seed, max_epochs=None):
    """Returns (pred_reg, pred_served) for the test windows, log1p."""
    if "ahstgnn" not in ctx.cache:
        ctx.cache["ahstgnn"] = ahstgnn_cache(ctx.train_g, ctx.val_g, ctx.test_g, ctx.frames,
                                             ctx.ip_to_idx, ctx.scaler)
    c = ctx.cache["ahstgnn"]
    n_tr, n_va = len(ctx.train_g), len(ctx.val_g)
    model, _ = fit_ahstgnn(c, n_tr, n_va, seed, ctx.device, max_epochs or ctx.epochs, ctx.patience)

    test = torch.arange(n_tr + n_va, n_tr + n_va + len(ctx.test_g))
    pred = ahstgnn_predict(model, c, test, ctx.device)
    reg = torch.cat([pred[i][c["reg"][k]] for i, k in enumerate(test)])
    served = torch.cat([pred[i][c["served"][k]] for i, k in enumerate(test)])
    return to_log1p(reg, ctx.scaler), to_log1p(served, ctx.scaler)


# ===========================================================================
# NetFlow masked graph autoencoder (MGAE)
# ===========================================================================
# As published: per window, a heterogeneous bidirectional graph of IP,
# Port and Connection nodes - IP and Port nodes with placeholder features
# (ones), one Connection node per flow carrying its features (numerical
# ones L2-normalised, protocol one-hot); a GraphSAGE encoder; connection
# features masked with a learnable token and random edge dropping during
# training; an MLP feature decoder (no edge index) and a dot-product
# structure decoder with learnable weights; loss
# alpha * StructLoss + (1 - alpha) * FeatLoss; 75 epochs, batch 64, 2
# gradient-accumulation steps.
# Adaptations:
#  - Feature decoder: from each IP node's embedding to that IP's 7 targets
#    for the next horizon (published: the next window's connection
#    features). Structure decoder: which IP pairs exchange a flow in the
#    next horizon (published: the next window's graph structure).
#  - Port nodes: our pipeline's port categories (well-known, registered,
#    dynamic; preprocessing.categorize_port). Published: 8 port nodes
#    (Table I lists 0, 53, 123, 443, well-known, registered, dynamic).
#  - Windows: ours (overlapping, purged temporal split), not the paper's
#    non-overlapping 512-flow windows with a random split.
#  - Not given in the paper, chosen here: 2 GraphSAGE layers, 128 hidden
#    (as our GraphSAGE), mean aggregation, mask ratio 0.5 (GraphMAE's
#    default), edge drop 0.2, alpha 0.5, MSE feature loss, BCE structure
#    loss with one random negative pair per positive, Adam lr 1e-3, the
#    epoch with the best validation MAE kept.

MGAE_EDGE_TYPES = [("ip", "src", "conn"), ("ip", "dst", "conn"),
                   ("port", "sport", "conn"), ("port", "dport", "conn")]
MGAE_N_PORTS = 3  # preprocessing.categorize_port's categories
MGAE_NOT_FEATURES = ("Source IP", "Destination IP", "Timestamp", "Slice", "Source Port",
                     "Destination Port")


def mgae_columns(feat):
    """(numeric, protocol one-hot) columns of a connection node's features.
    The one-hots depend on which protocols the data has, so a saved model
    keeps its training columns (predict_mgae.py reindexes to them)."""
    proto = [c for c in feat.columns if c.startswith("Protocol_")]
    numeric = [c for c in feat.columns if c not in proto and c not in MGAE_NOT_FEATURES]
    return numeric, proto


def _mgae_graph(g, feat, tgt, ip_to_idx, columns=None):
    """One window's heterogeneous graph; the targets, masks and next-horizon
    IP pairs ride along on the IP nodes. columns: mgae_columns() of the
    training data (default: this window's)."""
    h = HeteroData()
    n = g.num_nodes
    numeric, proto = columns or mgae_columns(feat)
    x = feat.reindex(columns=numeric, fill_value=0).to_numpy(np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    onehot = feat.reindex(columns=proto, fill_value=0).to_numpy(np.float32)
    h["conn"].x = torch.from_numpy(np.hstack([x, onehot]))
    h["ip"].x = torch.ones(n, 1)
    h["port"].x = torch.ones(MGAE_N_PORTS, 1)
    conn = torch.arange(len(feat))
    ends = {"src": feat["Source IP"].map(ip_to_idx), "dst": feat["Destination IP"].map(ip_to_idx),
            "sport": feat["Source Port"], "dport": feat["Destination Port"]}
    for s, rel, d in MGAE_EDGE_TYPES:
        e = torch.stack([torch.from_numpy(ends[rel].to_numpy(dtype=np.int64, copy=True)), conn])
        h[s, rel, d].edge_index = e
        h[d, f"rev_{rel}", s].edge_index = e.flip(0)

    pairs = np.unique(np.sort(np.stack([tgt["Source IP"].map(ip_to_idx).to_numpy(),
                                        tgt["Destination IP"].map(ip_to_idx).to_numpy()], 1), 1), axis=0)
    h["ip", "future", "ip"].edge_index = torch.as_tensor(pairs.T, dtype=torch.long).reshape(2, -1)
    h["ip"].y = g.y.cpu()  # g may be on the GPU after an earlier method
    h["ip"].reg_mask = regression_mask(g).cpu()
    h["ip"].served_mask = g.train_mask.cpu()
    return h


class MaskedGraphAutoencoder(nn.Module):
    def __init__(self, conn_dim, metadata, hidden=128, num_layers=2, out_dim=len(TARGET_COLS),
                 dropout=0.3, mask_ratio=0.5, edge_drop=0.2):
        super().__init__()
        self.mask_ratio, self.edge_drop, self.dropout = mask_ratio, edge_drop, dropout
        self.mask_token = nn.Parameter(torch.zeros(1, conn_dim))
        self.inp = nn.ModuleDict({"ip": nn.Linear(1, hidden), "port": nn.Linear(1, hidden),
                                  "conn": nn.Linear(conn_dim, hidden)})
        self.encoder = nn.ModuleList([
            HeteroConv({et: SAGEConv(hidden, hidden, aggr="mean") for et in metadata[1]
                        if et[1] != "future"}, aggr="sum") for _ in range(num_layers)])
        self.feat_decoder = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
        self.struct_weight = nn.Parameter(torch.ones(hidden))
        self.struct_bias = nn.Parameter(torch.zeros(1))

    def encode(self, h):
        x_conn = h["conn"].x
        if self.training and self.mask_ratio > 0:
            masked = torch.rand(len(x_conn), device=x_conn.device) < self.mask_ratio
            x_conn = torch.where(masked[:, None], self.mask_token, x_conn)
        z = {"ip": self.inp["ip"](h["ip"].x), "port": self.inp["port"](h["port"].x),
             "conn": self.inp["conn"](x_conn)}
        edges = {et: e for et, e in h.edge_index_dict.items() if et[1] != "future"}
        if self.training and self.edge_drop > 0:
            edges = {et: e[:, torch.rand(e.shape[1], device=e.device) >= self.edge_drop]
                     for et, e in edges.items()}
        for conv in self.encoder:
            z = {k: F.dropout(F.relu(v), self.dropout, self.training) for k, v in conv(z, edges).items()}
        return z["ip"]

    def forward(self, h):
        z = self.encode(h)
        return self.feat_decoder(z), z

    def struct_logits(self, z, pairs):
        return (z[pairs[0]] * self.struct_weight * z[pairs[1]]).sum(-1) + self.struct_bias


def _negative_pairs(pos, batch, ptr):
    """One random IP pair from the same window per positive pair."""
    graph = batch[pos[0]]
    size = ptr[graph + 1] - ptr[graph]
    other = ptr[graph] + (torch.rand(len(graph), device=pos.device) * size).long()
    return torch.stack([pos[0], other])


def mgae_graphs(graphs, frames, ip_to_idx, columns=None):
    return [_mgae_graph(g, feat, tgt, ip_to_idx, columns) for g, (feat, tgt) in zip(graphs, frames)]


@torch.no_grad()
def mgae_predict(model, graphs, mask_name, device, batch_size=64):
    """Predictions (target-scaler space) of the IP nodes in each graph's
    mask_name mask, concatenated in graph order."""
    model.eval()
    out = []
    for b in DataLoader(graphs, batch_size=batch_size):
        b = b.to(device)
        out.append(model(b)[0][b["ip"][mask_name]])
    return torch.cat(out)


def fit_mgae(train_h, val_h, seed, device, epochs=75, batch_size=64, accumulate=2, alpha=0.5):
    """Trains on train_h; keeps the epoch with the best validation MAE.
    Returns (model, best val MAE scaled)."""
    seed_everything(seed)
    dev = device
    model = MaskedGraphAutoencoder(train_h[0]["conn"].x.shape[1], train_h[0].metadata()).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(train_h, batch_size=batch_size, shuffle=True)

    def predict(graphs, mask_name):
        return mgae_predict(model, graphs, mask_name, dev, batch_size)

    val_y = torch.cat([h["ip"].y[h["ip"].reg_mask] for h in val_h]).to(dev)
    print(f"NetFlow MGAE: {len(train_h)} train / {len(val_h)} val windows, {epochs} epochs", flush=True)
    t0 = time.time()
    best, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        for step, b in enumerate(loader, 1):
            b = b.to(dev)
            pred, z = model(b)
            mask = b["ip"].reg_mask
            feat_loss = F.mse_loss(pred[mask], b["ip"].y[mask]) if bool(mask.any()) else pred.sum() * 0
            pos = b["ip", "future", "ip"].edge_index
            neg = _negative_pairs(pos, b["ip"].batch, b["ip"].ptr)
            logits = torch.cat([model.struct_logits(z, pos), model.struct_logits(z, neg)])
            labels = torch.cat([torch.ones(pos.shape[1]), torch.zeros(neg.shape[1])]).to(dev)
            struct_loss = (F.binary_cross_entropy_with_logits(logits, labels) if len(labels)
                           else logits.sum() * 0)  # no flows in any of these horizons
            ((alpha * struct_loss + (1 - alpha) * feat_loss) / accumulate).backward()
            if step % accumulate == 0 or step == len(loader):
                opt.step()
                opt.zero_grad()
        mae = float((predict(val_h, "reg_mask") - val_y).abs().mean())
        if mae < best:
            best, best_state = mae, copy.deepcopy(model.state_dict())
        _progress("NetFlow MGAE", epoch, mae, best, None, t0)
    print(f"NetFlow MGAE: best val MAE (scaled) {best:.4f} over {epoch + 1} epochs")
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def train_mgae(ctx, seed, epochs=75, batch_size=64, accumulate=2, alpha=0.5):
    """Returns (pred_reg, pred_served) for the test windows, log1p."""
    if "mgae" not in ctx.cache:
        ctx.cache["mgae"] = [mgae_graphs(gs, fs, ctx.ip_to_idx)
                             for gs, fs in zip((ctx.train_g, ctx.val_g, ctx.test_g), ctx.frames)]
    train_h, val_h, test_h = ctx.cache["mgae"]
    model, _ = fit_mgae(train_h, val_h, seed, ctx.device, min(epochs, ctx.epochs), batch_size,
                        accumulate, alpha)
    return (to_log1p(mgae_predict(model, test_h, "reg_mask", ctx.device, batch_size), ctx.scaler),
            to_log1p(mgae_predict(model, test_h, "served_mask", ctx.device, batch_size), ctx.scaler))
