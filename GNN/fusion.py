"""
fusion.py
=========
Bridges the flow-indexed LSTM (lookback=48 flows) and the flow-indexed GNN
(window_size=750 flows) via an *as-of join in flow-count space* — no time
grid, no bucketing

Why this works
---------------
Both models are already indexed by flow order, not clock time — the GNN's
build_windowed_graphs() slices df.iloc[i:i+750], and the LSTM's lookback is
just the last 48 rows of the same series. So instead of a third grid, we
query the already-trained LSTM at exactly the flow indices where each GNN
feature-window closes (i.e. i+750 for window i), using the model's native
48-flow lookback, and read off its pooled attention context vector instead
of its scalar prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

from network_traffic_model import TrafficLSTM, _device


# ──────────────────────────────────────────────────────────────────────────
# 0. Canonical shared dataframe — fixes the filter_outliers mismatch
# ──────────────────────────────────────────────────────────────────────────

def load_canonical_df(data_path: str, filter_outliers: bool = True):
    """
    The ONE preprocess() call both models should derive their data from.
    Returns the dataframe in flow order, ready to feed both:
      series = df["Flow Bytes/s"].values.astype(np.float32)   # -> LSTM
      df                                                       # -> GNN windows
    so that flow index k means the same physical flow to both models.

    filter_outliers defaults to True here to match graph_builder.py's
    current default.
    """
    from preprocessing import preprocess
    return preprocess(data_path, filter_outliers=filter_outliers)


# ──────────────────────────────────────────────────────────────────────────
# 1. Context extraction — the "as-of" query
# ──────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_context_at_indices(
    model: TrafficLSTM,
    series: np.ndarray,
    indices,
    lookback: int = 48,
    batch_size: int = 256,
    device=None,
) -> np.ndarray:
    """
    For each flow index i in `indices`, build the model's native lookback
    window series[i-lookback:i] and run it through the LSTM, returning the
    attention-pooled context vector (NOT the scalar Flow-Bytes/s prediction).

    Parameters
    ----------
    model    : Trained TrafficLSTM — use whichever checkpoint (pretrained
               vs fine-tuned) matches the domain of `series`.
    series   : 1-D float32 array, flow-ordered, identically preprocessed to
               what the model was trained on.
    indices  : Flow indices to query — typically GNN window boundaries.
               Each index i must satisfy i >= lookback.
    lookback : Must match the lookback the model was trained with (default
               48).

    Returns
    -------
    contexts : (len(indices), num_hidden // 2) float32 array, row-aligned
               with `indices`.
    """
    if device is None:
        device = _device()
    model = model.to(device)
    model.eval()

    indices = np.asarray(indices, dtype=np.int64)
    bad = indices[indices < lookback]
    if len(bad):
        raise ValueError(
            f"{len(bad)} index/indices < lookback ({lookback}); the LSTM "
            f"needs {lookback} preceding flows to build a window. The "
            f"first GNN window boundary must be >= lstm_lookback flows "
            f"into the stream."
        )
    if indices.max() > len(series):
        raise ValueError(
            f"Index {indices.max()} exceeds series length {len(series)}."
        )

    windows = np.stack(
        [series[i - lookback:i] for i in indices]
    ).astype(np.float32)[:, :, np.newaxis]              # (N, lookback, 1)

    contexts = []
    for start in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[start:start + batch_size]).to(device)
        _, ctx = model(batch, return_context=True)
        contexts.append(ctx.cpu().numpy())

    return np.concatenate(contexts, axis=0)


# ──────────────────────────────────────────────────────────────────────────
# 2. GNN window boundaries — where to query
# ──────────────────────────────────────────────────────────────────────────

def gnn_window_boundaries(
    n_flows: int,
    gnn_window: int = 750,
    lstm_lookback: int = 48,
    stride: int | None = None,
) -> np.ndarray:
    """
    Flow indices at which each GNN window closes — the as-of points the
    LSTM context should be evaluated at.

    Parameters
    ----------
    stride : Step between consecutive window closes. Defaults to
             `gnn_window` (non-overlapping windows, matches your current
             GNN setup). Pass a smaller stride (e.g. 75) if you want
             overlapping GNN windows for more training samples — common
             when 750-flow windows leave you with very few windows per
             dataset. The as-of join works identically either way.

    Any boundary before `lstm_lookback` is dropped (the LSTM has nothing
    to look back on yet).
    """
    stride = stride or gnn_window
    boundaries = np.arange(gnn_window, n_flows + 1, stride, dtype=np.int64)
    return boundaries[boundaries >= lstm_lookback]


def build_gnn_context(
    model: TrafficLSTM,
    series: np.ndarray,
    gnn_window: int = 750,
    lstm_lookback: int = 48,
    stride: int | None = None,
    device=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convenience wrapper: compute one LSTM context vector per GNN window
    boundary in `series`.

    Returns
    -------
    boundaries : (M,) flow indices where each GNN window closes.
    contexts   : (M, num_hidden // 2) LSTM context, row-aligned with
                 `boundaries`. contexts[k] belongs with the GNN window
                 covering series[boundaries[k]-gnn_window : boundaries[k]]
                 (or, for overlapping windows, whatever window your GNN
                 pipeline built ending at boundaries[k]).
    """
    boundaries = gnn_window_boundaries(
        len(series), gnn_window, lstm_lookback, stride=stride
    )
    contexts = extract_context_at_indices(
        model, series, boundaries, lookback=lstm_lookback, device=device
    )
    return boundaries, contexts


# ──────────────────────────────────────────────────────────────────────────
# 3. Fusion layer — inject LSTM context into GNN node embeddings
# ──────────────────────────────────────────────────────────────────────────

class LSTMContextFusion(nn.Module):
    """
    Injects one LSTM context vector (one per GNN window) into that window's
    GNN node embeddings. Drop this in between your GNN's message-passing
    layers and its prediction head.

    mode="film"   : Feature-wise Linear Modulation — context predicts a
                    per-channel scale (gamma) and shift (beta) applied to
                    every node's embedding. Cheap, and lets the LSTM signal
                    (e.g. "we're mid-burst") modulate the GNN's existing
                    representation rather than just padding it with extra
                    dims.
    mode="concat" : Concatenate the (broadcast) context vector onto every
                    node embedding, then project back down.
    """

    def __init__(self, lstm_context_dim: int, gnn_hidden_dim: int, mode: str = "film"):
        super().__init__()
        self.mode = mode
        if mode == "concat":
            self.proj = nn.Linear(gnn_hidden_dim + lstm_context_dim, gnn_hidden_dim)
        elif mode == "film":
            self.to_gamma_beta = nn.Linear(lstm_context_dim, 2 * gnn_hidden_dim)
        else:
            raise ValueError(f"Unknown fusion mode: {mode!r}")

    def forward(self, node_embeddings: torch.Tensor, context_vector: torch.Tensor) -> torch.Tensor:
        """
        node_embeddings : (num_nodes, gnn_hidden_dim) — GNN output. Can be a
                           single graph or a PyG-batched multi-graph tensor.
        context_vector  : Any of
                           (lstm_context_dim,)             — one window
                           (1, lstm_context_dim)           — one window, unbatched Data
                           (num_nodes, lstm_context_dim)   — already per-node, e.g.
                                                              batch.context[batch.batch]
                                                              for a PyG-batched multi-
                                                              graph training step.
                           All three are normalized to (num_nodes, D) here so both
                           fusion modes (film's broadcasting multiply and concat's
                           torch.cat) work identically regardless of caller.
        """
        if context_vector.dim() == 1:
            context_vector = context_vector.unsqueeze(0)
        if context_vector.size(0) == 1 and node_embeddings.size(0) != 1:
            context_vector = context_vector.expand(node_embeddings.size(0), -1)
        if self.mode == "concat":
            return self.proj(torch.cat([node_embeddings, context_vector], dim=-1))
        gamma, beta = self.to_gamma_beta(context_vector).chunk(2, dim=-1)
        return gamma * node_embeddings + beta


# ──────────────────────────────────────────────────────────────────────────
# 4. Example end-to-end wiring (adapt to your actual GNN class)
# ──────────────────────────────────────────────────────────────────────────

def example_usage():
    """
    Sketch of the full loop against the REAL graph_builder.py / train_gnn.py
    API. See train_fused.py for the working end-to-end script.
    """
    from network_traffic_model import load_model
    from graph_builder import build_windowed_graphs_from_df

    # 1. ONE canonical dataframe — both models derive from this.
    BASE_DIR = Path(__file__).resolve().parent
    csv_path = BASE_DIR / "data_csv/iot_flows.csv"
    df = load_canonical_df(str(csv_path))
    series = df["Flow Bytes/s"].values.astype(np.float32)  # already log1p'd

    # 2. LSTM checkpoint matching this domain.
    ckpt_path = BASE_DIR / "ckpt" / "pretrained_weights.pt"
    lstm_model = load_model(str(ckpt_path), num_hidden=64, dropout=0.2)

    # 3. GNN windows, each carrying its own as-of LSTM context (see
    #    graph_builder.build_windowed_graphs_from_df for how contexts get
    #    attached to each Data object as data.context).
    train_graphs, val_graphs, test_graphs, ip_to_idx, ns, es, ts = \
        build_windowed_graphs_from_df(
            df, window_size=750,
            lstm_model=lstm_model, lstm_series=series, lstm_lookback=48,
        )
    # train_graphs[k].context is now a (1, num_hidden//2) tensor.


if __name__ == "__main__":
    example_usage()
