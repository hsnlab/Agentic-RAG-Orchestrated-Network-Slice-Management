"""
fusion.py
=========
Bridges the flow-indexed LSTM (lookback=48 flows) and the flow-indexed GNN
(window_size=750 flows) via an *as-of join in flow-count space*

Why this works
---------------
Both models are already indexed by flow order, not clock time - the GNN's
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

from network_traffic_model import TrafficLSTM, _device


# ──────────────────────────────────────────────────────────────────────────
# 0. Canonical shared dataframe - fixes the filter_outliers mismatch
# ──────────────────────────────────────────────────────────────────────────

def load_canonical_df(data_path: str | None = None, filter_outliers: bool = True,
                       min_flows: int | None = None, label_slices: bool = False):
    """
    preprocess() call both models should derive their data from.
    Returns the dataframe in flow order, ready to feed both:
      series = df["Flow Bytes/s"].values.astype(np.float32)   # -> LSTM
      df                                                       # -> GNN windows
    so that flow index k means the same physical flow to both models.

    filter_outliers defaults to True here to match graph_builder.py's
    current default.

    data_path=None (default) - defers to gnn_config.get_dataframe(), which
    reads gnn_config.DATA_SOURCE ("csv" or "influx") and returns the raw
    flow data from whichever source is configured, then runs it through
    preprocessing.preprocess_df(). This is what lets train_fused.py /
    predict_fused.py work unchanged against InfluxDB - just flip
    DATA_SOURCE in gnn_config.py.

    data_path="some/file.csv" - unchanged explicit-CSV behavior, always
    reads that file regardless of DATA_SOURCE. Still useful for one-off
    runs against a specific dataset (e.g. predict_fused.py's --data-path
    override) without touching the global config.

    min_flows - passed through to gnn_config.get_dataframe() (influx path
    only; no-op for an explicit data_path or DATA_SOURCE=="csv", which
    already read the whole file). Lets a caller like predict_fused.py
    request "at least window_size flows" for one live inference window
    without depending on gnn_config.INFLUX_FLOW_COUNT, which is tuned for
    training's very different need (a large historical pull to build many
    windows, not one fresh one).

    label_slices - passed through to preprocessing.preprocess_df's
    include_slice_label. Default False so predict_fused.py (live/unlabeled
    traffic) and any other existing caller are unaffected; train_fused.py's
    run_fused_training() passes True explicitly. See
    preprocessing.preprocess_df's docstring and slice_labeling.py for what
    this actually does - it's a training-time-only signal derived from the
    dataset's device/app Label column and no-ops safely if that column
    isn't present.
    """
    from preprocessing import preprocess, preprocess_df

    if data_path is not None:
        return preprocess(data_path, filter_outliers=filter_outliers,
                           include_slice_label=label_slices)

    import gnn_config
    raw_df = gnn_config.get_dataframe(min_flows=min_flows)
    return preprocess_df(raw_df, filter_outliers=filter_outliers,
                          include_slice_label=label_slices)


# ──────────────────────────────────────────────────────────────────────────
# 1. Context extraction - the "as-of" query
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
    attention-pooled context vector.

    Parameters
    ----------
    model    : Trained TrafficLSTM checkpoint - must match the domain of
               `series` (i.e. trained on the same kind of traffic).
    series   : 1-D float32 array, flow-ordered, identically preprocessed to
               what the model was trained on.
    indices  : Flow indices to query - typically GNN window boundaries.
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
# 2. GNN window boundaries - where to query
# ──────────────────────────────────────────────────────────────────────────

def gnn_window_boundaries(
    n_flows: int,
    gnn_window: int = 750,
    lstm_lookback: int = 48,
    stride: int | None = None,
) -> np.ndarray:
    """
    Flow indices at which each GNN window closes - the as-of points the
    LSTM context should be evaluated at.

    Parameters
    ----------
    stride : Step between consecutive window closes. Defaults to
             `gnn_window` (non-overlapping windows). Pass a smaller stride (e.g. 75) for
             overlapping GNN windows for more training samples
             dataset.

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
                 covering series[boundaries[k]-gnn_window : boundaries[k]].
    """
    boundaries = gnn_window_boundaries(
        len(series), gnn_window, lstm_lookback, stride=stride
    )
    contexts = extract_context_at_indices(
        model, series, boundaries, lookback=lstm_lookback, device=device
    )
    return boundaries, contexts


# ──────────────────────────────────────────────────────────────────────────
# 3. Fusion layer - inject LSTM context into GNN node embeddings
# ──────────────────────────────────────────────────────────────────────────

class LSTMContextFusion(nn.Module):
    """
    Injects one LSTM context vector (one per GNN window) into that window's
    GNN node embeddings.

    mode="film"   : Feature-wise Linear Modulation - context predicts a
                    per-channel scale (gamma) and shift (beta) applied to
                    every node's embedding. Cheap, and lets the LSTM signal
                    (e.g. bursts) modulate the GNN's existing
                    representation rather than just padding it with extra
                    dims.
    mode="concat" : Concatenate the (broadcast) context vector onto every
                    node embedding, then project back down. Simpler, more
                    parameters.

    Identity init + residual gate
    -------------------------------
    Both modes are constructed so the module is an exact no-op at
    initialization: output == node_embeddings, regardless of context.

    - film's `to_gamma_beta` and concat's `proj` are zero-initialized
      (weight AND bias). film additionally predicts gamma as `1 + delta`
      rather than `delta` directly, so a zero-initialized layer gives
      gamma=1, beta=0 (pass-through) instead of gamma=0 (zeroing out the
      embedding). Without this, a freshly-initialized nn.Linear outputs
      small random gamma/beta immediately, meaning the very first forward
      pass already distorts otherwise-good GNN embeddings by an amount
      unrelated to the actual context - training then has to spend its
      early steps undoing that self-inflicted damage before it can learn
      anything useful, and can get stuck doing neither ("FiLM collapsing
      to a global constant").
    - `self.gate`, a single learnable scalar initialized to 1.0, additionally
      scales the fusion branch's contribution: output = node_embeddings +
      gate * (fused - node_embeddings). Identity-at-init does NOT depend
      on this value - `fused` already equals `node_embeddings` exactly
      whenever to_gamma_beta/proj output zero, regardless of what gate is
      - so gate starts at 1.0, not 0.0: initializing it to 0 creates a
      dead gradient zone (verified empirically), since the gradient to
      to_gamma_beta/proj is itself scaled by gate. With gate=0, those
      layers get exactly zero gradient and can never move away from zero,
      which means gate's own gradient (proportional to how much `fused`
      differs from `node_embeddings`) stays zero too - neither can ever
      start learning; a permanently inert fusion branch. Starting at 1.0
      lets to_gamma_beta/proj train normally from step one, while gate
      remains free to shrink toward 0 later if training decides the
      fusion branch isn't earning its keep for some inputs - it's a
      learned "how much do I trust this" lever, not a suppressor.
    """

    def __init__(self, lstm_context_dim: int, gnn_hidden_dim: int, mode: str = "film"):
        super().__init__()
        self.mode = mode
        if mode == "concat":
            self.proj = nn.Linear(gnn_hidden_dim + lstm_context_dim, gnn_hidden_dim)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        elif mode == "film":
            self.to_gamma_beta = nn.Linear(lstm_context_dim, 2 * gnn_hidden_dim)
            nn.init.zeros_(self.to_gamma_beta.weight)
            nn.init.zeros_(self.to_gamma_beta.bias)
        else:
            raise ValueError(f"Unknown fusion mode: {mode!r}")

        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, node_embeddings: torch.Tensor, context_vector: torch.Tensor) -> torch.Tensor:
        """
        node_embeddings : (num_nodes, gnn_hidden_dim) - GNN output. Can be a
                           single graph or a PyG-batched multi-graph tensor.
        context_vector  : Any of
                           (lstm_context_dim,)             - one window
                           (1, lstm_context_dim)           - one window, unbatched Data
                           (num_nodes, lstm_context_dim)   - already per-node, e.g.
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
            delta = self.proj(torch.cat([node_embeddings, context_vector], dim=-1))
            fused = node_embeddings + delta        # delta=0 at init -> identity
        else:
            gamma_delta, beta = self.to_gamma_beta(context_vector).chunk(2, dim=-1)
            gamma = 1.0 + gamma_delta                # gamma=1, beta=0 at init -> identity
            fused = gamma * node_embeddings + beta

        return node_embeddings + self.gate * (fused - node_embeddings)


# ──────────────────────────────────────────────────────────────────────────
# 4. Example end-to-end wiring
# ──────────────────────────────────────────────────────────────────────────

def example_usage():
    """
    Sketch of the full loop against the graph_builder.py / train_gnn.py
    API. NOT the real training entry point - that's train_fused.py's
    run_fused_training(), which does this same wiring for real (LSTM
    checkpoint resolved from the fused checkpoint, actual train/eval/save).
    This function exists purely to show the shape of the pipeline.

    data_path=None here (same default as everywhere else) means this now
    respects gnn_config.DATA_SOURCE - so running this file directly no
    longer crashes just because a demo CSV path doesn't exist
    """
    from network_traffic_model import load_model
    from graph_builder import build_windowed_graphs_from_df

    # 1. ONE canonical dataframe - both models derive from this.
    df = load_canonical_df(data_path=None)
    series = df["Flow Bytes/s"].values.astype(np.float32)  # already log1p'd

    # 2. LSTM checkpoint matching this domain.
    lstm_model = load_model("gnn/outputs/lstm_weights.pt", num_hidden=128, dropout=0.2)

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
    print(
        "fusion.py's example_usage() is a wiring sketch, not the real "
        "training entry point. For actual training, run:\n"
        "    python train_fused.py\n"
        "Running the demo now anyway, against gnn_config.DATA_SOURCE...\n"
    )
    example_usage()