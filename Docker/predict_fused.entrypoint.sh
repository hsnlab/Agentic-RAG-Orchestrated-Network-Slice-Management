#!/usr/bin/env bash
# Entrypoint for the predict_fused container.
#
# Supplies two overrides that make the trained checkpoint portable off the
# machine it was trained on:
#
#   --data-path        The fused checkpoint was trained in CSV mode where
#                      gnn_config resolves the dataset to ../Engine/iot_flows.csv.
#                      That path isn't present here, so point directly at the
#                      dataset copied into the image (or a bind-mounted one).
#
#   --lstm-checkpoint  The fused checkpoint stores an ABSOLUTE path to the LSTM
#                      weights from the training host (a Windows path). Override
#                      it with the LSTM checkpoint shipped in the image.
#
# Any extra args passed to `docker run ... predict-fused <args>` are forwarded
# to predict_fused.py and override these defaults (e.g. --out '' to print only).
set -euo pipefail

DATA_PATH="${DATA_PATH:-/app/data/iot_flows.csv}"
LSTM_CHECKPOINT="${LSTM_CHECKPOINT:-/app/GNN/outputs/lstm_weights.pt}"
SAVE_PATH="${SAVE_PATH:-/app/GNN/outputs/trained_fused_model.pt}"

exec python predict_fused.py \
    --data-path "${DATA_PATH}" \
    --lstm-checkpoint "${LSTM_CHECKPOINT}" \
    --save-path "${SAVE_PATH}" \
    "$@"
