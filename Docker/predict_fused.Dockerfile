# syntax=docker/dockerfile:1
#
# Container for GNN/predict_fused.py (CPU inference).
#
# Build from the REPO ROOT (not from Docker/) so the build context
# contains GNN/, GNN_models/ and the dataset CSV:
#
#   docker build -f Docker/predict_fused.Dockerfile -t predict-fused .
#
# Run (writes predictions back to the mounted outputs dir):
#
#   docker run --rm -v "$PWD/GNN/outputs:/app/GNN/outputs" predict-fused
#
# Python 3.11 (not 3.12): the only released scikit-fuzzy on PyPI (0.4.2)
# still imports the stdlib `imp` module, which was removed in 3.12. Its
# 3.12 fix is in git but unreleased, so pin to 3.11 to use the published
# wheel. network_traffic_model.py (imported by predict_fused.py) needs
# scikit-fuzzy.
FROM python:3.11-slim

# System libs matplotlib/scipy wheels expect at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Install Python deps first for better layer caching. torch + torch_geometric
# come from the CPU-only wheel index so no CUDA is pulled in.
COPY Docker/predict_fused.requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements.txt

# Application code + trained models + default dataset.
COPY GNN/ /app/GNN/
COPY GNN_models/ /app/GNN_models/
# gnn_config.py (CSV mode) resolves the dataset to ../Engine/iot_flows.csv.
# The real file lives at the repo root, so place it where the entrypoint's
# --data-path points. See docker-entrypoint.sh.
COPY iot_flows.csv /app/data/iot_flows.csv

COPY Docker/predict_fused.entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# predict_fused.py imports its siblings as top-level modules (import
# gnn_config, from fusion import ...), so run it from inside GNN/.
WORKDIR /app/GNN

ENTRYPOINT ["/app/entrypoint.sh"]
