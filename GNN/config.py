"""
GNN Pipeline Configuration

Edit ACTIVE_CSV to switch between datasets.
All scripts (preprocessing, features, baseline, graph_builder, train_gnn)
read from this file automatically.

Available CSVs are in GNN/data_csv/:
    AGV_normal.csv
    AGV_peak.csv
    AGV_emergency.csv
    RoboticArm_normal.csv
    RoboticArm_peak.csv
    RoboticArm_emergency.csv
    Drone_normal.csv
    Drone_peak.csv
    Drone_emergency.csv
"""

from pathlib import Path

# ============================================================
# EDIT THIS LINE TO SWITCH DATASET
# ============================================================
ACTIVE_CSV = "generated_flows.csv"
# ============================================================

# Resolved absolute path — do not edit
DATA_DIR  = Path(__file__).parent / "data_csv"
DATA_PATH = DATA_DIR / ACTIVE_CSV


def validate():
    """Check that the active CSV exists. Call at script startup."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\n[config.py] CSV not found: {DATA_PATH}"
            f"\nRun convert_all.py first, or check ACTIVE_CSV spelling."
        )
    return str(DATA_PATH)
