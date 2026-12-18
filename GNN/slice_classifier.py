import json
import math
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

# A script helye:
# GNN/slice_classifier.py
#
# A JSON predictionök:
# GNN/outputs/jsonpredictions/

SCRIPT_DIR = Path(__file__).resolve().parent
JSON_DIR = SCRIPT_DIR / "outputs" / "jsonpredictions"


# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "total_fwd_bytes",
    "total_bwd_bytes",
    "latency_proxy",
    "jitter_proxy",
    "packet_length_mean",
    "packet_length_std",
    "packet_length_variance",
]


# ============================================================
# FEATURE WEIGHTS
# ============================================================
#
# IMPORTANT:
#
# These are HEURISTIC weights.
# They are NOT ground-truth values from a paper.
#
# The purpose is to estimate:
#
# "Which slice profile does this flow resemble more?"
#
# not:
#
# "What slice is this flow actually using?"
#
# ============================================================

URLLC_WEIGHTS = {
    "total_fwd_bytes": 0.05,
    "total_bwd_bytes": 0.05,
    "latency_proxy": 0.30,
    "jitter_proxy": 0.25,
    "packet_length_mean": 0.10,
    "packet_length_std": 0.10,
    "packet_length_variance": 0.15,
}


EMBB_WEIGHTS = {
    "total_fwd_bytes": 0.25,
    "total_bwd_bytes": 0.20,
    "latency_proxy": 0.10,
    "jitter_proxy": 0.05,
    "packet_length_mean": 0.20,
    "packet_length_std": 0.10,
    "packet_length_variance": 0.10,
}


# ============================================================
# PROFILE TARGETS
# ============================================================
#
# Instead of simply saying "high = eMBB, low = URLLC",
# we define approximate profile centers in normalized space.
#
# These are deliberately soft profiles.
#
# URLLC:
#   lower latency/jitter
#   lower traffic volume
#   smaller / more regular packets
#
# eMBB:
#   higher traffic volume
#   larger packets
#
# ============================================================

URLLC_PROFILE = {
    "total_fwd_bytes": 0.20,
    "total_bwd_bytes": 0.20,
    "latency_proxy": 0.15,
    "jitter_proxy": 0.15,
    "packet_length_mean": 0.30,
    "packet_length_std": 0.20,
    "packet_length_variance": 0.15,
}


EMBB_PROFILE = {
    "total_fwd_bytes": 0.75,
    "total_bwd_bytes": 0.70,
    "latency_proxy": 0.45,
    "jitter_proxy": 0.40,
    "packet_length_mean": 0.70,
    "packet_length_std": 0.55,
    "packet_length_variance": 0.50,
}


# ============================================================
# CLASSIFICATION THRESHOLDS
# ============================================================

# Minimum similarity required before assigning a profile.

MIN_PROFILE_SCORE = 0.55

# If the two scores are this close, we consider the flow
# ambiguous rather than forcing URLLC/eMBB.

MIN_SCORE_DIFFERENCE = 0.08


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def safe_float(value):
    """
    Safely converts a value to float.

    Invalid / missing / NaN / infinity -> 0.0
    """

    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0

    if not np.isfinite(value):
        return 0.0

    # Network metrics should not be negative.
    return max(value, 0.0)


def log_transform(value):
    """
    Logarithmic transformation.

    This is important because CICFlowMeter values can span
    several orders of magnitude.

    Example:

        10              -> log1p(10)
        1,000           -> log1p(1000)
        10,000,000      -> log1p(10000000)

    This reduces the influence of extreme values.
    """

    value = safe_float(value)

    return math.log1p(value)


# ============================================================
# LOAD JSON FILES
# ============================================================

def load_json_files():
    """
    Loads all prediction JSON files.
    """

    files = sorted(JSON_DIR.glob("*.json"))

    predictions = []

    for file_path in files:

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            prediction = data.get("prediction")

            if not isinstance(prediction, dict):
                print(
                    f"WARNING: {file_path.name} "
                    f"does not contain a valid prediction object."
                )
                continue

            predictions.append(
                {
                    "file": file_path,
                    "data": data,
                    "prediction": prediction,
                }
            )

        except Exception as e:
            print(
                f"ERROR reading {file_path.name}: {e}"
            )

    return predictions


# ============================================================
# BUILD ROBUST REFERENCE DISTRIBUTION
# ============================================================

def build_reference_statistics(items):
    """
    Builds robust statistics from ALL predicted flows.

    We use:

        5th percentile
        25th percentile
        median
        75th percentile
        95th percentile

    instead of simple min/max.

    This prevents one extreme flow from determining the
    entire normalization range.
    """

    statistics = {}

    for feature in FEATURES:

        values = []

        for item in items:

            raw_value = item["prediction"].get(
                feature,
                0.0
            )

            value = log_transform(raw_value)

            values.append(value)

        if not values:

            statistics[feature] = {
                "p05": 0.0,
                "p25": 0.0,
                "p50": 0.0,
                "p75": 0.0,
                "p95": 1.0,
            }

            continue

        values = np.asarray(values, dtype=float)

        statistics[feature] = {
            "p05": float(np.percentile(values, 5)),
            "p25": float(np.percentile(values, 25)),
            "p50": float(np.percentile(values, 50)),
            "p75": float(np.percentile(values, 75)),
            "p95": float(np.percentile(values, 95)),
        }

    return statistics


# ============================================================
# ROBUST NORMALIZATION
# ============================================================

def robust_normalize(value, stats):
    """
    Robust 0..1 normalization.

    Uses the 5th and 95th percentile.

    Values below p05 -> 0
    Values above p95 -> 1

    Everything in between is linearly mapped.

    The input is logarithmically transformed first.
    """

    value = log_transform(value)

    p05 = stats["p05"]
    p95 = stats["p95"]

    if p95 <= p05:
        return 0.5

    normalized = (
        (value - p05)
        /
        (p95 - p05)
    )

    return float(
        np.clip(normalized, 0.0, 1.0)
    )


def normalize_prediction(
    prediction,
    statistics
):
    """
    Converts the seven raw prediction values into
    normalized 0..1 values.
    """

    normalized = {}

    for feature in FEATURES:

        value = prediction.get(
            feature,
            0.0
        )

        normalized[feature] = robust_normalize(
            value,
            statistics[feature]
        )

    return normalized


# ============================================================
# PROFILE DISTANCE
# ============================================================

def weighted_profile_distance(
    normalized,
    profile,
    weights
):
    """
    Calculates weighted Euclidean distance between
    a flow and a slice profile.

    Distance:
        0 -> very similar
        larger -> less similar
    """

    weighted_squared_distance = 0.0
    total_weight = 0.0

    for feature in FEATURES:

        x = normalized[feature]
        target = profile[feature]
        weight = weights[feature]

        difference = x - target

        weighted_squared_distance += (
            weight * difference * difference
        )

        total_weight += weight

    if total_weight == 0:
        return float("inf")

    return math.sqrt(
        weighted_squared_distance
        /
        total_weight
    )


# ============================================================
# DISTANCE -> SIMILARITY
# ============================================================

def distance_to_similarity(distance):
    """
    Converts profile distance to similarity.

    0 distance -> similarity 1
    larger distance -> lower similarity

    Exponential decay prevents scores from becoming
    artificially binary.
    """

    # Controls how quickly similarity falls with distance.
    temperature = 2.0

    similarity = math.exp(
        -temperature * distance
    )

    return float(
        np.clip(similarity, 0.0, 1.0)
    )


# ============================================================
# CLASSIFICATION
# ============================================================

def classify(urlcc_score, embb_score):
    """
    Assigns:

        URLLC
        eMBB
        Other

    based on similarity and separation.
    """

    best_score = max(
        urlcc_score,
        embb_score
    )

    difference = abs(
        urlcc_score - embb_score
    )

    # Neither profile is sufficiently similar.
    if best_score < MIN_PROFILE_SCORE:
        return "Other"

    # Both profiles are too similar.
    if difference < MIN_SCORE_DIFFERENCE:
        return "Other"

    if urlcc_score > embb_score:
        return "URLLC"

    return "eMBB"


# ============================================================
# CONFIDENCE
# ============================================================

def calculate_confidence(
    urlcc_score,
    embb_score,
    classification
):
    """
    Calculates a conservative confidence-like value.

    IMPORTANT:
        This is NOT a calibrated probability.

    It measures how clearly the best profile wins.

    The output is deliberately prevented from becoming
    1.000 for almost every flow.
    """

    best_score = max(
        urlcc_score,
        embb_score
    )

    difference = abs(
        urlcc_score - embb_score
    )

    # --------------------------------------------------------
    # Other
    # --------------------------------------------------------

    if classification == "Other":

        # Low confidence for ambiguous cases.
        confidence = (
            0.50 * best_score
            +
            0.20 * difference
        )

        return float(
            np.clip(
                confidence,
                0.0,
                0.59
            )
        )

    # --------------------------------------------------------
    # Classified flow
    # --------------------------------------------------------

    # Absolute profile similarity contributes 55%.
    #
    # Separation between profiles contributes 45%.

    confidence = (
        0.55 * best_score
        +
        0.45 * difference
    )

    # Conservative cap.
    confidence = min(
        confidence,
        0.95
    )

    return float(
        np.clip(
            confidence,
            0.0,
            0.95
        )
    )


# ============================================================
# CLASSIFY ONE FLOW
# ============================================================

def classify_prediction(
    prediction,
    statistics
):
    """
    Complete classification pipeline for one flow.
    """

    normalized = normalize_prediction(
        prediction,
        statistics
    )

    # --------------------------------------------------------
    # Calculate profile distances
    # --------------------------------------------------------

    urlcc_distance = weighted_profile_distance(
        normalized,
        URLLC_PROFILE,
        URLLC_WEIGHTS
    )

    embb_distance = weighted_profile_distance(
        normalized,
        EMBB_PROFILE,
        EMBB_WEIGHTS
    )

    # --------------------------------------------------------
    # Convert distance to similarity
    # --------------------------------------------------------

    urlcc_similarity = distance_to_similarity(
        urlcc_distance
    )

    embb_similarity = distance_to_similarity(
        embb_distance
    )

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    classification = classify(
        urlcc_similarity,
        embb_similarity
    )

    confidence = calculate_confidence(
        urlcc_similarity,
        embb_similarity,
        classification
    )

    # --------------------------------------------------------
    # Return all information
    # --------------------------------------------------------

    return {
        "recommended_slice": classification,

        "confidence": round(
            confidence,
            4
        ),

        "scores": {
            "URLLC": round(
                urlcc_similarity,
                4
            ),
            "eMBB": round(
                embb_similarity,
                4
            ),
        },

        "score_difference": round(
            abs(
                urlcc_similarity
                -
                embb_similarity
            ),
            4
        ),

        "profile_distances": {
            "URLLC": round(
                urlcc_distance,
                4
            ),
            "eMBB": round(
                embb_distance,
                4
            ),
        },

        "normalized_features": {
            key: round(
                value,
                4
            )
            for key, value in normalized.items()
        },

        "classification_type":
            "heuristic_similarity",

        "ground_truth":
            False,

        "description":
            (
                "The predicted flow is assigned to the "
                "network slice profile it most closely "
                "resembles based on seven predicted "
                "traffic characteristics. This is a "
                "heuristic affinity score, not ground-truth "
                "5G slice classification."
            ),
    }


# ============================================================
# PROCESS ALL JSON FILES
# ============================================================

def process_all_files():

    print("=" * 70)
    print("Network Slice Affinity Classifier")
    print("=" * 70)

    print()

    if not JSON_DIR.exists():

        print(
            f"ERROR: Directory does not exist:\n"
            f"{JSON_DIR}"
        )

        return

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    items = load_json_files()

    print(
        f"Found {len(items)} JSON files."
    )

    if not items:
        return

    print()

    # --------------------------------------------------------
    # Build reference statistics
    # --------------------------------------------------------

    statistics = build_reference_statistics(
        items
    )

    print(
        "Reference distribution built using "
        "log1p + robust percentile normalization."
    )

    print()

    # --------------------------------------------------------
    # Print reference statistics
    # --------------------------------------------------------

    print("Reference ranges:")

    for feature in FEATURES:

        stats = statistics[feature]

        print(
            f"  {feature:<25} "
            f"p05={stats['p05']:.3f}  "
            f"p50={stats['p50']:.3f}  "
            f"p95={stats['p95']:.3f}"
        )

    print()

    print("-" * 70)

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    counts = {
        "URLLC": 0,
        "eMBB": 0,
        "Other": 0,
    }

    # --------------------------------------------------------
    # Process every file
    # --------------------------------------------------------

    for item in items:

        file_path = item["file"]
        data = item["data"]
        prediction = item["prediction"]

        try:

            result = classify_prediction(
                prediction,
                statistics
            )

            # ------------------------------------------------
            # Add / replace classifier result
            # ------------------------------------------------

            data["slice_classifier"] = result

            # ------------------------------------------------
            # Save JSON
            # ------------------------------------------------

            with open(
                file_path,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    data,
                    f,
                    indent=4,
                    ensure_ascii=False
                )

            # ------------------------------------------------
            # Count
            # ------------------------------------------------

            label = result[
                "recommended_slice"
            ]

            counts[label] += 1

            # ------------------------------------------------
            # Console output
            # ------------------------------------------------

            scores = result["scores"]

            print(
                f"{file_path.name}: "
                f"{label:<5} "
                f"confidence="
                f"{result['confidence']:.3f} "
                f"| "
                f"URLLC="
                f"{scores['URLLC']:.3f} "
                f"| "
                f"eMBB="
                f"{scores['eMBB']:.3f}"
            )

        except Exception as e:

            print(
                f"ERROR processing "
                f"{file_path.name}: {e}"
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("Classification summary")
    print("=" * 70)

    print(
        f"URLLC : {counts['URLLC']}"
    )

    print(
        f"eMBB  : {counts['eMBB']}"
    )

    print(
        f"Other : {counts['Other']}"
    )

    print(
        f"Total : {sum(counts.values())}"
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    process_all_files()