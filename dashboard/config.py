"""Dashboard Configuration and Constants for FEMTO-ST Bearing RUL Models.

Defines repository paths, model mappings, color palettes, operational conditions,
life stage partitions, and artifact schema expectations.
"""
from __future__ import annotations

from pathlib import Path

# Repository root (d:/Femto/femto)
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

# Exported Benchmark Artifact Paths
PREDICTIONS_1MIN_PATH = REPORTS_DIR / "benchmark_predictions_1min.csv.gz"
PREDICTIONS_PARQUET_PATH = REPORTS_DIR / "benchmark_predictions.parquet"
METADATA_PATH = REPORTS_DIR / "model_performance_metadata.csv"
SUMMARY_PATH = REPORTS_DIR / "model_performance_summary.csv"

# Benchmark Pinned Epoch Configuration (LOBO-CV derived, pinned for final test evaluation)
BENCHMARK_PINNED_EPOCHS = {
    "mlp": 1,
    "lstm": 1,
    "gru": 1,
    "cnn1d": 2,
    "cnn_lstm": 1,
}

# Model Architecture Definitions
MODELS = ["mlp", "lstm", "gru", "cnn1d", "cnn_lstm"]

MODEL_NAMES = {
    "mlp": "MLP",
    "lstm": "LSTM",
    "gru": "GRU",
    "cnn1d": "1D-CNN",
    "cnn_lstm": "CNN-LSTM",
}

# Distinct, professional color palette for models (accessible on dark and light themes)
MODEL_COLORS = {
    "mlp": "#1F77B4",       # Muted Blue
    "lstm": "#FF7F0E",      # Safety Orange
    "gru": "#2CA02C",       # Forest Green
    "cnn1d": "#9467BD",     # Purple
    "cnn_lstm": "#D62728",  # Crimson Red
}

GROUND_TRUTH_COLOR = "#111111"
GROUND_TRUTH_STYLE = "dash"

# Operating Conditions and Test Bearings (IEEE PHM 2012 Challenge)
OPERATING_CONDITIONS = {
    "Condition 1 (1800 rpm, 4000 N)": [
        "Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing1_6", "Bearing1_7"
    ],
    "Condition 2 (1650 rpm, 4200 N)": [
        "Bearing2_3", "Bearing2_4", "Bearing2_5", "Bearing2_6", "Bearing2_7"
    ],
    "Condition 3 (1500 rpm, 5000 N)": [
        "Bearing3_3"
    ],
}

ALL_TEST_BEARINGS = [
    bearing for bearings in OPERATING_CONDITIONS.values() for bearing in bearings
]
TEST_BEARINGS = ALL_TEST_BEARINGS

BEARING_CONDITION_MAP = {
    bearing: cond for cond, bearings in OPERATING_CONDITIONS.items() for bearing in bearings
}

# Bearing Cuts (number of snapshots available at test truncation / evaluation cut)
TEST_BEARING_CUTS = {
    "Bearing1_3": 1802, "Bearing1_4": 1139, "Bearing1_5": 2302, "Bearing1_6": 2302,
    "Bearing1_7": 1502, "Bearing2_3": 1202, "Bearing2_4": 612, "Bearing2_5": 2002,
    "Bearing2_6": 572, "Bearing2_7": 172, "Bearing3_3": 352,
}

# Life Stage Partitions (fractions of bearing run-to-failure lifetime)
LIFE_STAGES = [0.0, 0.25, 0.5, 0.75, 1.0]
LIFE_STAGE_LABELS = [
    "0%-25% (Early Life)",
    "25%-50% (Mid Life)",
    "50%-75% (Degradation Onset)",
    "75%-100% (Terminal Runout)",
]

# Schema Specifications for Verification
PREDICTION_REQUIRED_COLUMNS = [
    "model",
    "seed",
    "bearing",
    "snapshot_idx",
    "elapsed_time_min",
    "rul_true_min",
    "rul_pred_min",
    "prediction_error_min",
    "rul_std_min",
    "is_cut_point",
    "degrading_at_cut",
    "phm_accuracy_at_cut",
    "phm_penalty_at_cut",
]

METADATA_REQUIRED_COLUMNS = [
    "model",
    "seed",
    "lobo_selected_epochs",
    "training_epochs",
    "epoch_selection_duration_s",
    "train_duration_s",
    "inference_duration_s",
    "inference_latency_ms_per_window",
    "parameter_count",
    "trainable_parameter_count",
    "model_size_kb",
]

SUMMARY_REQUIRED_COLUMNS = [
    "model",
    "lobo_selected_epochs",
    "training_epochs",
    "parameter_count",
    "model_size_kb",
    "epoch_selection_duration_s",
    "train_duration_mean_s",
    "train_duration_std_s",
    "inference_duration_mean_s",
    "inference_duration_std_s",
    "inference_latency_ms_mean",
    "runs",
]
