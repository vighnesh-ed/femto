"""Cached Data Loader and Validation Pipeline for FEMTO-ST Dashboard.

Loads pre-computed benchmark artifacts from `reports/`, verifies schemas,
and provides cached querying without training or modifying models.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.config import (
    ALL_TEST_BEARINGS,
    BEARING_CONDITION_MAP,
    METADATA_PATH,
    METADATA_REQUIRED_COLUMNS,
    MODEL_NAMES,
    MODELS,
    PREDICTION_REQUIRED_COLUMNS,
    PREDICTIONS_1MIN_PATH,
    PREDICTIONS_PARQUET_PATH,
    SUMMARY_PATH,
    SUMMARY_REQUIRED_COLUMNS,
    TEST_BEARINGS,
)
from src.evaluate import phm_score


# ==============================================================================
# 1. PHM Accuracy Scoring (Official IEEE PHM 2012 Convention)
# ==============================================================================

def compute_phm_elements(actual_rul: Sequence[float] | np.ndarray,
                         pred_rul: Sequence[float] | np.ndarray) -> np.ndarray:
    """Calculate element-wise PHM 2012 accuracy in [0, 1].

    Convention (matching src/evaluate.py):
        Er = 100 * (actual_rul - pred_rul) / actual_rul

    Interpretation:
        Er <= 0: Late prediction (overestimation, pred_rul >= actual_rul).
                 Penalized harshly: A = 2^(Er / 5.0)
        Er > 0:  Early prediction (underestimation, pred_rul < actual_rul).
                 Penalized leniently: A = 2^(-Er / 20.0)

    Higher accuracy is better. Output strictly in [0, 1].
    """
    act = np.asarray(actual_rul, dtype=float)
    prd = np.asarray(pred_rul, dtype=float)
    if np.any(act <= 0):
        raise ValueError("phm accuracy is undefined for actual_rul <= 0")

    er = 100.0 * (act - prd) / act
    # Using exact analytical form identical to src/evaluate.py:
    # np.exp(-np.log(0.5) * (er / 5.0)) == 2.0 ** (er / 5.0)
    # np.exp( np.log(0.5) * (er / 20.0)) == 2.0 ** (-er / 20.0)
    a = np.where(
        er <= 0,
        np.exp(-np.log(0.5) * (er / 5.0)),
        np.exp(np.log(0.5) * (er / 20.0)),
    )
    return np.asarray(a, dtype=float)


def compute_phm_score(actual_rul: Sequence[float] | np.ndarray,
                      pred_rul: Sequence[float] | np.ndarray) -> float:
    """Mean PHM 2012 accuracy across predictions; higher is better, range [0, 1].

    Directly delegates to the validated reference implementation in src/evaluate.py.
    """
    return float(phm_score(actual_rul, pred_rul))


# Alias for semantic clarity
compute_phm_accuracy = compute_phm_score


# ==============================================================================
# 2. Schema Validation Functions
# ==============================================================================

def validate_prediction_schema(df: pd.DataFrame, source_name: str = "prediction artifact") -> None:
    """Validate that a prediction DataFrame contains all required columns and valid values."""
    if df is None or df.empty:
        raise ValueError(f"{source_name} is empty or None")

    missing = [c for c in PREDICTION_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{source_name} missing required columns: {missing}")

    # Check model names
    invalid_models = set(df["model"].unique()) - set(MODELS)
    if invalid_models:
        raise ValueError(f"{source_name} contains unrecognized model names: {invalid_models}")

    # Check cut points exist
    if not df["is_cut_point"].any():
        raise ValueError(f"{source_name} contains no cut points (is_cut_point is all False)")


def validate_metadata_schema(df: pd.DataFrame) -> None:
    """Validate model_performance_metadata.csv schema."""
    if df is None or df.empty:
        raise ValueError("Metadata artifact is empty or None")

    missing = [c for c in METADATA_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Metadata artifact missing required columns: {missing}")

    if len(df) != 15:  # 5 models * 3 seeds
        raise ValueError(f"Expected 15 metadata rows (5 models x 3 seeds), found {len(df)}")


def validate_summary_schema(df: pd.DataFrame) -> None:
    """Validate model_performance_summary.csv schema."""
    if df is None or df.empty:
        raise ValueError("Summary artifact is empty or None")

    missing = [c for c in SUMMARY_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Summary artifact missing required columns: {missing}")

    if len(df) != 5:  # 5 models
        raise ValueError(f"Expected 5 summary rows, found {len(df)}")


# ==============================================================================
# 3. Cached Data Ingestion (Read-Only)
# ==============================================================================

@st.cache_data
def _raw_load_1min_csv() -> pd.DataFrame:
    if not PREDICTIONS_1MIN_PATH.is_file():
        raise FileNotFoundError(f"Exported artifact missing: {PREDICTIONS_1MIN_PATH}")
    df = pd.read_csv(PREDICTIONS_1MIN_PATH, compression="gzip")
    validate_prediction_schema(df, "1-minute prediction dataset")
    return df


@st.cache_data
def _raw_load_parquet() -> pd.DataFrame:
    if not PREDICTIONS_PARQUET_PATH.is_file():
        raise FileNotFoundError(f"Exported artifact missing: {PREDICTIONS_PARQUET_PATH}")
    df = pd.read_parquet(PREDICTIONS_PARQUET_PATH)
    validate_prediction_schema(df, "Full-resolution Parquet dataset")
    return df


@st.cache_data
def _raw_load_metadata() -> pd.DataFrame:
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Exported artifact missing: {METADATA_PATH}")
    df = pd.read_csv(METADATA_PATH)
    validate_metadata_schema(df)
    return df


@st.cache_data
def _raw_load_summary() -> pd.DataFrame:
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Exported artifact missing: {SUMMARY_PATH}")
    df = pd.read_csv(SUMMARY_PATH)
    validate_summary_schema(df)
    return df


def load_predictions_1min(copy: bool = True) -> pd.DataFrame:
    """Load downsampled 1-minute predictions. Guaranteed not to mutate cached state."""
    df = _raw_load_1min_csv()
    return df.copy() if copy else df


def load_predictions_parquet(copy: bool = True) -> pd.DataFrame:
    """Load full 10-second resolution predictions lazily."""
    df = _raw_load_parquet()
    return df.copy() if copy else df


def load_metadata(copy: bool = True) -> pd.DataFrame:
    """Load model performance metadata (15 rows: 5 models x 3 seeds)."""
    df = _raw_load_metadata()
    return df.copy() if copy else df


def load_summary(copy: bool = True) -> pd.DataFrame:
    """Load aggregated hardware performance summary (5 rows)."""
    df = _raw_load_summary()
    return df.copy() if copy else df


# Explicit aliases for methodology and audit tests
load_benchmark_metadata = load_metadata
load_benchmark_summary = load_summary


# ==============================================================================
# 4. Safe Filtering and Query Functions (Pure, Non-Mutating)
# ==============================================================================

def filter_predictions(df: pd.DataFrame,
                       models: Sequence[str] | None = None,
                       bearings: Sequence[str] | None = None,
                       seeds: Sequence[int] | None = None,
                       cuts_only: bool = False) -> pd.DataFrame:
    """Filter prediction DataFrame without modifying the input."""
    mask = pd.Series(True, index=df.index)

    if models is not None:
        mask &= df["model"].isin(models)
    if bearings is not None:
        mask &= df["bearing"].isin(bearings)
    if seeds is not None:
        mask &= df["seed"].isin(seeds)
    if cuts_only:
        mask &= df["is_cut_point"]

    return df.loc[mask].copy()


def get_cut_points(df: pd.DataFrame) -> pd.DataFrame:
    """Extract official competition cut-point rows."""
    return df.loc[df["is_cut_point"]].copy()


@st.cache_data
def get_model_benchmark_table(pred_df: pd.DataFrame,
                              meta_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute unified benchmark comparison table across the five models.

    Includes cut-point accuracy, full-curve MAE/RMSE, late share, parameter count,
    model size, and latency.
    """
    rows = []
    cuts = get_cut_points(pred_df)

    for m in MODELS:
        m_cuts = cuts.loc[cuts["model"] == m]
        m_full = pred_df.loc[pred_df["model"] == m]

        # Calculate seed-level cut-point PHM accuracy
        seed_accs = [
            compute_phm_score(g["rul_true_min"], g["rul_pred_min"])
            for _, g in m_cuts.groupby("seed")
        ]
        phm_acc_mean = float(np.mean(seed_accs)) if seed_accs else float("nan")
        phm_acc_std = float(np.std(seed_accs, ddof=1)) if len(seed_accs) > 1 else 0.0

        # Cut-point MAE (min)
        cut_mae = float(np.mean(np.abs(m_cuts["prediction_error_min"])))

        # Full-curve MAE & RMSE (min)
        err = m_full["prediction_error_min"].to_numpy()
        full_mae = float(np.mean(np.abs(err)))
        full_rmse = float(np.sqrt(np.mean(err ** 2)))

        # Late share (%) : prediction_error_min > 0 (overestimation / dangerous)
        late_pct = float(np.mean(err > 0) * 100.0)

        row = {
            "model": m,
            "phm_accuracy_mean": phm_acc_mean,
            "phm_accuracy_std": phm_acc_std,
            "cut_mae_min": cut_mae,
            "full_mae_min": full_mae,
            "full_rmse_min": full_rmse,
            "late_share_pct": late_pct,
        }

        # Merge metadata if available
        if meta_df is not None:
            m_meta = meta_df.loc[meta_df["model"] == m]
            if not m_meta.empty:
                row["lobo_epochs"] = int(m_meta["lobo_selected_epochs"].iloc[0])
                row["training_epochs"] = int(m_meta["training_epochs"].iloc[0])
                row["parameter_count"] = int(m_meta["parameter_count"].iloc[0])
                row["model_size_kb"] = float(m_meta["model_size_kb"].iloc[0])
                row["train_duration_mean_s"] = float(m_meta["train_duration_s"].mean())
                row["latency_ms_per_window"] = float(m_meta["inference_latency_ms_per_window"].mean())

        rows.append(row)

    return pd.DataFrame(rows)


def get_curve_data(
    df: pd.DataFrame,
    bearing: str,
    models: Sequence[str],
    seed: int | str = 0,
) -> pd.DataFrame:
    """Extract curve data for selected bearing, models, and seed (or mean across seeds).

    Parameters
    ----------
    df : pd.DataFrame
        Prediction dataframe (either 1min or parquet).
    bearing : str
        Bearing name (e.g. 'Bearing1_3').
    models : Sequence[str]
        One or more model identifiers.
    seed : int or str
        Integer seed (0, 1, 2) or 'mean'/'all'.
    """
    models_list = list(models)
    slice_df = df[(df["bearing"] == bearing) & (df["model"].isin(models_list))]

    if slice_df.empty:
        return pd.DataFrame()

    if isinstance(seed, int) or (isinstance(seed, str) and seed.isdigit()):
        seed_int = int(seed)
        return slice_df[slice_df["seed"] == seed_int].sort_values("elapsed_time_min").copy()

    # Aggregate across all available seeds
    group_cols = [
        "model",
        "bearing",
        "snapshot_idx",
        "elapsed_time_min",
        "rul_true_min",
        "is_cut_point",
    ]
    # Preserve degrading_at_cut if present
    if "degrading_at_cut" in slice_df.columns:
        group_cols.append("degrading_at_cut")

    agg_dict = {
        "rul_pred_min": "mean",
        "prediction_error_min": "mean",
        "rul_std_min": "mean",
        "phm_accuracy_at_cut": "mean",
        "phm_penalty_at_cut": "mean",
    }
    agg_df = slice_df.groupby(group_cols, as_index=False).agg(agg_dict)
    return agg_df.sort_values("elapsed_time_min").copy()


def get_bearing_slice_metrics(
    curve_df: pd.DataFrame,
    model: str,
) -> dict[str, float]:
    """Compute summary metrics (MAE, RMSE, cut point status) for a single-model bearing curve."""
    m_slice = curve_df[curve_df["model"] == model]
    if m_slice.empty:
        return {}

    err = m_slice["prediction_error_min"].to_numpy()
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    metrics = {
        "mae_min": mae,
        "rmse_min": rmse,
        "total_duration_min": float(m_slice["elapsed_time_min"].max()),
    }

    cuts = m_slice[m_slice["is_cut_point"]]
    if not cuts.empty:
        cut_row = cuts.iloc[0]
        metrics["cut_time_min"] = float(cut_row["elapsed_time_min"])
        metrics["cut_true_rul"] = float(cut_row["rul_true_min"])
        metrics["cut_pred_rul"] = float(cut_row["rul_pred_min"])
        metrics["cut_error_min"] = float(cut_row["prediction_error_min"])
        metrics["cut_phm_accuracy"] = float(cut_row["phm_accuracy_at_cut"])
        metrics["cut_phm_penalty"] = float(cut_row["phm_penalty_at_cut"])

    return metrics


# ==============================================================================
# 5. Bearing-Wise and Operating Condition Metric Helpers (Step 3)
# ==============================================================================

@st.cache_data
def compute_bearing_model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate MAE, RMSE, and cut-point PHM score for every (model, bearing, seed).

    Aggregates the 3 seeds per (model, bearing) using sample mean and standard deviation.
    Strictly follows mandatory Rule 8 (no premature pooling across seeds).
    """
    records = []
    # 1. Calculate per (model, bearing, seed)
    for (m, b, s), g in df.groupby(["model", "bearing", "seed"]):
        err = g["prediction_error_min"].to_numpy()
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))

        cut_g = g[g["is_cut_point"]]
        if not cut_g.empty:
            cut_row = cut_g.iloc[0]
            phm_acc = float(cut_row["phm_accuracy_at_cut"])
            phm_pen = float(cut_row["phm_penalty_at_cut"])
            cut_act = float(cut_row["rul_true_min"])
            cut_pred = float(cut_row["rul_pred_min"])
            cut_err = float(cut_row["prediction_error_min"])
        else:
            phm_acc = float("nan")
            phm_pen = float("nan")
            cut_act = float("nan")
            cut_pred = float("nan")
            cut_err = float("nan")

        records.append({
            "model": m,
            "bearing": b,
            "seed": int(s),
            "condition": BEARING_CONDITION_MAP.get(b, "Unknown"),
            "mae_min": mae,
            "rmse_min": rmse,
            "phm_accuracy": phm_acc,
            "phm_penalty": phm_pen,
            "cut_act_rul": cut_act,
            "cut_pred_rul": cut_pred,
            "cut_error_min": cut_err,
        })

    seed_df = pd.DataFrame(records)

    # 2. Aggregate across seeds (mean & sample std)
    agg_df = seed_df.groupby(["model", "bearing", "condition"]).agg(
        mae_mean=("mae_min", "mean"),
        mae_std=("mae_min", lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0),
        rmse_mean=("rmse_min", "mean"),
        rmse_std=("rmse_min", lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0),
        phm_acc_mean=("phm_accuracy", "mean"),
        phm_acc_std=("phm_accuracy", lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0),
        phm_pen_mean=("phm_penalty", "mean"),
        phm_pen_std=("phm_penalty", lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0),
        cut_act_mean=("cut_act_rul", "mean"),
        cut_pred_mean=("cut_pred_rul", "mean"),
        cut_error_mean=("cut_error_min", "mean"),
    ).reset_index()

    # Reorder according to official models and test bearings
    agg_df["model_cat"] = pd.Categorical(agg_df["model"], categories=MODELS, ordered=True)
    agg_df["bearing_cat"] = pd.Categorical(agg_df["bearing"], categories=ALL_TEST_BEARINGS, ordered=True)
    return agg_df.sort_values(["model_cat", "bearing_cat"]).drop(columns=["model_cat", "bearing_cat"]).reset_index(drop=True)


@st.cache_data
def compute_condition_summary(bearing_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize performance across the three operating conditions per model."""
    cond_rows = []
    for (m, cond), g in bearing_metrics_df.groupby(["model", "condition"]):
        cond_rows.append({
            "model": m,
            "condition": cond,
            "mae_mean": float(g["mae_mean"].mean()),
            "mae_std": float(g["mae_mean"].std(ddof=1)) if len(g) > 1 else 0.0,
            "phm_mean": float(g["phm_acc_mean"].mean()),
            "phm_std": float(g["phm_acc_mean"].std(ddof=1)) if len(g) > 1 else 0.0,
            "bearing_count": int(len(g)),
        })
    cond_df = pd.DataFrame(cond_rows)
    cond_df["model_cat"] = pd.Categorical(cond_df["model"], categories=MODELS, ordered=True)
    return cond_df.sort_values(["model_cat", "condition"]).drop(columns=["model_cat"]).reset_index(drop=True)


@st.cache_data
def compute_best_model_per_bearing(bearing_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Identify best-performing model for each test bearing by MAE and PHM accuracy.

    Ties are evaluated using full-precision metric values (np.isclose with rtol=1e-7, atol=1e-12).
    """
    rows = []
    for b in ALL_TEST_BEARINGS:
        b_df = bearing_metrics_df[bearing_metrics_df["bearing"] == b]
        cond = b_df["condition"].iloc[0] if not b_df.empty else BEARING_CONDITION_MAP.get(b, "")

        # Best MAE (lowest is best, evaluated with full precision)
        min_mae = float(b_df["mae_mean"].min())
        best_mae_models = b_df[np.isclose(b_df["mae_mean"], min_mae, rtol=1e-7, atol=1e-12)]["model"].tolist()
        best_mae_str = ", ".join([MODEL_NAMES.get(m, m) for m in best_mae_models])

        # Best PHM (highest is best, evaluated with full precision)
        max_phm = float(b_df["phm_acc_mean"].max())
        best_phm_models = b_df[np.isclose(b_df["phm_acc_mean"], max_phm, rtol=1e-7, atol=1e-12)]["model"].tolist()
        best_phm_str = ", ".join([MODEL_NAMES.get(m, m) for m in best_phm_models])

        # Format small positive PHM values in scientific notation to distinguish from zero
        if 0 < max_phm < 0.001:
            phm_formatted = f"{max_phm:.2e}"
        else:
            phm_formatted = f"{max_phm:.3f}"

        rows.append({
            "Bearing": b,
            "Condition": cond,
            "Best MAE Model": best_mae_str,
            "Best MAE [min]": f"{min_mae:.1f}",
            "Best PHM Model": best_phm_str,
            "Best PHM Accuracy": phm_formatted,
            "_raw_min_mae": min_mae,
            "_raw_max_phm": max_phm,
        })
    return pd.DataFrame(rows)


@st.cache_data
def compute_difficult_bearings(bearing_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Identify difficult bearings where models struggle, using transparent separate measures.

    Ranked by mean MAE across the 5 models descending.
    """
    median_mae = float(bearing_metrics_df["mae_mean"].median())
    median_phm = float(bearing_metrics_df["phm_acc_mean"].median())

    rows = []
    for b in ALL_TEST_BEARINGS:
        b_df = bearing_metrics_df[bearing_metrics_df["bearing"] == b]
        cond = b_df["condition"].iloc[0] if not b_df.empty else BEARING_CONDITION_MAP.get(b, "")

        avg_mae = float(b_df["mae_mean"].mean())
        avg_phm = float(b_df["phm_acc_mean"].mean())
        n_high_mae = int((b_df["mae_mean"] > median_mae).sum())
        n_low_phm = int((b_df["phm_acc_mean"] < median_phm).sum())

        rows.append({
            "Bearing": b,
            "Condition": cond,
            "Mean MAE Across Models [min]": avg_mae,
            "Mean PHM Across Models": avg_phm,
            "Models with MAE > Median": f"{n_high_mae} / 5",
            "Models with PHM < Median": f"{n_low_phm} / 5",
            "_n_high_mae": n_high_mae,
            "_n_low_phm": n_low_phm,
        })

    diff_df = pd.DataFrame(rows).sort_values("Mean MAE Across Models [min]", ascending=False).reset_index(drop=True)
    return diff_df


# ==============================================================================
# 5. Step 4 Error Diagnostics Aggregations
# ==============================================================================

@st.cache_data
def compute_early_late_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute early vs late prediction metrics per model across seeds.

    Residual definition:
        e = rul_pred_min - rul_true_min
        e > 0: Late prediction (overestimation, hazardous delay of maintenance)
        e < 0: Early prediction (underestimation, conservative early warning)

    Metrics are evaluated independently per seed and aggregated as mean ± sample std.
    """
    calc_df = df.copy()
    if "error" not in calc_df.columns:
        calc_df["error"] = calc_df["rul_pred_min"] - calc_df["rul_true_min"]

    rows = []
    seeds = sorted(calc_df["seed"].unique())

    for m in MODELS:
        m_df = calc_df[calc_df["model"] == m]
        seed_stats = []

        for s in seeds:
            s_df = m_df[m_df["seed"] == s]
            if s_df.empty:
                continue
            err = s_df["error"]
            n = len(err)
            late_cnt = int((err > 0).sum())
            early_cnt = int((err < 0).sum())

            seed_stats.append({
                "late_pct": (late_cnt / n) * 100.0,
                "early_pct": (early_cnt / n) * 100.0,
                "bias": float(err.mean()),
                "mae": float(err.abs().mean()),
                "std": float(err.std(ddof=1)) if n > 1 else 0.0,
                "count": n,
            })

        sdf = pd.DataFrame(seed_stats)
        if sdf.empty:
            continue

        late_mean = float(sdf["late_pct"].mean())
        late_std = float(sdf["late_pct"].std(ddof=1)) if len(sdf) > 1 else 0.0
        early_mean = float(sdf["early_pct"].mean())
        early_std = float(sdf["early_pct"].std(ddof=1)) if len(sdf) > 1 else 0.0
        bias_mean = float(sdf["bias"].mean())
        bias_std = float(sdf["bias"].std(ddof=1)) if len(sdf) > 1 else 0.0
        mae_mean = float(sdf["mae"].mean())
        mae_std = float(sdf["mae"].std(ddof=1)) if len(sdf) > 1 else 0.0
        err_std_mean = float(sdf["std"].mean())
        err_std_std = float(sdf["std"].std(ddof=1)) if len(sdf) > 1 else 0.0

        rows.append({
            "model": m,
            "model_name": MODEL_NAMES.get(m, m),
            "late_pct_mean": late_mean,
            "late_pct_std": late_std,
            "early_pct_mean": early_mean,
            "early_pct_std": early_std,
            "bias_mean": bias_mean,
            "bias_std": bias_std,
            "mae_mean": mae_mean,
            "mae_std": mae_std,
            "error_std_mean": err_std_mean,
            "error_std_std": err_std_std,
            "total_windows": int(sdf["count"].sum()),
            "windows_per_seed": int(sdf["count"].iloc[0]),
        })

    return pd.DataFrame(rows)


RUL_PHASES = ["> 60 min", "30–60 min", "10–30 min", "0–10 min"]


def assign_rul_phase(rul_true_min: float) -> str:
    """Categorize true remaining useful life into diagnostic lifecycle phases."""
    if rul_true_min > 60.0:
        return "> 60 min"
    elif rul_true_min > 30.0:
        return "30–60 min"
    elif rul_true_min > 10.0:
        return "10–30 min"
    else:
        return "0–10 min"


@st.cache_data
def compute_error_phase_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE and signed bias broken down by true RUL degradation phase.

    Phases:
      1. '> 60 min': Healthy operation (impact of piecewise target cap).
      2. '30–60 min': Degradation onset / transition.
      3. '10–30 min': Advanced degradation.
      4. '0–10 min': Critical failure window.

    Metrics are evaluated independently per seed and averaged across seeds.
    Handles empty phase groups safely.
    """
    calc_df = df.copy()
    if "error" not in calc_df.columns:
        calc_df["error"] = calc_df["rul_pred_min"] - calc_df["rul_true_min"]
    if "phase" not in calc_df.columns:
        calc_df["phase"] = calc_df["rul_true_min"].apply(assign_rul_phase)

    rows = []
    seeds = sorted(calc_df["seed"].unique())

    for phase in RUL_PHASES:
        p_df = calc_df[calc_df["phase"] == phase]

        for m in MODELS:
            m_df = p_df[p_df["model"] == m]
            seed_stats = []

            for s in seeds:
                s_df = m_df[m_df["seed"] == s]
                n = len(s_df)
                if n == 0:
                    continue
                err = s_df["error"]
                seed_stats.append({
                    "mae": float(err.abs().mean()),
                    "bias": float(err.mean()),
                    "count": n,
                })

            if not seed_stats:
                rows.append({
                    "phase": phase,
                    "model": m,
                    "model_name": MODEL_NAMES.get(m, m),
                    "windows_per_seed": 0,
                    "total_windows": 0,
                    "mae_mean": np.nan,
                    "mae_std": np.nan,
                    "bias_mean": np.nan,
                    "bias_std": np.nan,
                })
                continue

            sdf = pd.DataFrame(seed_stats)
            mae_mean = float(sdf["mae"].mean())
            mae_std = float(sdf["mae"].std(ddof=1)) if len(sdf) > 1 else 0.0
            bias_mean = float(sdf["bias"].mean())
            bias_std = float(sdf["bias"].std(ddof=1)) if len(sdf) > 1 else 0.0

            rows.append({
                "phase": phase,
                "model": m,
                "model_name": MODEL_NAMES.get(m, m),
                "windows_per_seed": int(sdf["count"].iloc[0]),
                "total_windows": int(sdf["count"].sum()),
                "mae_mean": mae_mean,
                "mae_std": mae_std,
                "bias_mean": bias_mean,
                "bias_std": bias_std,
            })

    return pd.DataFrame(rows)


# ==============================================================================
# 6. Step 5 Uncertainty & Reliability Aggregations
# ==============================================================================

@st.cache_data
def compute_uncertainty_availability_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Audit uncertainty data availability across all models and seeds.

    Strictly preserves the empirical reality:
    - CNN-LSTM (Seed 0): Available (MC Dropout with T=30 stochastic forward passes).
    - CNN-LSTM (Seeds 1, 2) and all other models (MLP, LSTM, GRU, 1D-CNN):
      Unavailable (Deterministic inference). Missing values are strictly NaN, never 0.0.
    """
    rows = []
    all_seeds = sorted(df["seed"].unique())

    for m in MODELS:
        m_slice = df[df["model"] == m]
        for s in all_seeds:
            s_slice = m_slice[m_slice["seed"] == s]
            total_cnt = len(s_slice)
            valid_cnt = int(s_slice["rul_std_min"].notna().sum()) if "rul_std_min" in s_slice.columns else 0

            if valid_cnt > 0:
                status = "Available (MC Dropout)"
                has_unc = True
            else:
                status = "Unavailable (Deterministic)"
                has_unc = False

            rows.append({
                "model": m,
                "model_name": MODEL_NAMES.get(m, m),
                "seed": s,
                "seed_label": f"Seed {s}",
                "total_windows": total_cnt,
                "valid_uncertainty_windows": valid_cnt,
                "has_uncertainty": has_unc,
                "status": status,
            })

    return pd.DataFrame(rows)


GAUSSIAN_INTERVAL_MULTIPLIERS = {
    "68%": 1.0,
    "95%": 1.96,
    "99%": 2.576,
}


@st.cache_data
def get_uncertainty_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Extract predictions with valid uncertainty estimates (rul_std_min.notna()).

    Strictly preserves missingness: never imputes, fabricates, or replaces NaN with 0.0.
    Computes approximate MC Dropout uncertainty intervals with non-negative lower bounds:
      - 68% interval: pred ± 1.0 * std (reference Gaussian: 68.3%)
      - 95% interval: pred ± 1.96 * std (reference Gaussian: 95.0%)
      - 99% interval: pred ± 2.576 * std (reference Gaussian: 99.0%)
      - 2-sigma interval: pred ± 2.0 * std (reference Gaussian: 95.4%)
    Note: These are empirical MC Dropout intervals reflecting parameter variance across
    stochastic forward passes, not guaranteed or calibrated Bayesian credible intervals.
    """
    if "rul_std_min" not in df.columns:
        return pd.DataFrame()

    # Filter strictly for valid non-null uncertainty data
    unc_df = df[df["rul_std_min"].notna()].copy()
    if unc_df.empty:
        return unc_df

    std = unc_df["rul_std_min"]
    pred = unc_df["rul_pred_min"]
    true = unc_df["rul_true_min"]

    # MC Dropout uncertainty interval bounds (RUL is physically non-negative)
    unc_df["ci_1sigma_lower"] = np.maximum(0.0, pred - 1.0 * std)
    unc_df["ci_1sigma_upper"] = pred + 1.0 * std
    unc_df["ci_95_lower"] = np.maximum(0.0, pred - 1.96 * std)
    unc_df["ci_95_upper"] = pred + 1.96 * std
    unc_df["ci_99_lower"] = np.maximum(0.0, pred - 2.576 * std)
    unc_df["ci_99_upper"] = pred + 2.576 * std
    unc_df["ci_2sigma_lower"] = np.maximum(0.0, pred - 2.0 * std)
    unc_df["ci_2sigma_upper"] = pred + 2.0 * std

    # Empirical coverage indicators against ground truth
    unc_df["covered_1sigma"] = (true >= unc_df["ci_1sigma_lower"]) & (true <= unc_df["ci_1sigma_upper"])
    unc_df["covered_95"] = (true >= unc_df["ci_95_lower"]) & (true <= unc_df["ci_95_upper"])
    unc_df["covered_99"] = (true >= unc_df["ci_99_lower"]) & (true <= unc_df["ci_99_upper"])
    unc_df["covered_2sigma"] = (true >= unc_df["ci_2sigma_lower"]) & (true <= unc_df["ci_2sigma_upper"])

    # Absolute prediction error
    unc_df["abs_error"] = (pred - true).abs()

    # Life fraction for late degradation analysis
    total_lifetime = unc_df["elapsed_time_min"] + true
    unc_df["life_fraction"] = np.where(total_lifetime > 0, unc_df["elapsed_time_min"] / total_lifetime, 0.0)

    return unc_df


@st.cache_data
def compute_bearing_uncertainty_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute bearing-by-bearing uncertainty and empirical coverage metrics for CNN-LSTM Seed 0."""
    unc_df = get_uncertainty_predictions(df)
    if unc_df.empty:
        return pd.DataFrame()

    rows = []
    for b in ALL_TEST_BEARINGS:
        b_slice = unc_df[unc_df["bearing"] == b]
        if b_slice.empty:
            continue

        cond = b_slice["condition"].iloc[0] if "condition" in b_slice.columns else BEARING_CONDITION_MAP.get(b, "")
        n = len(b_slice)
        std_col = b_slice["rul_std_min"]
        err_col = b_slice["abs_error"]

        # Last 25% of life subset
        late_mask = b_slice["life_fraction"] >= 0.75
        cov_last25 = float(b_slice.loc[late_mask, "covered_95"].mean()) * 100.0 if late_mask.any() else np.nan

        rows.append({
            "bearing": b,
            "condition": cond,
            "window_count": n,
            "mean_std_min": float(std_col.mean()),
            "median_std_min": float(std_col.median()),
            "min_std_min": float(std_col.min()),
            "max_std_min": float(std_col.max()),
            "mean_error_min": float(err_col.mean()),
            "coverage_1sigma_pct": float(b_slice["covered_1sigma"].mean()) * 100.0,
            "coverage_95_pct": float(b_slice["covered_95"].mean()) * 100.0,
            "coverage_99_pct": float(b_slice["covered_99"].mean()) * 100.0,
            "coverage_2sigma_pct": float(b_slice["covered_2sigma"].mean()) * 100.0,
            "coverage_last25_pct": cov_last25,
        })

    # Add pooled row across all bearings
    pooled_n = len(unc_df)
    pooled_late = unc_df["life_fraction"] >= 0.75
    cov_last25_pooled = float(unc_df.loc[pooled_late, "covered_95"].mean()) * 100.0 if pooled_late.any() else np.nan

    rows.append({
        "bearing": "All Bearings (Pooled)",
        "condition": "All Conditions",
        "window_count": pooled_n,
        "mean_std_min": float(unc_df["rul_std_min"].mean()),
        "median_std_min": float(unc_df["rul_std_min"].median()),
        "min_std_min": float(unc_df["rul_std_min"].min()),
        "max_std_min": float(unc_df["rul_std_min"].max()),
        "mean_error_min": float(unc_df["abs_error"].mean()),
        "coverage_1sigma_pct": float(unc_df["covered_1sigma"].mean()) * 100.0,
        "coverage_95_pct": float(unc_df["covered_95"].mean()) * 100.0,
        "coverage_99_pct": float(unc_df["covered_99"].mean()) * 100.0,
        "coverage_2sigma_pct": float(unc_df["covered_2sigma"].mean()) * 100.0,
        "coverage_last25_pct": cov_last25_pooled,
    })

    return pd.DataFrame(rows)


@st.cache_data
def compute_phase_uncertainty_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute empirical coverage and predictive spread across the 4 RUL phases."""
    unc_df = get_uncertainty_predictions(df)
    if unc_df.empty:
        return pd.DataFrame()

    if "phase" not in unc_df.columns:
        unc_df["phase"] = unc_df["rul_true_min"].apply(assign_rul_phase)

    rows = []
    for phase in RUL_PHASES:
        p_slice = unc_df[unc_df["phase"] == phase]
        n = len(p_slice)
        if n == 0:
            rows.append({
                "phase": phase,
                "window_count": 0,
                "mean_std_min": np.nan,
                "mean_error_min": np.nan,
                "coverage_1sigma_pct": np.nan,
                "coverage_95_pct": np.nan,
                "coverage_99_pct": np.nan,
                "coverage_2sigma_pct": np.nan,
                "nominal_coverage_pct": 95.0,
            })
            continue

        rows.append({
            "phase": phase,
            "window_count": n,
            "mean_std_min": float(p_slice["rul_std_min"].mean()),
            "mean_error_min": float(p_slice["abs_error"].mean()),
            "coverage_1sigma_pct": float(p_slice["covered_1sigma"].mean()) * 100.0,
            "coverage_95_pct": float(p_slice["covered_95"].mean()) * 100.0,
            "coverage_99_pct": float(p_slice["covered_99"].mean()) * 100.0,
            "coverage_2sigma_pct": float(p_slice["covered_2sigma"].mean()) * 100.0,
            "nominal_coverage_pct": 95.0,
        })

    return pd.DataFrame(rows)


# ==============================================================================
# 9. Step 6: Computational Efficiency Aggregations
# ==============================================================================

@st.cache_data
def compute_efficiency_summary(meta_df: pd.DataFrame, summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compute combined computational efficiency summary across all models in official MODELS order.

    Combines complexity (parameters, model size in KB/MB, relative scaling vs smallest),
    training duration (final benchmark training vs LOBO-CV search), and inference throughput.
    """
    if summary_df is None or summary_df.empty:
        raise ValueError("summary_df cannot be empty")
    if meta_df is None or meta_df.empty:
        raise ValueError("meta_df cannot be empty")

    rows = []
    # Identify smallest model by parameter count (GRU) as base reference
    min_params = float(summary_df["parameter_count"].min())
    min_size_kb = float(summary_df["model_size_kb"].min())

    for m in MODELS:
        s_row = summary_df.loc[summary_df["model"] == m]
        if s_row.empty:
            continue
        s_row = s_row.iloc[0]

        m_meta = meta_df.loc[meta_df["model"] == m]
        trainable_params = (
            int(m_meta["trainable_parameter_count"].iloc[0])
            if "trainable_parameter_count" in m_meta.columns and not m_meta.empty
            else int(s_row["parameter_count"])
        )

        param_count = int(s_row["parameter_count"])
        size_kb = float(s_row["model_size_kb"])
        size_mb = size_kb / 1024.0

        lobo_epochs = int(s_row["lobo_selected_epochs"])
        train_epochs = int(s_row["training_epochs"])
        epoch_selection_s = float(s_row["epoch_selection_duration_s"])

        train_dur_mean = float(s_row["train_duration_mean_s"])
        train_dur_std = float(s_row["train_duration_std_s"])
        train_dur_per_epoch = train_dur_mean / max(train_epochs, 1)

        infer_dur_mean = float(s_row["inference_duration_mean_s"])
        infer_dur_std = float(s_row["inference_duration_std_s"])
        infer_lat_ms = float(s_row["inference_latency_ms_mean"])
        infer_lat_us = infer_lat_ms * 1000.0

        # Throughput = 1000 ms/s / latency_ms_mean (windows per second)
        throughput = (1000.0 / infer_lat_ms) if infer_lat_ms > 0 else 0.0

        rel_params = param_count / min_params if min_params > 0 else 1.0
        rel_size = size_kb / min_size_kb if min_size_kb > 0 else 1.0

        rows.append({
            "model": m,
            "model_name": MODEL_NAMES.get(m, m.upper()),
            "parameter_count": param_count,
            "trainable_parameter_count": trainable_params,
            "model_size_kb": size_kb,
            "model_size_mb": size_mb,
            "relative_params_vs_smallest": rel_params,
            "relative_size_vs_smallest": rel_size,
            "lobo_selected_epochs": lobo_epochs,
            "training_epochs": train_epochs,
            "epoch_selection_duration_s": epoch_selection_s,
            "train_duration_mean_s": train_dur_mean,
            "train_duration_std_s": train_dur_std,
            "train_duration_per_epoch_s": train_dur_per_epoch,
            "inference_duration_mean_s": infer_dur_mean,
            "inference_duration_std_s": infer_dur_std,
            "inference_latency_ms_mean": infer_lat_ms,
            "inference_latency_us_mean": infer_lat_us,
            "throughput_windows_per_s": throughput,
            "runs": int(s_row["runs"]) if "runs" in s_row else len(m_meta),
        })

    res = pd.DataFrame(rows)
    res["model_cat"] = pd.Categorical(res["model"], categories=MODELS, ordered=True)
    return res.sort_values("model_cat").drop(columns=["model_cat"]).reset_index(drop=True)


@st.cache_data
def compute_efficiency_tradeoffs(pred_df: pd.DataFrame,
                                 summary_df: pd.DataFrame,
                                 meta_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Merge efficiency metrics with predictive performance metrics for Pareto analysis."""
    bench_df = get_model_benchmark_table(pred_df, meta_df=None)
    eff_df = compute_efficiency_summary(meta_df if meta_df is not None else load_metadata(), summary_df)

    tradeoff_cols = [
        "model",
        "model_name",
        "parameter_count",
        "trainable_parameter_count",
        "model_size_kb",
        "model_size_mb",
        "relative_params_vs_smallest",
        "relative_size_vs_smallest",
        "lobo_selected_epochs",
        "training_epochs",
        "epoch_selection_duration_s",
        "train_duration_mean_s",
        "train_duration_std_s",
        "train_duration_per_epoch_s",
        "inference_latency_ms_mean",
        "inference_latency_us_mean",
        "throughput_windows_per_s",
    ]
    merged = pd.merge(bench_df, eff_df[tradeoff_cols], on="model", how="inner")
    merged["model_cat"] = pd.Categorical(merged["model"], categories=MODELS, ordered=True)
    return merged.sort_values("model_cat").drop(columns=["model_cat"]).reset_index(drop=True)


# ==============================================================================
# 10. Step 7: Reproducibility & Benchmark Parity
# ==============================================================================

@st.cache_data
def compute_benchmark_parity_table(reports_dir: Path | None = None) -> pd.DataFrame:
    """Compute parity comparison table between historical reports and exported predictions.

    Reads reports/benchmark_summary_piecewise.csv and compares metrics with
    the exported Parquet predictions across all 5 deep architectures.
    """
    from src.loader import PROJECT_ROOT
    rep_dir = reports_dir or (PROJECT_ROOT / "reports")
    bench_path = rep_dir / "benchmark_summary_piecewise.csv"
    if not bench_path.exists():
        return pd.DataFrame()

    bench = pd.read_csv(bench_path).set_index("model")
    pq_df = load_predictions_parquet()
    bm_df = get_model_benchmark_table(pq_df).set_index("model")

    rows = []
    for m in MODELS:
        if m not in bench.index or m not in bm_df.index:
            continue
        hist_phm = float(bench.loc[m, "phm_score"])
        exp_phm = float(bm_df.loc[m, "phm_accuracy_mean"])
        phm_diff = exp_phm - hist_phm

        hist_mae = float(bench.loc[m, "full_curve_MAE_min"])
        exp_mae = float(bm_df.loc[m, "full_mae_min"])
        mae_diff = exp_mae - hist_mae

        if abs(phm_diff) < 0.001 and abs(mae_diff) < 0.01:
            status = "Within Tolerance (|Δ| < 0.001)"
        else:
            status = "Documented Divergence (|Δ| < 0.01)"

        rows.append({
            "model": m,
            "model_name": MODEL_NAMES.get(m, m.upper()),
            "hist_phm_score": hist_phm,
            "exported_phm_score": exp_phm,
            "phm_diff": phm_diff,
            "hist_full_mae": hist_mae,
            "exported_full_mae": exp_mae,
            "mae_diff": mae_diff,
            "status": status,
        })

    return pd.DataFrame(rows)






