"""Table rendering and styling components for the FEMTO-ST dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.config import MODEL_NAMES


def format_benchmark_table_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Format raw benchmark table with human-readable headers, units, and precision."""
    display_df = df.copy()

    # Map model keys to readable names
    display_df["model_label"] = display_df["model"].map(MODEL_NAMES).fillna(display_df["model"])

    # Format values
    display_df["PHM Accuracy (↑)"] = display_df.apply(
        lambda r: f"{r['phm_accuracy_mean']:.3f} ± {r['phm_accuracy_std']:.3f}"
        if pd.notna(r.get("phm_accuracy_std")) and r.get("phm_accuracy_std", 0) > 0
        else f"{r['phm_accuracy_mean']:.3f}",
        axis=1,
    )
    display_df["PHM Penalty (↓)"] = (1.0 - display_df["phm_accuracy_mean"]).map(lambda v: f"{v:.3f}")
    display_df["Cut MAE [min] (↓)"] = display_df["cut_mae_min"].map(lambda v: f"{v:.1f}")
    display_df["Full MAE [min] (↓)"] = display_df["full_mae_min"].map(lambda v: f"{v:.1f}")
    display_df["Full RMSE [min] (↓)"] = display_df["full_rmse_min"].map(lambda v: f"{v:.1f}")
    display_df["Late Share [%] (↓)"] = display_df["late_share_pct"].map(lambda v: f"{v:.1f}%")

    if "training_epochs" in display_df.columns:
        display_df["Training Epochs"] = display_df["training_epochs"].astype(str)

    if "train_duration_mean_s" in display_df.columns:
        display_df["Train Time [s] (↓)"] = display_df["train_duration_mean_s"].map(lambda v: f"{v:.2f} s")

    if "latency_ms_per_window" in display_df.columns:
        display_df["Inference Latency (↓)"] = display_df["latency_ms_per_window"].map(lambda v: f"{v*1000:.1f} µs")

    cols_order = [
        "model_label",
        "PHM Accuracy (↑)",
        "PHM Penalty (↓)",
        "Cut MAE [min] (↓)",
        "Full MAE [min] (↓)",
        "Full RMSE [min] (↓)",
        "Late Share [%] (↓)",
    ]

    for optional_col in ["Training Epochs", "Train Time [s] (↓)", "Inference Latency (↓)"]:
        if optional_col in display_df.columns:
            cols_order.append(optional_col)

    result = display_df[cols_order].rename(columns={"model_label": "Model"})
    return result


def render_model_comparison_table(df: pd.DataFrame) -> None:
    """Render formatted model comparison dataframe in Streamlit."""
    formatted_df = format_benchmark_table_for_display(df)
    st.dataframe(
        formatted_df,
        use_container_width=True,
        hide_index=True,
    )


def render_best_model_table(df: pd.DataFrame) -> None:
    """Render the best-model-per-bearing comparison table."""
    display_cols = [
        "Bearing",
        "Condition",
        "Best MAE Model",
        "Best MAE [min]",
        "Best PHM Model",
        "Best PHM Accuracy",
    ]
    st.dataframe(
        df[[c for c in display_cols if c in df.columns]],
        use_container_width=True,
        hide_index=True,
    )


def render_difficult_bearings_table(df: pd.DataFrame) -> None:
    """Render ranked table of difficult bearings with transparent metrics."""
    display_df = df.copy()
    display_df["Mean MAE Across Models [min]"] = display_df["Mean MAE Across Models [min]"].map(lambda v: f"{v:.1f}")
    display_df["Mean PHM Across Models"] = display_df["Mean PHM Across Models"].map(lambda v: f"{v:.4f}")

    display_cols = [
        "Bearing",
        "Condition",
        "Mean MAE Across Models [min]",
        "Mean PHM Across Models",
        "Models with MAE > Median",
        "Models with PHM < Median",
    ]
    st.dataframe(
        display_df[[c for c in display_cols if c in display_df.columns]],
        use_container_width=True,
        hide_index=True,
    )


def render_early_late_table(df: pd.DataFrame) -> None:
    """Render formatted Early vs Late prediction summary table."""
    from dashboard.config import MODELS

    display_df = df.copy()
    if "model" in display_df.columns:
        display_df["model_cat"] = pd.Categorical(display_df["model"], categories=MODELS, ordered=True)
        display_df = display_df.sort_values("model_cat").drop(columns=["model_cat"])

    # Format metric columns with mean ± std across seeds
    formatted_rows = []
    for _, r in display_df.iterrows():
        m_name = r.get("model_name", r.get("model", ""))

        late_str = f"{r['late_pct_mean']:.1f}% ± {r['late_pct_std']:.1f}%" if r.get("late_pct_std", 0) > 0 else f"{r['late_pct_mean']:.1f}%"
        early_str = f"{r['early_pct_mean']:.1f}% ± {r['early_pct_std']:.1f}%" if r.get("early_pct_std", 0) > 0 else f"{r['early_pct_mean']:.1f}%"
        bias_str = f"{r['bias_mean']:+.1f} ± {r['bias_std']:.1f} min" if r.get("bias_std", 0) > 0 else f"{r['bias_mean']:+.1f} min"
        mae_str = f"{r['mae_mean']:.1f} ± {r['mae_std']:.1f} min" if r.get("mae_std", 0) > 0 else f"{r['mae_mean']:.1f} min"
        std_str = f"{r['error_std_mean']:.1f} ± {r['error_std_std']:.1f} min" if r.get("error_std_std", 0) > 0 else f"{r['error_std_mean']:.1f} min"

        formatted_rows.append({
            "Model": m_name,
            "Late Share [%] (e > 0) (↓)": late_str,
            "Early Share [%] (e < 0) (↑)": early_str,
            "Mean Signed Bias [min]": bias_str,
            "Full MAE [min] (↓)": mae_str,
            "Error Std [min] (↓)": std_str,
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


def render_phase_summary_table(df: pd.DataFrame) -> None:
    """Render formatted RUL phase degradation breakdown table."""
    from dashboard.config import MODELS
    from dashboard.data_loader import RUL_PHASES

    display_df = df.copy()
    if "phase" in display_df.columns and "model" in display_df.columns:
        display_df["phase_cat"] = pd.Categorical(display_df["phase"], categories=RUL_PHASES, ordered=True)
        display_df["model_cat"] = pd.Categorical(display_df["model"], categories=MODELS, ordered=True)
        display_df = display_df.sort_values(["phase_cat", "model_cat"]).drop(columns=["phase_cat", "model_cat"])

    formatted_rows = []
    for _, r in display_df.iterrows():
        phase_str = r.get("phase", "")
        m_name = r.get("model_name", r.get("model", ""))
        n_windows = r.get("windows_per_seed", 0)

        mae_val = r.get("mae_mean")
        if pd.notna(mae_val):
            mae_str = f"{mae_val:.1f} ± {r.get('mae_std', 0):.1f} min" if r.get("mae_std", 0) > 0 else f"{mae_val:.1f} min"
        else:
            mae_str = "—"

        bias_val = r.get("bias_mean")
        if pd.notna(bias_val):
            bias_str = f"{bias_val:+.1f} ± {r.get('bias_std', 0):.1f} min" if r.get("bias_std", 0) > 0 else f"{bias_val:+.1f} min"
        else:
            bias_str = "—"

        formatted_rows.append({
            "RUL Phase": phase_str,
            "Model": m_name,
            "Windows / Seed": n_windows,
            "Phase MAE [min]": mae_str,
            "Mean Signed Bias [min]": bias_str,
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


def render_bearing_uncertainty_table(df: pd.DataFrame) -> None:
    """Render bearing-level predictive uncertainty and coverage summary table."""
    formatted_rows = []
    for _, r in df.iterrows():
        b_name = r["bearing"]
        cond = r["condition"]
        w_cnt = r["window_count"]
        mean_std = f"{r['mean_std_min']:.2f} min"
        range_std = f"[{r['min_std_min']:.2f}, {r['max_std_min']:.2f}] min"
        mean_err = f"{r['mean_error_min']:.1f} min"
        cov_95 = f"{r['coverage_95_pct']:.1f}%"
        cov_l25 = f"{r['coverage_last25_pct']:.1f}%" if pd.notna(r.get("coverage_last25_pct")) else "—"

        formatted_rows.append({
            "Bearing": b_name,
            "Condition": cond,
            "Windows": w_cnt,
            "Mean σ": mean_std,
            "σ Range [Min, Max]": range_std,
            "Full MAE": mean_err,
            "Empirical 95% Coverage": cov_95,
            "Last 25% Life Coverage (95% Interval)": cov_l25,
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


def render_phase_coverage_table(df: pd.DataFrame) -> None:
    """Render degradation phase coverage comparison table."""
    formatted_rows = []
    for _, r in df.iterrows():
        p_name = r["phase"]
        w_cnt = r["window_count"]
        m_std = f"{r['mean_std_min']:.2f} min" if pd.notna(r["mean_std_min"]) else "—"
        m_err = f"{r['mean_error_min']:.1f} min" if pd.notna(r["mean_error_min"]) else "—"
        cov_95 = f"{r['coverage_95_pct']:.1f}%" if pd.notna(r["coverage_95_pct"]) else "—"

        formatted_rows.append({
            "RUL Phase": p_name,
            "Test Windows": w_cnt,
            "Mean Predictive σ": m_std,
            "Phase MAE": m_err,
            "Empirical 95% Interval Coverage": cov_95,
            "Nominal Reference Target": "95.0%",
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


def render_uncertainty_availability_table(df: pd.DataFrame) -> None:
    """Render the 15-run uncertainty availability audit table."""
    formatted_rows = []
    for _, r in df.iterrows():
        m_name = r.get("model_name", MODEL_NAMES.get(r.get("model", ""), r.get("model", "")))
        seed = int(r.get("seed", 0))
        w_cnt = int(r.get("window_count", 0))
        status = r.get("status", "Available" if r.get("has_uncertainty", False) else "Unavailable")
        has_unc = "Yes (MC Dropout)" if r.get("has_uncertainty", False) else "No (Deterministic)"

        formatted_rows.append({
            "Model": m_name,
            "Seed": f"Seed {seed}",
            "Windows": f"{w_cnt:,}",
            "Uncertainty Available": has_unc,
            "Audit Status": status,
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


# ==============================================================================
# Step 6: Computational Efficiency Tables
# ==============================================================================

def render_complexity_table(df: pd.DataFrame) -> None:
    """Render formatted model complexity table (parameters and estimated FP32 storage)."""
    formatted_rows = []
    for _, r in df.iterrows():
        m_name = r.get("model_name", MODEL_NAMES.get(r["model"], r["model"].upper()))
        params = int(r["parameter_count"])
        trainable = int(r.get("trainable_parameter_count", params))
        size_kb = float(r["model_size_kb"])
        size_mb = float(r.get("model_size_mb", size_kb / 1024.0))
        rel_size = float(r.get("relative_size_vs_smallest", 1.0))
        rel_params = float(r.get("relative_params_vs_smallest", 1.0))

        rel_size_str = f"{rel_size:.2f}×" if rel_size > 1.001 else "1.00× (Base)"
        rel_params_str = f"{rel_params:.2f}×" if rel_params > 1.001 else "1.00× (Base)"

        formatted_rows.append({
            "Model": m_name,
            "Trainable Parameters": f"{trainable:,}",
            "Total Parameters": f"{params:,}",
            "Trainable Ratio": "100.0%",
            "Estimated FP32 Size [KB]": f"{size_kb:.2f} KB",
            "Estimated FP32 Size [MB]": f"{size_mb:.3f} MB",
            "Relative FP32 Size (vs. GRU)": rel_size_str,
            "Relative Params (vs. GRU)": rel_params_str,
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


def render_training_efficiency_table(df: pd.DataFrame) -> None:
    """Render training duration comparison strictly separating final training from LOBO-CV search."""
    formatted_rows = []
    for _, r in df.iterrows():
        m_name = r.get("model_name", MODEL_NAMES.get(r["model"], r["model"].upper()))
        train_epochs = int(r["training_epochs"])
        lobo_epochs = int(r.get("lobo_selected_epochs", train_epochs))
        train_mean = float(r["train_duration_mean_s"])
        train_std = float(r.get("train_duration_std_s", 0.0))
        lobo_s = float(r["epoch_selection_duration_s"])
        per_epoch = float(r.get("train_duration_per_epoch_s", train_mean / max(train_epochs, 1)))

        formatted_rows.append({
            "Model": m_name,
            "Pinned Training Epochs": str(train_epochs),
            "LOBO Selected Epochs": str(lobo_epochs),
            "Final Benchmark Train Time [s]": f"{train_mean:.2f} ± {train_std:.2f} s",
            "Train Time / Epoch [s]": f"{per_epoch:.2f} s",
            "LOBO-CV Search Duration [s]": f"{lobo_s:.1f} s (~{lobo_s/60.0:.1f} min)",
            "LOBO Search Folds": "6 Folds × 15 Epochs",
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


def render_inference_efficiency_table(df: pd.DataFrame) -> None:
    """Render inference latency and throughput table over 17,036 test windows."""
    formatted_rows = []
    for _, r in df.iterrows():
        m_name = r.get("model_name", MODEL_NAMES.get(r["model"], r["model"].upper()))
        infer_mean = float(r.get("inference_duration_mean_s", 0.0))
        infer_std = float(r.get("inference_duration_std_s", 0.0))
        lat_ms = float(r.get("inference_latency_ms_mean", 0.0))
        lat_us = float(r.get("inference_latency_us_mean", lat_ms * 1000.0))
        throughput = float(r.get("throughput_windows_per_s", (1000.0 / lat_ms) if lat_ms > 0 else 0.0))

        formatted_rows.append({
            "Model": m_name,
            "Evaluation Windows": "17,036 windows",
            "Total Test Batch Duration [s]": f"{infer_mean:.3f} ± {infer_std:.3f} s",
            "Amortized Latency / Window [µs]": f"{lat_us:.1f} µs",
            "Amortized Latency / Window [ms]": f"{lat_ms:.4f} ms",
            "Derived Throughput [windows/s]": f"{throughput:,.0f} win/s",
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )


# ==============================================================================
# Step 7: Methodology & Benchmark Parity Tables
# ==============================================================================

def render_parity_table(df: pd.DataFrame) -> None:
    """Render formatted benchmark parity audit table comparing historical vs exported metrics."""
    formatted_rows = []
    for _, r in df.iterrows():
        m_name = r.get("model_name", r.get("model", ""))
        h_phm = f"{r['hist_phm_score']:.3f}"
        e_phm = f"{r['exported_phm_score']:.3f}"
        p_diff = f"{r['phm_diff']:+.4f}"
        h_mae = f"{r['hist_full_mae']:.2f} min"
        e_mae = f"{r['exported_full_mae']:.2f} min"
        m_diff = f"{r['mae_diff']:+.3f} min"
        status = r.get("status", "Verified")

        formatted_rows.append({
            "Model": m_name,
            "Historical PHM Score": h_phm,
            "Exported PHM Score": e_phm,
            "PHM Difference": p_diff,
            "Historical Full MAE": h_mae,
            "Exported Full MAE": e_mae,
            "MAE Difference": m_diff,
            "Verification Status": status,
        })

    st.dataframe(
        pd.DataFrame(formatted_rows),
        use_container_width=True,
        hide_index=True,
    )
