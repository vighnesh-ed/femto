"""Actual vs. Predicted RUL Curve Explorer Page.

Inspects model degradation tracking over time with bearing, model,
seed, and dataset resolution selectors.
"""
from __future__ import annotations

import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.components.charts import plot_rul_curve
from dashboard.config import (
    ALL_TEST_BEARINGS,
    BEARING_CONDITION_MAP,
    MODEL_NAMES,
    MODELS,
    OPERATING_CONDITIONS,
)
from dashboard.data_loader import (
    get_bearing_slice_metrics,
    get_curve_data,
    load_predictions_1min,
    load_predictions_parquet,
)

st.title("📈 RUL Curve Explorer")
st.caption(
    "Inspect trajectory tracking and degradation dynamics across bearing lifetimes. "
    "Compare predicted curves against ground truth linear Remaining Useful Life."
)

# 1. Sidebar / Main Filter Controls
st.subheader("Selection Controls", divider="gray")

ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)

with ctrl_col1:
    condition_options = list(OPERATING_CONDITIONS.keys())
    selected_condition = st.selectbox(
        "Operating Condition",
        options=condition_options,
        index=0,
        help="FEMTO-ST / IEEE PHM 2012 test conditions.",
    )
    available_bearings = OPERATING_CONDITIONS[selected_condition]

with ctrl_col2:
    selected_bearing = st.selectbox(
        "Bearing ID",
        options=available_bearings,
        index=0,
        help="Select a test bearing to inspect.",
    )

with ctrl_col3:
    model_display_options = [MODEL_NAMES[m] for m in MODELS]
    selected_model_displays = st.multiselect(
        "Models to Overlay",
        options=model_display_options,
        default=[model_display_options[0], model_display_options[3]],  # Default: MLP and 1D-CNN
        help="Select one or more models to overlay on the curve.",
    )
    # Map back to model keys
    display_to_key = {v: k for k, v in MODEL_NAMES.items()}
    selected_model_keys = [display_to_key[d] for d in selected_model_displays]

with ctrl_col4:
    seed_options = ["Seed 0", "Seed 1", "Seed 2", "Mean across seeds (N=3)"]
    selected_seed_label = st.selectbox(
        "Evaluation Seed",
        options=seed_options,
        index=3,  # Default to Mean across seeds
        help="Choose an individual random seed or the average prediction across all 3 seeds.",
    )
    if "Mean" in selected_seed_label:
        seed_param = "mean"
    else:
        seed_param = int(selected_seed_label.split()[1])

# Resolution toggle
res_col1, res_col2 = st.columns([2, 2])
with res_col1:
    resolution_choice = st.radio(
        "Dataset Resolution",
        options=["1-minute CSV (Fast)", "Full-resolution Parquet (10-second)"],
        index=0,
        horizontal=True,
        help="1-minute CSV is optimized for fast interactive charting. Parquet contains all 10-second snapshots.",
    )

if not selected_model_keys:
    st.warning("Please select at least one model to display.")
    st.stop()

# 2. Ingest Dataset According to Selected Resolution
is_parquet = "Parquet" in resolution_choice
with st.spinner(f"Loading {'Parquet (10-second resolution)' if is_parquet else '1-minute CSV'} dataset..."):
    if is_parquet:
        active_df = load_predictions_parquet(copy=True)
        res_label = "Full Parquet (10-s)"
    else:
        active_df = load_predictions_1min(copy=True)
        res_label = "1-min Downsampled"

# 3. Extract Curve Data
curve_df = get_curve_data(
    active_df,
    bearing=selected_bearing,
    models=selected_model_keys,
    seed=seed_param,
)

if curve_df.empty:
    st.error(f"No prediction data found for {selected_bearing}.")
    st.stop()

# 4. Display Point-in-Time & Cut-Point KPI Cards
st.markdown("<br>", unsafe_allow_html=True)

if len(selected_model_keys) > 1:
    kpi_col1, kpi_col2 = st.columns([1, 2])
    with kpi_col1:
        st.subheader("Bearing Performance", divider="gray")
    with kpi_col2:
        primary_model_display = st.radio(
            "Primary Model for KPI Cards:",
            options=[MODEL_NAMES[m] for m in selected_model_keys],
            horizontal=True,
            help="Select which of the overlaid models should populate the KPI cards below.",
        )
        primary_model_key = display_to_key[primary_model_display] if primary_model_display else selected_model_keys[0]
else:
    primary_model_key = selected_model_keys[0]
    st.subheader(f"Bearing Performance — {MODEL_NAMES[primary_model_key]}", divider="gray")

primary_model_name = MODEL_NAMES[primary_model_key]
metrics = get_bearing_slice_metrics(curve_df, primary_model_key)

if metrics:
    kpis = [
        {
            "title": f"Bearing Lifetime",
            "value": f"{metrics.get('total_duration_min', 0.0):.1f} min",
            "subtitle": f"{selected_bearing} ({BEARING_CONDITION_MAP.get(selected_bearing, '')})",
        },
        {
            "title": f"Full MAE ({primary_model_name})",
            "value": f"{metrics.get('mae_min', 0.0):.1f} min",
            "subtitle": f"RMSE: {metrics.get('rmse_min', 0.0):.1f} min",
            "help_text": "Mean Absolute Error over this bearing's full run.",
        },
        {
            "title": f"PHM 2012 Cut Time",
            "value": f"{metrics.get('cut_time_min', 0.0):.1f} min",
            "subtitle": f"True RUL at cut: {metrics.get('cut_true_rul', 0.0):.1f} min",
            "help_text": (
                "Official IEEE PHM 2012 competition truncation cutoff. "
                "True RUL at cut is the actual elapsed operational lifetime remaining until failure "
                "in the withheld Full_Test_Set (e.g. 95.5 min for Bearing1_3)."
            ),
        },
        {
            "title": f"Cut Prediction ({primary_model_name})",
            "value": f"{metrics.get('cut_pred_rul', 0.0):.1f} min",
            "subtitle": f"Error: {metrics.get('cut_error_min', 0.0):+.1f} min",
            "help_text": "Signed error: positive is late (dangerous overestimation); negative is early (conservative underestimation).",
        },
        {
            "title": f"Cut PHM Accuracy (↑)",
            "value": f"{metrics.get('cut_phm_accuracy', 0.0):.3f}",
            "subtitle": f"Penalty: {metrics.get('cut_phm_penalty', 0.0):.3f}",
            "help_text": "Exponential PHM 2012 score at this bearing's challenge cut point.",
        },
    ]
    render_kpi_row(kpis)

if len(selected_model_keys) > 1:
    st.caption(
        f"*Note: KPI cards above reflect the active primary model ({primary_model_name}). "
        f"All selected models ({', '.join([MODEL_NAMES[m] for m in selected_model_keys])}) are plotted below.*"
    )

if seed_param == "mean":
    st.info(
        "ℹ️ **Seed Averaging Note:** Plotted predictions represent the arithmetic mean across seeds 0, 1, and 2 for visual inspection. "
        "Benchmark metrics are evaluated independently on each individual seed and then averaged (reporting mean ± sample standard deviation), not combined into an ensemble prediction.",
        icon="ℹ️",
    )

# 5. Interactive RUL Trajectory Chart
st.markdown("<br>", unsafe_allow_html=True)
st.subheader("RUL Degradation Trajectory", divider="gray")

fig_rul = plot_rul_curve(
    curve_df=curve_df,
    bearing=selected_bearing,
    selected_models=selected_model_keys,
    seed_label=selected_seed_label,
    resolution_label=res_label,
)

st.plotly_chart(fig_rul, use_container_width=True)

# 6. Detailed Cut-Point Inspection Table
st.markdown("<br>", unsafe_allow_html=True)
st.subheader("PHM 2012 Cut-Point Comparison Across Selected Models", divider="gray")

cut_rows = []
for m_key in selected_model_keys:
    m_metrics = get_bearing_slice_metrics(curve_df, m_key)
    if m_metrics:
        cut_rows.append({
            "Model": MODEL_NAMES[m_key],
            "Bearing": selected_bearing,
            "Seed": selected_seed_label,
            "Cut Time [min]": f"{m_metrics.get('cut_time_min', 0.0):.1f}",
            "Actual RUL at Cut [min]": f"{m_metrics.get('cut_true_rul', 0.0):.1f}",
            "Predicted RUL [min]": f"{m_metrics.get('cut_pred_rul', 0.0):.1f}",
            "Prediction Error [min]": f"{m_metrics.get('cut_error_min', 0.0):+.1f}",
            "PHM Accuracy (↑)": f"{m_metrics.get('cut_phm_accuracy', 0.0):.3f}",
            "PHM Penalty (↓)": f"{m_metrics.get('cut_phm_penalty', 0.0):.3f}",
            "Full MAE [min]": f"{m_metrics.get('mae_min', 0.0):.1f}",
        })

if cut_rows:
    import pandas as pd
    st.dataframe(pd.DataFrame(cut_rows), use_container_width=True, hide_index=True)

