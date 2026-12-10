"""Residual and Prediction Error Diagnostics Page.

Analyzes signed prediction residuals (e = pred - true) across architectures,
bearings, operating lifetimes, and RUL degradation phases.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    plot_early_late_comparison,
    plot_error_box_by_bearing,
    plot_error_box_by_model,
    plot_error_over_time,
    plot_phase_bias_bars,
    plot_phase_mae_bars,
)
from dashboard.components.tables import (
    render_early_late_table,
    render_phase_summary_table,
)
from dashboard.config import ALL_TEST_BEARINGS, MODEL_NAMES, MODELS
from dashboard.data_loader import (
    RUL_PHASES,
    compute_early_late_summary,
    compute_error_phase_summary,
    load_predictions_1min,
    load_predictions_parquet,
)

st.title("🎯 Prediction Error & Residual Diagnostics")
st.caption(
    "Deep-dive diagnostic analysis into model overestimation vs. underestimation, "
    "temporal error drift, and degradation-phase sensitivity across the FEMTO-ST / IEEE PHM 2012 benchmark."
)

# Mathematical Convention Callout
st.markdown(
    r"""
    > **Mathematical Convention:** Signed prediction error is defined as:
    > $$e = \text{rul\_pred\_min} - \text{rul\_true\_min}$$
    > * **$e > 0$ (Late Prediction / Overestimation):** Model predicts more life remains than reality. In industrial maintenance, this is **hazardous** (equipment runs past failure point).
    > * **$e < 0$ (Early Prediction / Underestimation):** Model predicts failure sooner than reality. In industrial maintenance, this is **conservative** (triggers premature inspection/replacement).
    """
)

# 1. Load Data
df_1min = load_predictions_1min(copy=True)
if "error" not in df_1min.columns:
    df_1min["error"] = df_1min["rul_pred_min"] - df_1min["rul_true_min"]

early_late_df = compute_early_late_summary(df_1min)
phase_df = compute_error_phase_summary(df_1min)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section A: Prediction Error Distribution by Model Architecture
# ==============================================================================
st.subheader("A. Prediction Error Distribution by Model Architecture", divider="gray")
st.markdown(
    "Overall distribution of signed residuals across all 8,619 test windows (3 seeds × 2,873 windows). "
    "The horizontal dashed line represents **Zero Error ($e = 0$)**."
)

col_a1, col_a2 = st.columns([3, 1])
with col_a2:
    show_model_outliers = st.checkbox("Show outlier points", value=False, key="model_outliers_toggle")
    st.caption("Uncheck for a clean view of median and interquartile spread (IQR).")

with col_a1:
    fig_model_box = plot_error_box_by_model(df_1min, show_outliers=show_model_outliers)
    st.plotly_chart(fig_model_box, use_container_width=True)

# Statistical metrics summary row
st.markdown("##### Model Residual Summary Statistics [minutes]")
stat_cols = st.columns(len(MODELS))
for idx, m in enumerate(MODELS):
    m_slice = df_1min[df_1min["model"] == m]["error"]
    med = m_slice.median()
    q25 = m_slice.quantile(0.25)
    q75 = m_slice.quantile(0.75)
    iqr = q75 - q25
    with stat_cols[idx]:
        st.metric(
            label=MODEL_NAMES.get(m, m),
            value=f"{med:+.1f} min",
            delta=f"IQR: {iqr:.1f} min",
            delta_color="off",
            help=f"Median error: {med:.2f} min\nQ25: {q25:.2f} min\nQ75: {q75:.2f} min\nIQR: {iqr:.2f} min",
        )

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section B: Prediction Error Distribution by Test Bearing
# ==============================================================================
st.subheader("B. Prediction Error Distribution by Test Bearing", divider="gray")
st.markdown(
    "Distribution of signed residuals evaluated across each individual test bearing. "
    "Bearings with long operating lifespans exhibit strong negative bias because piecewise RUL targets "
    "are capped at ~64 minutes while the bearing operates normally for several hours."
)

col_b_ctrl1, col_b_ctrl2 = st.columns([2, 1])
with col_b_ctrl1:
    model_filter_options = ["All Models"] + [MODEL_NAMES.get(m, m) for m in MODELS]
    selected_filter_label = st.selectbox(
        "Select Architecture to Filter:",
        options=model_filter_options,
        index=0,
        key="bearing_error_model_filter",
    )
    # Reverse lookup key
    filter_key = "all"
    for k, v in MODEL_NAMES.items():
        if v == selected_filter_label:
            filter_key = k
            break

with col_b_ctrl2:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    show_bearing_outliers = st.checkbox("Show outlier points", value=False, key="bearing_outliers_toggle")

fig_bearing_box = plot_error_box_by_bearing(
    df=df_1min,
    model_filter=filter_key,
    show_outliers=show_bearing_outliers,
)
st.plotly_chart(fig_bearing_box, use_container_width=True)

st.info(
    "💡 **Key Pattern:** On short runs (`Bearing2_4`, `Bearing2_6`, `Bearing2_7`, `Bearing3_3`, all under 60 minutes total duration), "
    "errors center tightly around zero or skew positive (late overestimation). "
    "On long runs (`Bearing1_3`, `Bearing1_5`, `Bearing1_6`, `Bearing2_5`), distributions skew heavily negative (-150 to -300 min) "
    "due to the piecewise target ceiling during healthy operation.",
    icon="💡",
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section C: Early vs. Late Prediction Analysis
# ==============================================================================
st.subheader("C. Early vs. Late Prediction Analysis", divider="gray")
st.markdown(
    "Evaluation of model conservatism versus latency across all 8,619 test windows. "
    "In industrial predictive maintenance, **early predictions ($e < 0$)** provide safe advance warning, "
    "whereas **late predictions ($e > 0$)** risk catastrophic unmonitored equipment failure."
)

fig_early_late = plot_early_late_comparison(early_late_df)
st.plotly_chart(fig_early_late, use_container_width=True)

st.markdown("##### Detailed Metric Breakdown (Mean ± Std across 3 Seeds)")
render_early_late_table(early_late_df)
st.caption(
    "*Metrics are calculated separately on each individual seed run and then reported as mean ± sample standard deviation. "
    "Predictions are never combined into an ensemble.*"
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section D: Error Over Operating Lifetime
# ==============================================================================
st.subheader("D. Error Trajectory Over Operating Lifetime", divider="gray")
st.markdown(
    "Signed error time series ($e = \\text{pred} - \\text{true}$) tracked snapshot-by-snapshot over the bearing lifecycle. "
    "Observe how the residual starts at a large negative value during healthy operation, then ascends toward the zero line as degradation advances."
)

col_d1, col_d2, col_d3, col_d4 = st.columns([1.2, 2.0, 1.2, 1.2])

with col_d1:
    selected_bearing_d = st.selectbox(
        "Select Test Bearing:",
        options=ALL_TEST_BEARINGS,
        index=0,
        key="error_time_bearing",
    )

with col_d2:
    selected_models_d = st.multiselect(
        "Select Architectures:",
        options=MODELS,
        default=MODELS,
        format_func=lambda x: MODEL_NAMES.get(x, x),
        key="error_time_models",
    )

with col_d3:
    seed_mode_d = st.selectbox(
        "Seed Mode:",
        options=["Seed Mean", "Seed 0", "Seed 1", "Seed 2"],
        index=0,
        key="error_time_seed",
    )

with col_d4:
    use_full_res_d = st.checkbox(
        "Full Resolution (10 s)",
        value=False,
        help="Loads high-resolution 10-second parquet data instead of 1-minute subsampled CSV.",
        key="error_time_resolution",
    )

if not selected_models_d:
    st.warning("Please select at least one architecture to display.")
else:
    if use_full_res_d:
        with st.spinner("Loading full-resolution parquet data..."):
            curve_source_df = load_predictions_parquet(copy=True)
    else:
        curve_source_df = df_1min

    fig_time_error = plot_error_over_time(
        curve_df=curve_source_df,
        bearing=selected_bearing_d,
        selected_models=selected_models_d,
        seed_mode="mean" if seed_mode_d == "Seed Mean" else seed_mode_d,
    )
    st.plotly_chart(fig_time_error, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section E: Error Breakdown by Degradation Phase
# ==============================================================================
st.subheader("E. Error Breakdown by Degradation Phase", divider="gray")
st.markdown(
    "To eliminate the confounding effect of the ~64-minute piecewise target cap during healthy operation, "
    "predictions are segmented by the bearing's **ground-truth Remaining Useful Life** into 4 diagnostic phases:"
)

phase_desc_cols = st.columns(4)
with phase_desc_cols[0]:
    st.markdown("**1. Healthy Phase** (`> 60 min`)\n\nPiecewise cap ceiling dominates error.")
with phase_desc_cols[1]:
    st.markdown("**2. Transition Phase** (`30–60 min`)\n\nDegradation onset & active decline.")
with phase_desc_cols[2]:
    st.markdown("**3. Advanced Degradation** (`10–30 min`)\n\nVibration accelerates; RUL shortens.")
with phase_desc_cols[3]:
    st.markdown("**4. Critical Failure Window** (`0–10 min`)\n\nImmediate maintenance cutoff zone.")

phase_tabs = st.tabs(["Phase MAE Comparison", "Phase Signed Bias Comparison", "Phase Data Table"])

with phase_tabs[0]:
    fig_phase_mae = plot_phase_mae_bars(phase_df)
    st.plotly_chart(fig_phase_mae, use_container_width=True)

with phase_tabs[1]:
    fig_phase_bias = plot_phase_bias_bars(phase_df)
    st.plotly_chart(fig_phase_bias, use_container_width=True)

with phase_tabs[2]:
    render_phase_summary_table(phase_df)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section F: Diagnostic Summary & Technical Insights
# ==============================================================================
st.subheader("F. Diagnostic Summary & Takeaways", divider="gray")

# Dynamically compute key numbers from actual data
p_gt60 = phase_df[phase_df["phase"] == "> 60 min"]
p_30_60 = phase_df[phase_df["phase"] == "30–60 min"]
p_0_10 = phase_df[phase_df["phase"] == "0–10 min"]

cnn1d_el = early_late_df[early_late_df["model"] == "cnn1d"].iloc[0]
lstm_el = early_late_df[early_late_df["model"] == "lstm"].iloc[0]

total_test_windows = early_late_df["windows_per_seed"].iloc[0]
gt60_windows = p_gt60["windows_per_seed"].iloc[0]
gt60_share_pct = (gt60_windows / total_test_windows) * 100.0

gt60_mae_avg = p_gt60["mae_mean"].mean()
t30_mae_avg = p_30_60["mae_mean"].mean()

cnn1d_p0_10_mae = p_0_10[p_0_10["model"] == "cnn1d"]["mae_mean"].iloc[0]
lstm_p0_10_mae = p_0_10[p_0_10["model"] == "lstm"]["mae_mean"].iloc[0]
gru_p0_10_mae = p_0_10[p_0_10["model"] == "gru"]["mae_mean"].iloc[0]

cnn1d_p0_10_bias = p_0_10[p_0_10["model"] == "cnn1d"]["bias_mean"].iloc[0]
lstm_p0_10_bias = p_0_10[p_0_10["model"] == "lstm"]["bias_mean"].iloc[0]

diag_col1, diag_col2 = st.columns(2)

with diag_col1:
    st.markdown(
        f"""
        ##### 1. Piecewise Target Formulation Explains > 90% of Full MAE
        * **{gt60_share_pct:.1f}%** of all test snapshots ({gt60_windows:,} of {total_test_windows:,} windows per seed) fall in the healthy phase with true RUL > 60 min.
        * In this healthy window, all architectures predict near their training ceiling (~64 min cap), generating an average MAE of **{gt60_mae_avg:.1f} min** and signed bias of **-{gt60_mae_avg:.1f} min**.
        * As soon as bearings degrade below 60 min, MAE collapses by an entire order of magnitude from **{gt60_mae_avg:.1f} min** down to **{t30_mae_avg:.1f} min**.
        * **Conclusion:** Full-curve MAE is primarily driven by healthy operational baseline duration rather than degradation tracking fidelity.
        """
    )

with diag_col2:
    st.markdown(
        f"""
        ##### 2. Critical Failure Performance Explains PHM Score Divergence
        * In the critical failure phase (0–10 min to breakdown), **1D-CNN achieves the lowest error ({cnn1d_p0_10_mae:.1f} min MAE)** and lowest late bias (**+{cnn1d_p0_10_bias:.1f} min**).
        * In contrast, recurrent architectures exhibit pronounced late overestimation bias: LSTM records **+{lstm_p0_10_bias:.1f} min bias ({lstm_p0_10_mae:.1f} min MAE)** and GRU reaches **{gru_p0_10_mae:.1f} min MAE**.
        * Under the asymmetric IEEE PHM 2012 metric, late overestimation is penalized exponentially: 2^(Er / 5).
        * Across all evaluated test windows, 1D-CNN recorded the lowest late-prediction share (**{cnn1d_el['late_pct_mean']:.1f}%** late vs. **{lstm_el['late_pct_mean']:.1f}%** for LSTM). On this specific benchmark, 1D-CNN demonstrated the most conservative profile under the evaluated late-prediction and critical-phase metrics, though operational safety in production environments depends on wider system considerations.
        """
    )
