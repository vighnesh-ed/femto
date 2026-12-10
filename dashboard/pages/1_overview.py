"""Overview and Benchmark Comparison Page.

Displays executive summary KPIs, unified model comparison table,
bar comparisons for MAE, RMSE, and PHM accuracy, and a balanced interpretation.
"""
from __future__ import annotations

import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.components.charts import plot_model_bar_metric
from dashboard.components.tables import render_model_comparison_table
from dashboard.config import ALL_TEST_BEARINGS, MODEL_NAMES, MODELS
from dashboard.data_loader import (
    get_model_benchmark_table,
    load_metadata,
    load_predictions_1min,
    load_summary,
)

st.title("📊 Model Performance Overview")
st.caption(
    "Unified benchmark evaluation of five deep-learning architectures on the "
    "FEMTO-ST / IEEE PHM 2012 Bearing Dataset (11 test bearings, 3 random seeds)."
)

# 1. Load pre-computed artifacts
pred_df = load_predictions_1min(copy=True)
meta_df = load_metadata(copy=True)
summary_df = load_summary(copy=True)

# 2. Compute Benchmark Comparison Dataframe
benchmark_table = get_model_benchmark_table(pred_df, meta_df)

# Identify best performers
best_phm_row = benchmark_table.loc[benchmark_table["phm_accuracy_mean"].idxmax()]
best_mae_row = benchmark_table.loc[benchmark_table["full_mae_min"].idxmin()]
best_rmse_row = benchmark_table.loc[benchmark_table["full_rmse_min"].idxmin()]

# 3. KPI Section
st.subheader("Key Benchmark Indicators", divider="gray")

kpi_cards = [
    {
        "title": "Models Evaluated",
        "value": f"{len(MODELS)}",
        "subtitle": "MLP, LSTM, GRU, 1D-CNN, CNN-LSTM",
    },
    {
        "title": "Test Bearings",
        "value": f"{len(ALL_TEST_BEARINGS)}",
        "subtitle": "Across 3 Operating Conditions",
    },
    {
        "title": "Random Seeds",
        "value": "3",
        "subtitle": "Seeds 0, 1, 2",
    },
    {
        "title": "Best Cut PHM Accuracy (↑)",
        "value": f"{best_phm_row['phm_accuracy_mean']:.3f}",
        "subtitle": f"{MODEL_NAMES.get(best_phm_row['model'])} (Penalty: {1.0 - best_phm_row['phm_accuracy_mean']:.3f})",
        "help_text": "IEEE PHM 2012 exponential scoring at the 5-minute truncation point. Higher is better.",
    },
    {
        "title": "Best Full-Curve MAE (↓)",
        "value": f"{best_mae_row['full_mae_min']:.1f} min",
        "subtitle": f"{MODEL_NAMES.get(best_mae_row['model'])}",
        "help_text": "Mean Absolute Error evaluated window-by-window over all full test runs. Lower is better.",
    },
    {
        "title": "Best Full-Curve RMSE (↓)",
        "value": f"{best_rmse_row['full_rmse_min']:.1f} min",
        "subtitle": f"{MODEL_NAMES.get(best_rmse_row['model'])}",
        "help_text": "Root Mean Squared Error over all test snapshots. Penalizes large prediction errors.",
    },
]

render_kpi_row(kpi_cards)

st.markdown("<br>", unsafe_allow_html=True)

# 4. Model Comparison Table
st.subheader("Benchmark Comparison Table", divider="gray")
st.markdown(
    "Metrics are calculated across all 11 test bearings over 3 seeds. "
    "**Cut-Point metrics** reflect predictions made at the official 5-minute evaluation cutoff; "
    "**Full-Curve metrics** evaluate predictions across the entire run-to-failure lifetime."
)

render_model_comparison_table(benchmark_table)

st.markdown("<br>", unsafe_allow_html=True)

# 5. Interactive Comparison Charts
st.subheader("Comparative Metric Visualizations", divider="gray")

chart_tabs = st.tabs(["Full-Curve MAE", "Full-Curve RMSE", "Cut-Point PHM Accuracy"])

with chart_tabs[0]:
    fig_mae = plot_model_bar_metric(
        benchmark_table,
        metric_col="full_mae_min",
        title="Full-Curve Mean Absolute Error (MAE)",
        y_title="MAE (minutes)",
        higher_is_better=False,
        format_str=".1f",
    )
    st.plotly_chart(fig_mae, use_container_width=True)

with chart_tabs[1]:
    fig_rmse = plot_model_bar_metric(
        benchmark_table,
        metric_col="full_rmse_min",
        title="Full-Curve Root Mean Squared Error (RMSE)",
        y_title="RMSE (minutes)",
        higher_is_better=False,
        format_str=".1f",
    )
    st.plotly_chart(fig_rmse, use_container_width=True)

with chart_tabs[2]:
    fig_phm = plot_model_bar_metric(
        benchmark_table,
        metric_col="phm_accuracy_mean",
        title="Cut-Point PHM 2012 Accuracy",
        y_title="Accuracy [0, 1]",
        higher_is_better=True,
        format_str=".3f",
        error_col="phm_accuracy_std",
    )
    st.plotly_chart(fig_phm, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# 6. Technical Interpretation Section
st.subheader("Benchmark Interpretation & Operational Trade-offs", divider="gray")

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        r"""
        ##### 1. Metric Divergence: Cut-Point vs. Full-Curve
        * **1D-CNN achieves the highest cut-point PHM accuracy (0.188)**, yet it exhibits the **highest full-curve MAE (131.9 min)**.
        * This divergence occurs because the official IEEE PHM 2012 metric is asymmetric: late predictions are penalized four times more severely than early predictions ($5\%$ error half-life vs. $20\%$ error half-life). 1D-CNN tends to produce lower RUL predictions near the cut point, which the asymmetric formula rewards.
        * Conversely, recurrent architectures (**LSTM: 122.8 min**, **CNN-LSTM: 122.9 min**) produce more consistent predictions across the entire degradation curve, resulting in the lowest full-curve MAE.
        """
    )

with col2:
    st.markdown(
        r"""
        ##### 2. Efficiency and Complexity Trade-offs
        * **MLP** is the fastest architecture to train ($0.65\text{ s}$ per seed) and delivers the lowest inference latency ($7.8\,\mu\text{s}$ per window), with competitive full-curve MAE ($126.8\text{ min}$).
        * **Recurrent models (LSTM, GRU, CNN-LSTM)** exhibit slightly higher latency ($19.5 - 41.9\,\mu\text{s}$) and training time, but provide smoother trajectory tracking during mid-life operation.
        * **CNN-LSTM** uniquely enables Monte Carlo Dropout inference (providing calibrated epistemic uncertainty ribbons on seed 0) without Batch Normalization distortion.
        """
    )
