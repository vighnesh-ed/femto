"""Bearing-Wise and Operating Condition Performance Analysis Page.

Evaluates consistency of the five deep-learning architectures across
11 individual test bearings and 3 operating conditions.
"""
from __future__ import annotations

import streamlit as st

from dashboard.components.charts import (
    plot_bearing_heatmap,
    plot_condition_grouped_bar,
)
from dashboard.components.tables import (
    render_best_model_table,
    render_difficult_bearings_table,
)
from dashboard.config import ALL_TEST_BEARINGS, MODEL_NAMES, MODELS
from dashboard.data_loader import (
    compute_bearing_model_metrics,
    compute_best_model_per_bearing,
    compute_condition_summary,
    compute_difficult_bearings,
    load_predictions_1min,
)

st.title("🔬 Bearing-Wise & Operating Condition Analysis")
st.caption(
    "Evaluate model consistency, operating-condition sensitivity, and architectural trade-offs "
    "across all 11 test bearings of the FEMTO-ST / IEEE PHM 2012 benchmark."
)

# 1. Ingest Data and Precompute Cached Metric Aggregations
df = load_predictions_1min(copy=True)
bearing_metrics_df = compute_bearing_model_metrics(df)
cond_summary_df = compute_condition_summary(bearing_metrics_df)
best_model_df = compute_best_model_per_bearing(bearing_metrics_df)
diff_bearings_df = compute_difficult_bearings(bearing_metrics_df)

# ==============================================================================
# Section A: Bearing-Wise Full-Curve MAE Heatmap
# ==============================================================================
st.subheader("A. Full-Curve MAE Heatmap [minutes]", divider="gray")
st.markdown(
    "Mean Absolute Error calculated window-by-window over each bearing's complete run-to-failure lifetime. "
    "Metrics are evaluated independently per seed run, with values representing the **mean across 3 independent seeds** "
    "(reporting mean ± sample standard deviation; predictions are not pooled into an ensemble). Lower error is better."
)

fig_mae_heatmap = plot_bearing_heatmap(
    bearing_metrics_df=bearing_metrics_df,
    metric_col="mae_mean",
    title="Bearing-Wise Mean Absolute Error (MAE)",
    cbar_title="MAE [min]",
    colorscale="Reds",
    format_str=".1f",
    higher_is_better=False,
    std_col="mae_std",
)
st.plotly_chart(fig_mae_heatmap, use_container_width=True)

st.info(
    "💡 **MAE Observation:** Bearings with long operating lifespans (e.g. `Bearing1_3`, `Bearing1_5`, `Bearing1_6`, `Bearing1_7`, and `Bearing2_5`, "
    "each exceeding 300 minutes) consistently show higher MAE (> 130 min) across all 5 architectures. "
    "This occurs because models are trained with a piecewise RUL cap (~64 min), whereas full-curve MAE evaluates against uncapped ground-truth linear RUL, "
    "accumulating large linear residual error during the extended healthy operational phase prior to degradation onset.",
    icon="💡",
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section B: Bearing-Wise PHM Accuracy Heatmap
# ==============================================================================
st.subheader("B. Cut-Point PHM 2012 Accuracy Heatmap", divider="gray")
st.markdown(
    "Official IEEE PHM 2012 accuracy score evaluated strictly at each test bearing's truncation cutoff point. "
    "Scores are calculated independently per seed run and aggregated as the **mean across 3 independent seeds** "
    "(reporting mean ± sample standard deviation; bounded in **[0, 1]**, where higher is better and 1.0 represents a perfect prediction)."
)

fig_phm_heatmap = plot_bearing_heatmap(
    bearing_metrics_df=bearing_metrics_df,
    metric_col="phm_acc_mean",
    title="Bearing-Wise Cut-Point PHM 2012 Accuracy",
    cbar_title="PHM Accuracy",
    colorscale="YlGnBu",
    format_str=".3f",
    higher_is_better=True,
    std_col="phm_acc_std",
)
st.plotly_chart(fig_phm_heatmap, use_container_width=True)

st.info(
    "💡 **PHM Accuracy Observation:** High cut-point accuracy does not imply low full-curve MAE. "
    "For instance, on `Bearing1_6`, 1D-CNN achieves a high PHM score of 0.577 (benefiting from lenient early underestimation penalties), "
    "while LSTM and GRU drop to 0.000 due to asymmetric late overestimation penalties ($2^{Er/5}$).",
    icon="💡",
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section C: Operating-Condition Comparison
# ==============================================================================
st.subheader("C. Operating Condition Performance Comparison", divider="gray")
st.markdown(
    "Comparison of model performance across the three experimental load/speed conditions defined in the PRONOSTIA test rig. "
    "Bars represent the mean across bearings in each condition, with error bars indicating inter-bearing standard deviation."
)

st.warning(
    "⚠️ **Sample Size Caution:** Condition 1 and Condition 2 each contain **5 test bearings**. "
    "In contrast, **Condition 3 contains only 1 test bearing (`Bearing3_3`)**. "
    "Metrics for Condition 3 reflect a single bearing run and must not be interpreted with the same statistical confidence as Conditions 1 and 2.",
    icon="⚠️",
)

cond_tabs = st.tabs(["Full-Curve MAE Comparison", "Cut-Point PHM Accuracy Comparison"])

with cond_tabs[0]:
    fig_cond_mae = plot_condition_grouped_bar(
        cond_df=cond_summary_df,
        metric_col="mae_mean",
        title="Mean Absolute Error by Operating Condition",
        y_title="MAE (minutes)",
        format_str=".1f",
        higher_is_better=False,
        std_col="mae_std",
    )
    st.plotly_chart(fig_cond_mae, use_container_width=True)

with cond_tabs[1]:
    fig_cond_phm = plot_condition_grouped_bar(
        cond_df=cond_summary_df,
        metric_col="phm_mean",
        title="Cut-Point PHM 2012 Accuracy by Operating Condition",
        y_title="PHM Accuracy [0, 1]",
        format_str=".3f",
        higher_is_better=True,
        std_col="phm_std",
    )
    st.plotly_chart(fig_cond_phm, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section D: Best Model per Bearing
# ==============================================================================
st.subheader("D. Best Performing Architecture per Test Bearing", divider="gray")
st.markdown(
    "Optimal model for each bearing determined independently by **Full-Curve MAE** (lowest error) "
    "and **Cut-Point PHM Accuracy** (highest score). Ties are reported explicitly."
)

render_best_model_table(best_model_df)

st.caption(
    "*Note: The best architecture under full-curve MAE rarely matches the best architecture under cut-point PHM accuracy. "
    "Recurrent models (LSTM, GRU, CNN-LSTM) dominate MAE on smooth long runs, whereas 1D-CNN frequently scores best on cut points.*"
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section E: Difficult-Bearing Analysis
# ==============================================================================
st.subheader("E. Difficult-Bearing Diagnostic Ranking", divider="gray")
st.markdown(
    "Identifies bearings where multiple deep-learning models struggle, evaluated through "
    "transparent non-composite metrics: mean MAE across models, mean PHM score, and count of models failing the median threshold."
)

render_difficult_bearings_table(diff_bearings_df)

st.markdown("<br>", unsafe_allow_html=True)

# Technical Interpretation Breakdown
st.subheader("Diagnostic Interpretation", divider="gray")
col_diag1, col_diag2 = st.columns(2)

with col_diag1:
    st.markdown(
        r"""
        ##### 1. Full-Curve Difficulty vs. Lifetime Length
        * The bearings with the highest MAE across all models (`Bearing1_6`: $159.4\text{ min}$, `Bearing1_5`: $156.2\text{ min}$, `Bearing1_3`: $150.6\text{ min}$) are all **Condition 1 bearings with extended healthy baselines** ($> 300\text{ min}$).
        * Because all five models were trained with a global piecewise RUL cap ($\approx 64\text{ min}$), every model predicts a constant cap during healthy life, generating substantial linear divergence from true linear RUL during the first several hours.
        * This is a structural property of piecewise target formulation rather than architecture-specific model failure.
        """
    )

with col_diag2:
    st.markdown(
        r"""
        ##### 2. Cut-Point Difficulty vs. Abrupt Failure
        * Conversely, bearings where models score lowest on PHM accuracy (`Bearing2_7`: $0.000$, `Bearing2_4`: $0.000$, `Bearing3_3`: $0.002$) are **short-lived runs with abrupt failure transitions**.
        * For `Bearing2_7`, true RUL at cut is only $9.7\text{ min}$ ($580\text{ s}$). A prediction of even $15\text{ min}$ creates an error of $+55\%$, triggering the harsh exponential late penalty:
          $$2^{-55/5} = 2^{-11} \approx 0.00049$$
        * Overestimating RUL on rapid-failure bearings is catastrophic under the official PHM metric, explaining why all models record zero or near-zero accuracy on these runs.
        """
    )

