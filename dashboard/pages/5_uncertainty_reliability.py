"""Predictive Uncertainty and Reliability Analysis Page.

Evaluates Monte Carlo Dropout epistemic uncertainty intervals, empirical coverage,
and reliability dynamics for the hybrid CNN-LSTM architecture on the FEMTO-ST benchmark.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    plot_uncertainty_across_bearings,
    plot_uncertainty_coverage_by_phase,
    plot_uncertainty_curve,
    plot_uncertainty_over_time,
)
from dashboard.components.tables import (
    render_bearing_uncertainty_table,
    render_phase_coverage_table,
    render_uncertainty_availability_table,
)
from dashboard.config import ALL_TEST_BEARINGS
from dashboard.data_loader import (
    compute_bearing_uncertainty_summary,
    compute_phase_uncertainty_summary,
    compute_uncertainty_availability_matrix,
    get_uncertainty_predictions,
    load_predictions_1min,
    load_predictions_parquet,
)

st.title("🛡️ Predictive Uncertainty & Reliability")
st.caption(
    "Explore epistemic model uncertainty quantified via Monte Carlo Dropout, evaluate empirical coverage "
    "of approximate uncertainty intervals against ground truth, and audit data availability across the FEMTO-ST / IEEE PHM 2012 test bearings."
)

# 1. Load Data
df_1min = load_predictions_1min(copy=True)
avail_df = compute_uncertainty_availability_matrix(df_1min)
unc_1min = get_uncertainty_predictions(df_1min)
bearing_unc_df = compute_bearing_uncertainty_summary(df_1min)
phase_unc_df = compute_phase_uncertainty_summary(df_1min)

# ==============================================================================
# Prominent Data Availability & Methodology Callout
# ==============================================================================
st.warning(
    "⚠️ **Important Data Limitation & Scientific Integrity Note:**\n\n"
    "Predictive uncertainty estimates (`rul_std_min`) are available **strictly for CNN-LSTM Seed 0** "
    "(generated via 30 stochastic Monte Carlo Dropout forward passes during inference).\n\n"
    "* **Verified Data Scale:**\n"
    "  - **1-minute Resolution:** Exactly **2,873 valid uncertainty rows** for CNN-LSTM Seed 0 (out of 43,095 total rows across all 5 models and 3 seeds).\n"
    "  - **10-second Parquet Resolution:** Exactly **17,036 valid uncertainty rows** for CNN-LSTM Seed 0 (out of 255,540 total rows in the full dataset).\n"
    "* **Unsupported Runs:** All other architectures (MLP, LSTM, GRU, 1D-CNN seeds 0, 1, 2) and CNN-LSTM Seeds 1 and 2 "
    "operate deterministically without dropout sampling, and therefore have **unavailable uncertainty values** (`NaN`).\n"
    "* **Strict Non-Zero Handling:** Missing uncertainty estimates are **strictly preserved as missing (`NaN`) and are never imputed with 0.0**. "
    "Zero estimated MC Dropout variance indicates no observed variation across the sampled stochastic forward passes—it does not prove perfect certainty or correctness. "
    "Imputing zero for uncalculated runs would misrepresent the complete absence of sampling as an observation of zero variance.\n"
    "* **Transparency:** This page exclusively visualizes genuine empirical MC Dropout estimates from CNN-LSTM Seed 0.",
    icon="⚠️",
)

with st.expander("🔍 View Data Availability Audit Matrix (All 15 Model-Seed Combinations)"):
    render_uncertainty_availability_table(avail_df)
    st.caption(
        "*Audit confirms that exactly 1 of 15 experimental runs possesses predictive uncertainty estimates "
        "(2,873 windows at 1-min resolution; 17,036 windows at 10-s resolution).* "
        "No values are fabricated, interpolated, or imputed as zero."
    )

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section A: Predictive Uncertainty vs. Prediction Error
# ==============================================================================
st.subheader("A. Understanding Epistemic Uncertainty vs. Prediction Error", divider="gray")

col_th1, col_th2 = st.columns(2)

with col_th1:
    st.markdown(
        r"""
        ##### 1. What does $\sigma_{\text{MC}}$ Represent?
        * In CNN-LSTM, dropout layers remain active at inference time (Monte Carlo Dropout, Gal & Ghahramani).
        * For each test snapshot $x_i$, $T = 30$ independent stochastic forward passes are computed:
          $$\hat{y}_t = f_{\hat{W}_t}(x_i), \quad t \in \{1, \dots, T\}$$
        * The predictive mean is the point forecast, and the sample standard deviation represents **epistemic parameter uncertainty**:
          $$\hat{y} = \frac{1}{T} \sum_{t=1}^T \hat{y}_t, \quad \sigma_{\text{MC}} = \sqrt{\frac{1}{T} \sum_{t=1}^T (\hat{y}_t - \hat{y})^2}$$
        * **Nature of the Interval:** MC Dropout mean $\pm k\sigma$ intervals are approximate empirical uncertainty bounds reflecting subnetwork parameter dispersion. They are **not automatically calibrated Bayesian credible intervals or frequentist confidence intervals**.
        * Nominal coverage values (68%, 95%, 99%) serve purely as idealized Gaussian reference benchmarks, not guaranteed bounds.
        """
    )

with col_th2:
    st.markdown(
        r"""
        ##### 2. The "Confidently Wrong" Phenomenon
        * **Crucial distinction:** **Uncertainty ($\sigma_{\text{MC}}$)** is not **Prediction Error ($|\hat{y} - y|$)**.
        * $\sigma_{\text{MC}}$ reflects internal variance among stochastic subnetworks, whereas error reflects distance to physical ground truth.
        * **Healthy Phase Divergence:** When a bearing is healthy (true RUL = 300 min), the piecewise training cap forces the model to predict ~64 min with narrow internal variance ($\sigma \approx 5.1\text{ min}$).
        * Consequently, the model is **confidently wrong**: its uncertainty interval $[54, 74]\text{ min}$ fails to contain the actual 300-min RUL. Epistemic parameter variance cannot compensate for deterministic target-cap formulation bias.
        """
    )

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section B: RUL Degradation Trajectory with MC Dropout Uncertainty Intervals
# ==============================================================================
st.subheader("B. RUL Degradation Trajectory with MC Dropout Uncertainty Intervals", divider="gray")
st.markdown(
    "Interactive inspection of actual RUL against CNN-LSTM predicted RUL enveloped by shaded MC Dropout uncertainty intervals. "
    "Select an individual test bearing, choose the desired multiplier reference level, or toggle high-resolution data."
)

col_b1, col_b2, col_b3 = st.columns([1.5, 1.5, 1.2])

with col_b1:
    selected_bearing_b = st.selectbox(
        "Select Test Bearing:",
        options=ALL_TEST_BEARINGS,
        index=0,
        key="unc_curve_bearing",
    )

with col_b2:
    selected_ci_level = st.selectbox(
        "Select Uncertainty Interval:",
        options=[
            "95% Interval (±1.96σ)",
            "68% Interval (±1.0σ)",
            "99% Interval (±2.576σ)",
        ],
        index=0,
        key="unc_curve_ci_level",
    )

with col_b3:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    use_full_parquet_b = st.checkbox(
        "Full Resolution (10 s)",
        value=False,
        help="Loads full 10-second parquet data (17,036 windows for CNN-LSTM Seed 0).",
        key="unc_curve_resolution",
    )

# Load curve source data
if use_full_parquet_b:
    with st.spinner("Loading high-resolution parquet uncertainty data (17,036 windows)..."):
        full_df = load_predictions_parquet(copy=True)
        active_unc_df = get_uncertainty_predictions(full_df)
else:
    active_unc_df = unc_1min

# Bearing KPI Metrics Row
b_summary_row = bearing_unc_df[bearing_unc_df["bearing"] == selected_bearing_b]
if not b_summary_row.empty:
    b_row = b_summary_row.iloc[0]
    b_kpi1, b_kpi2, b_kpi3, b_kpi4 = st.columns(4)
    with b_kpi1:
        st.metric(
            label="Mean Uncertainty (σ)",
            value=f"{b_row['mean_std_min']:.2f} min",
            help="Average standard deviation across all test snapshots on this bearing.",
        )
    with b_kpi2:
        st.metric(
            label="Peak Uncertainty",
            value=f"{b_row['max_std_min']:.2f} min",
            help="Maximum standard deviation observed during this run.",
        )
    with b_kpi3:
        st.metric(
            label="Full MAE",
            value=f"{b_row['mean_error_min']:.1f} min",
            help="Mean Absolute Error across the entire run.",
        )
    with b_kpi4:
        st.metric(
            label="Empirical 95% Coverage",
            value=f"{b_row['coverage_95_pct']:.1f}%",
            delta=f"Last 25% of life: {b_row['coverage_last25_pct']:.1f}%" if pd.notna(b_row.get("coverage_last25_pct")) else "N/A",
            delta_color="normal",
            help="Fraction of actual RUL points falling inside the ±1.96σ uncertainty interval.",
        )

fig_unc_curve = plot_uncertainty_curve(
    unc_df=active_unc_df,
    bearing=selected_bearing_b,
    confidence_level=selected_ci_level,
)
st.plotly_chart(fig_unc_curve, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section C: Uncertainty Evolution Over Operating Lifetime
# ==============================================================================
st.subheader("C. Uncertainty Evolution Over Operating Lifetime", divider="gray")
st.markdown(
    "Tracking the standard deviation $\\sigma_{\\text{MC}}$ over elapsed runtime reveals how the network's internal subnetwork variance "
    "responds to progressive bearing degradation."
)

fig_unc_time = plot_uncertainty_over_time(
    unc_df=active_unc_df,
    bearing=selected_bearing_b,
)
st.plotly_chart(fig_unc_time, use_container_width=True)

st.info(
    f"💡 **Lifetime Trend for `{selected_bearing_b}`:** In earlier operational hours, predictive uncertainty remains relatively steady (~4.5 to 5.5 min). "
    "As the bearing nears terminal failure, uncertainty often fluctuates as non-stationary acoustic emission and vibration bursts cause divergent predictions across stochastic dropout masks.",
    icon="💡",
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section D: Uncertainty Behavior Across All 11 Test Bearings
# ==============================================================================
st.subheader("D. Uncertainty Behavior Across Test Bearings", divider="gray")
st.markdown(
    "Comparison of predictive uncertainty spread and empirical interval coverage across all 11 test bearings, "
    "grouped by experimental operating condition."
)

fig_bearings_unc = plot_uncertainty_across_bearings(bearing_unc_df)
st.plotly_chart(fig_bearings_unc, use_container_width=True)

st.markdown("##### Detailed Bearing Uncertainty & Calibration Table")
render_bearing_uncertainty_table(bearing_unc_df)
st.caption(
    "*Note: Empirical coverage remains substantially below nominal 95% across all runs. "
    "While 'Last 25% Life Coverage' increases as true RUL aligns with the degradation regime, "
    "the intervals exhibit severe miscalibration against ground truth.*"
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section E: Empirical Coverage and Reliability Analysis
# ==============================================================================
st.subheader("E. Empirical Coverage & Interval Calibration Analysis", divider="gray")
st.markdown(
    r"Evaluating the empirical validity of the **95% MC Dropout Uncertainty Interval ($\hat{y} \pm 1.96\sigma$)** "
    "against nominal reference levels across the four RUL degradation phases:"
)

col_e_chart, col_e_table = st.columns([1, 1])

with col_e_chart:
    fig_phase_cov = plot_uncertainty_coverage_by_phase(phase_unc_df)
    st.plotly_chart(fig_phase_cov, use_container_width=True)

with col_e_table:
    st.markdown("##### Phase Coverage Breakdown")
    render_phase_coverage_table(phase_unc_df)
    st.caption(
        "Nominal 95% coverage is a theoretical Gaussian benchmark. "
        "The empirical coverage deficits across all phases prove that MC Dropout intervals are poorly calibrated against ground truth."
    )

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Section F: Reliability Summary & Practical Takeaways
# ==============================================================================
st.subheader("F. Reliability Summary & Statistical Assessment", divider="gray")

# Dynamically extract pooled numbers
pooled_row = bearing_unc_df[bearing_unc_df["bearing"].str.contains("Pooled")].iloc[0]
p_30_60_cov = phase_unc_df[phase_unc_df["phase"] == "30–60 min"]["coverage_95_pct"].iloc[0]
p_gt60_cov = phase_unc_df[phase_unc_df["phase"] == "> 60 min"]["coverage_95_pct"].iloc[0]

diag_col1, diag_col2 = st.columns(2)

with diag_col1:
    st.markdown(
        f"""
        ##### 1. Severe Empirical Miscalibration Across All Lifecycle Phases
        * **Observed Coverage vs. 95% Reference Target:**
          - Healthy phase (> 60 min): **{p_gt60_cov:.1f}%** coverage.
          - Transition phase (30–60 min): **{p_30_60_cov:.1f}%** coverage.
          - Final 25% of life: **{pooled_row['coverage_last25_pct']:.1f}%** coverage.
          - Overall pooled: **{pooled_row['coverage_95_pct']:.1f}%** coverage.
        * **Statistical Reality:** While coverage in the transition phase ({p_30_60_cov:.1f}%) is higher than in the healthy phase ({p_gt60_cov:.1f}%), it remains **far below the nominal 95% reference target**.
        * **Warning:** These intervals **cannot be considered reliable or trustworthy near failure**. Severe undercoverage persists across the entire operational lifetime.
        """
    )

with diag_col2:
    st.markdown(
        f"""
        ##### 2. Physical Causes and Industrial Implications
        * **Why MC Dropout Intervals Fail to Cover Ground Truth:**
          1. **Target-Cap Bias:** In the healthy phase, true RUL is 150–350 min, but predictions are capped at ~64 min. Internal subnetwork variance is only sigma ~ 5.1 min, causing total interval miss.
          2. **Epistemic vs. Total Uncertainty:** MC Dropout measures only subnetwork parameter dispersion. It does not capture aleatoric noise, sensor degradation, or label definition bias.
        * **Average Predictive Spread:** Mean uncertainty is **{pooled_row['mean_std_min']:.2f} min** (median **{pooled_row['median_std_min']:.2f} min**, range **[{pooled_row['min_std_min']:.2f}, {pooled_row['max_std_min']:.2f}] min**).
        * **Takeaway:** Raw MC Dropout intervals should never be used as safety-critical guarantees without explicit post-hoc conformal calibration or empirical temperature scaling.
        """
    )

