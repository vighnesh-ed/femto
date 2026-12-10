"""Step 6: Computational Efficiency & Hardware Profiling Page.

Profiles model complexity, parameter counts, estimated FP32 parameter storage, training durations
(strictly separating final training from LOBO-CV search), amortized batched inference latency, and Pareto trade-offs.
"""
from __future__ import annotations

import streamlit as st

from dashboard.components.charts import (
    plot_efficiency_performance_tradeoff,
    plot_inference_latency_and_throughput,
    plot_model_parameters,
    plot_training_duration_comparison,
)
from dashboard.components.tables import (
    render_complexity_table,
    render_inference_efficiency_table,
    render_training_efficiency_table,
)
from dashboard.data_loader import (
    compute_efficiency_summary,
    compute_efficiency_tradeoffs,
    load_metadata,
    load_predictions_1min,
    load_summary,
)

st.title("⚡ Computational Efficiency & Hardware Profiling")
st.caption(
    "Profile model complexity, estimated FP32 storage, training durations, and amortized batched inference throughput "
    "across all five deep-learning architectures on the FEMTO-ST / IEEE PHM 2012 benchmark."
)

# 1. Load Pre-Computed Benchmark Artifacts (Cached, Read-Only)
meta_df = load_metadata(copy=True)
summary_df = load_summary(copy=True)
preds_1min = load_predictions_1min(copy=True)

eff_df = compute_efficiency_summary(meta_df, summary_df)
tradeoff_df = compute_efficiency_tradeoffs(preds_1min, summary_df, meta_df)

# 2. Executive KPI Metric Cards
kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

with kpi_col1:
    st.metric(
        label="Lowest Parameter Count",
        value="GRU",
        delta="5,729 params | 22.4 KB (Est. FP32)",
        delta_color="off",
        help="Lowest parameter count and estimated FP32 parameter weight storage in this benchmark.",
    )

with kpi_col2:
    st.metric(
        label="Lowest Batched Latency",
        value="MLP",
        delta="7.8 µs / win | 128.2k win/s",
        delta_color="off",
        help="Lowest amortized per-window inference latency in batched PyTorch CPU evaluation.",
    )

with kpi_col3:
    st.metric(
        label="Fastest Benchmark Train",
        value="MLP",
        delta="0.65 ± 0.16 s",
        delta_color="off",
        help="Shortest final training duration on 6 learning bearings for 1 pinned epoch.",
    )

with kpi_col4:
    st.metric(
        label="Highest PHM Cut-Point Score",
        value="1D-CNN",
        delta="0.188 PHM | 11.5% Late",
        delta_color="off",
        help="Highest aggregate cut-point PHM accuracy and lowest late-prediction share (11.5%) among exported models.",
    )

st.markdown("---")

# ==============================================================================
# Section A — Model Complexity & Storage Footprint
# ==============================================================================
st.subheader("A. Model Complexity & Parameter Storage")
st.markdown(
    "Comparison of total and trainable parameter counts alongside estimated FP32 parameter storage. "
    "All five architectures feature **100% trainable parameters** (no pre-trained backbones or frozen weights).\n\n"
    "*Note: Storage metrics reflect **Estimated FP32 Parameter Storage** ($N_{\\text{params}} \\times 4\\text{ bytes} / 1024$), "
    "representing raw in-memory weight storage rather than serialized checkpoint file sizes on disk.*"
)

fig_params = plot_model_parameters(eff_df)
st.plotly_chart(fig_params, use_container_width=True)

render_complexity_table(eff_df)

with st.expander("💡 Architectural Complexity Analysis: Why does MLP have the most parameters?"):
    st.markdown(
        """
        - **MLP has the largest parameter count (87,681 params, 342.5 KB estimated FP32 storage):**
          The model input is a sliding window of **$W = 30$ consecutive snapshots $\\times F = 20$ engineered features** (spanning 5 minutes of operation).
          In [`src/models/mlp.py`](file:///d:/Femto/femto/src/models/mlp.py), the non-sequential MLP flattens this $(30, 20)$ window into a **$30 \\times 20 = 600$-dimensional** input vector.
          Connecting 600 inputs to the initial dense layer of 128 hidden units requires $600 \\times 128 = 76,800$ weights plus 128 biases ($76,928$ parameters in Layer 1 alone),
          accounting for 87.7% of the model's total 87,681 parameters.
        - **Recurrent networks (GRU: 5,729 params; LSTM: 7,457 params) are far more compact:**
          Recurrent models in [`src/models/recurrent.py`](file:///d:/Femto/femto/src/models/recurrent.py) sequentially unroll across the **30 time steps**,
          processing the $F = 20$ features at each step (input dimension 20, hidden dimension 32). The recurrent gate matrices are temporally weight-shared across
          all 30 steps, keeping parameter counts extraordinarily small ($11.8\\times$ to $15.3\\times$ smaller than MLP).
        - **1D-CNN (39,649 params) and CNN-LSTM (41,505 params):**
          Temporal 1D convolutional filters sweep across the 30-snapshot timeline with shared kernels ($k = 3$), extracting local temporal degradation patterns
          before feeding dense or recurrent pooling heads.
        - **Representation Hierarchy Distinction:**
          Raw vibration bursts ($2,560$ samples per channel per snapshot) are never fed directly to the neural networks. Instead, feature engineering reduces each burst
          to 20 statistical and spectral features, which are then windowed into $(30, 20)$ tensors for deep-learning model ingestion.
        """
    )

st.markdown("---")

# ==============================================================================
# Section B — Training Efficiency & Hyperparameter Search Separation
# ==============================================================================
st.subheader("B. Training Duration & Search Cost Separation")
st.markdown(
    "To maintain methodological transparency, **final benchmark training duration** on the 6 learning bearings "
    "is strictly distinguished from the offline **LOBO-CV hyperparameter search duration**."
)

fig_train = plot_training_duration_comparison(eff_df)
st.plotly_chart(fig_train, use_container_width=True)

render_training_efficiency_table(eff_df)

st.info(
    "**Methodological Distinction:**\n\n"
    "- **Final Benchmark Training (Mean: 0.65 s to 2.67 s):** Measures wall-clock training on the combined 6 learning bearings "
    "for the pinned epoch budget (1 epoch for MLP, LSTM, GRU, CNN-LSTM; 2 epochs for 1D-CNN) across Seeds 0, 1, and 2 in the benchmark environment.\n"
    "- **LOBO-CV Search Duration (109.7 s to 664.0 s):** Measures the offline Leave-One-Bearing-Out Cross-Validation sweep "
    "across 6 folds and 15 candidate epochs (90 training iterations per architecture) used to select the optimal training epoch."
)

st.markdown("---")

# ==============================================================================
# Section C — Inference Latency & Streaming Throughput
# ==============================================================================
st.subheader("C. Inference Latency & Batched Throughput")
st.markdown(
    "Inference was profiled under a **PyTorch CPU-only environment** (`torch 2.8.0+cpu`) over the entire test benchmark of "
    "**17,036 windows** (across all 11 test bearings) in `eval()` mode with `torch.no_grad()`.\n\n"
    "**Important Measurement Distinctions:**\n"
    "- **Total Test Batch Duration:** Wall-clock duration to evaluate all 17,036 test windows in a single benchmark execution ($0.133\\text{ s}$ to $0.714\\text{ s}$).\n"
    "- **Amortized Batched Latency per Window:** Derived average latency per window ($\\text{Total Duration} / 17,036 = 7.8\\ \\mu\\text{s}$ to $41.9\\ \\mu\\text{s}$). "
    "This is an **amortized batched measurement**, not single-window unbatched streaming latency.\n"
    "- **Derived Throughput:** Windows processed per second ($1000 / \\text{Latency [ms]} = 23,866$ to $128,205\\text{ windows/s}$)."
)

fig_infer = plot_inference_latency_and_throughput(eff_df)
st.plotly_chart(fig_infer, use_container_width=True)

render_inference_efficiency_table(eff_df)

with st.expander("⚡ Complexity vs. Latency Inversion: Plausible Architectural Explanation"):
    st.markdown(
        """
        An apparent inversion is observed between model parameter count and measured amortized batched latency:
        
        1. **MLP achieved the lowest amortized batched latency (7.8 µs/window, 128,205 win/s):**
           *Plausible architectural hypothesis (not a proven causal result):* MLP operations consist entirely of feedforward
           matrix multiplications without sequential loop dependencies. In a CPU execution environment, these operations can leverage
           highly optimized multi-threaded BLAS libraries (e.g., OpenBLAS / MKL / oneDNN) and SIMD vectorization across CPU cores.
        2. **Recurrent models incur higher amortized latency (LSTM: 19.5 µs, CNN-LSTM: 39.6 µs, GRU: 41.9 µs):**
           Recurrent architectures must sequentially unroll 30 time steps (one per snapshot in the 5-minute window), introducing step-by-step
           sequential dependencies that inherently limit temporal parallelization during inference compared to feedforward matrix multiplications.
        3. **Scope note:** These values reflect amortized batch throughput in the benchmark environment; they do not establish
           single-sample streaming performance on real-time embedded hardware.
        """
    )

st.markdown("---")

# ==============================================================================
# Section D — Efficiency vs. Predictive Performance (Pareto Trade-Offs)
# ==============================================================================
st.subheader("D. Efficiency vs. Predictive Performance: Pareto Analysis")
st.markdown(
    "Edge deployment requires balancing computational cost (estimated parameter storage, latency, training time) "
    "against prognostics accuracy and operational safety. Inspect multi-dimensional Pareto trade-offs below."
)

tradeoff_tab1, tradeoff_tab2, tradeoff_tab3, tradeoff_tab4 = st.tabs([
    "📦 Estimated FP32 Size vs. Full MAE",
    "⏱️ Batched Latency vs. PHM Accuracy",
    "🛡️ Parameters vs. Late Share",
    "🎛️ Custom Trade-Off Explorer",
])

with tradeoff_tab1:
    fig_trade1 = plot_efficiency_performance_tradeoff(
        tradeoff_df,
        x_col="model_size_kb",
        y_col="full_mae_min",
        x_label="Estimated FP32 Size [KB]",
        y_label="Full-Curve MAE [min]",
        higher_x_better=False,
        higher_y_better=False,
    )
    st.plotly_chart(fig_trade1, use_container_width=True)
    st.caption("Lower estimated FP32 size (left) and lower MAE (bottom) are preferred. GRU minimizes parameter storage; 1D-CNN optimizes degradation tracking.")

with tradeoff_tab2:
    fig_trade2 = plot_efficiency_performance_tradeoff(
        tradeoff_df,
        x_col="inference_latency_us_mean",
        y_col="phm_accuracy_mean",
        x_label="Amortized Batched Latency [µs / window]",
        y_label="PHM 2012 Cut-Point Accuracy",
        higher_x_better=False,
        higher_y_better=True,
    )
    st.plotly_chart(fig_trade2, use_container_width=True)
    st.caption("Lower latency (left) and higher PHM accuracy (top) are preferred. 1D-CNN dominates PHM accuracy; MLP achieves lowest batched latency.")

with tradeoff_tab3:
    fig_trade3 = plot_efficiency_performance_tradeoff(
        tradeoff_df,
        x_col="parameter_count",
        y_col="late_share_pct",
        x_label="Total Parameter Count",
        y_label="Late Prediction Share [%]",
        higher_x_better=False,
        higher_y_better=False,
    )
    st.plotly_chart(fig_trade3, use_container_width=True)
    st.caption("Lower parameter count (left) and lower late share (bottom) are preferred. 1D-CNN produces the lowest late share (11.5%), while MLP is 13.7% and recurrent architectures range from 19.1% to 19.3%.")

with tradeoff_tab4:
    col_x_sel, col_y_sel = st.columns(2)
    metric_options = {
        "model_size_kb": ("Estimated FP32 Size [KB]", False),
        "parameter_count": ("Parameter Count", False),
        "train_duration_mean_s": ("Final Train Duration [s]", False),
        "epoch_selection_duration_s": ("LOBO-CV Search Duration [s]", False),
        "inference_latency_us_mean": ("Amortized Batched Latency [µs / window]", False),
        "throughput_windows_per_s": ("Derived Throughput [windows / s]", True),
        "phm_accuracy_mean": ("PHM 2012 Accuracy", True),
        "full_mae_min": ("Full-Curve MAE [min]", False),
        "cut_mae_min": ("Cut-Point MAE [min]", False),
        "full_rmse_min": ("Full-Curve RMSE [min]", False),
        "late_share_pct": ("Late Prediction Share [%]", False),
    }

    with col_x_sel:
        x_choice = st.selectbox(
            "Select X-Axis Metric (Efficiency)",
            options=["model_size_kb", "parameter_count", "inference_latency_us_mean", "throughput_windows_per_s", "train_duration_mean_s"],
            index=0,
            format_func=lambda k: metric_options[k][0],
        )

    with col_y_sel:
        y_choice = st.selectbox(
            "Select Y-Axis Metric (Predictive Performance)",
            options=["phm_accuracy_mean", "full_mae_min", "cut_mae_min", "late_share_pct", "full_rmse_min"],
            index=0,
            format_func=lambda k: metric_options[k][0],
        )

    x_lbl, x_higher = metric_options[x_choice]
    y_lbl, y_higher = metric_options[y_choice]

    fig_custom = plot_efficiency_performance_tradeoff(
        tradeoff_df,
        x_col=x_choice,
        y_col=y_choice,
        x_label=x_lbl,
        y_label=y_lbl,
        higher_x_better=x_higher,
        higher_y_better=y_higher,
    )
    st.plotly_chart(fig_custom, use_container_width=True)

st.markdown("---")

# ==============================================================================
# Section E — Practical Deployment Takeaways & Limitations
# ==============================================================================
st.subheader("E. Practical Deployment Takeaways & Engineering Guidelines")

takeaway_col1, takeaway_col2 = st.columns(2)

with takeaway_col1:
    st.markdown(
        """
        #### 🎯 Empirical Benchmark Findings & Architectural Profiles
        
        1. **Smallest Model Architecture:**
           - **GRU (5,729 parameters, 22.4 KB estimated FP32 weights)**
           - Lowest parameter count and estimated parameter storage in this benchmark ($15.3\\times$ smaller than MLP).
           - *Embedded / TinyML qualification:* Real-world microcontroller deployment requires total SRAM for activations,
             input/output ping-pong buffers, execution stack, runtime overhead, and an inference engine (e.g. TFLite Micro / CMSIS-NN).
             The 22.4 KB figure represents parameter storage only and does not imply verified deployment or guaranteed fit on a 64 KB SRAM microcontroller.
        2. **Lowest Measured Batched Latency:**
           - **MLP (7.8 µs amortized latency, 128,205 win/s derived throughput)**
           - Fastest model under batched PyTorch CPU evaluation.
           - *Streaming qualification:* This is an amortized batched measurement across 17,036 windows. It does not constitute validation
             for kilohertz single-sample streaming telemetry or prove edge re-training capability.
        3. **Highest Aggregate PHM Cut-Point Score:**
           - **1D-CNN (0.188 PHM score, 11.5% late share, 23.6 µs amortized latency)**
           - Achieves the highest cut-point score and lowest late-prediction share among all evaluated models in the benchmark,
             with moderate complexity (39,649 parameters, 154.9 KB estimated FP32 size).
        4. **Uncertainty Quantification Status:**
           - **CNN-LSTM (Seed 0 Only)**
           - CNN-LSTM Seed 0 is the only run in the exported benchmark with experimental MC Dropout estimates.
           - *Calibration limitation:* As established in the Step 5 diagnostic audit, observed empirical 95% interval coverage
             is only approximately 7.7% across all test bearings and remains poor across all lifecycle phases. It cannot be
             recommended for validated confidence-guided maintenance scheduling without recalibration.
        """
    )

with takeaway_col2:
    st.markdown(
        """
        #### ⚖️ Operational Summary Matrix
        """
    )
    summary_display = eff_df[["model_name", "parameter_count", "model_size_kb", "train_duration_mean_s", "inference_latency_us_mean"]].copy()
    summary_display.columns = ["Model", "Parameters", "Est. FP32 Size [KB]", "Train Time [s]", "Amortized Latency [µs]"]
    summary_display["Parameters"] = summary_display["Parameters"].map(lambda p: f"{p:,}")
    summary_display["Est. FP32 Size [KB]"] = summary_display["Est. FP32 Size [KB]"].map(lambda s: f"{s:.1f} KB")
    summary_display["Train Time [s]"] = summary_display["Train Time [s]"].map(lambda t: f"{t:.2f} s")
    summary_display["Amortized Latency [µs]"] = summary_display["Amortized Latency [µs]"].map(lambda l: f"{l:.1f} µs")
    st.dataframe(summary_display, use_container_width=True, hide_index=True)

# Explicit Callout on Unrecorded Metrics
st.warning(
    "⚠️ **Unrecorded Benchmark Metrics & Profiling Scope:**\n\n"
    "- **Peak RAM & VRAM Memory Footprints:** Peak runtime memory during PyTorch training and inference was not captured "
    "during benchmark export and is strictly omitted rather than estimated or fabricated.\n"
    "- **Floating Point Operations (FLOPs / MACs):** FLOP counts depend on specific hardware compilation and execution engines "
    "and are not recorded in the benchmark artifacts.\n"
    "- **Amortized Batch vs. Streaming Latency:** Reported latencies reflect amortized batched PyTorch CPU execution across 17,036 test windows. "
    "Single-window unbatched streaming latency on bare-metal target hardware was not measured."
)
