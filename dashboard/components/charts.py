"""Plotly chart generation components for the FEMTO-ST dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.config import (
    GROUND_TRUTH_COLOR,
    GROUND_TRUTH_STYLE,
    MODEL_COLORS,
    MODEL_NAMES,
)


def get_empty_figure(message: str = "No data selected") -> go.Figure:
    """Return an empty figure with a placeholder message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="gray"),
    )
    fig.update_layout(
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=400,
    )
    return fig


def plot_model_bar_metric(
    table: pd.DataFrame,
    metric_col: str,
    title: str,
    y_title: str,
    higher_is_better: bool = False,
    format_str: str = ".1f",
    error_col: str | None = None,
) -> go.Figure:
    """Generate a clean, standardized Plotly bar chart comparing all 5 models."""
    df = table.copy()
    if df.empty or metric_col not in df.columns:
        return get_empty_figure(f"Metric '{metric_col}' not available")

    models = df["model"].tolist()
    labels = [MODEL_NAMES.get(m, m) for m in models]
    values = df[metric_col].tolist()
    colors = [MODEL_COLORS.get(m, "#4A5568") for m in models]

    error_y = None
    if error_col and error_col in df.columns:
        errors = df[error_col].fillna(0).tolist()
        error_y = dict(type="data", array=errors, visible=True)

    text_labels = [f"{v:{format_str}}" for v in values]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            text=text_labels,
            textposition="auto",
            marker=dict(color=colors, line=dict(color="#2D3748", width=1)),
            error_y=error_y,
            hovertemplate="<b>%{x}</b><br>" + y_title + ": %{y:" + format_str + "}<extra></extra>",
        )
    )

    # Highlight best performing model
    best_idx = int(np.argmax(values)) if higher_is_better else int(np.argmin(values))
    best_label = labels[best_idx]
    best_val = values[best_idx]

    direction_note = "Higher is better (↑)" if higher_is_better else "Lower is better (↓)"

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:12px;color:gray;'>Best: {best_label} ({best_val:{format_str}}) | {direction_note}</span>",
            x=0.02,
        ),
        xaxis=dict(title="Model Architecture", tickfont=dict(size=12)),
        yaxis=dict(title=y_title, showgrid=True, gridcolor="#E2E8F0"),
        template="plotly_white",
        margin=dict(l=40, r=20, t=65, b=40),
        height=380,
    )
    return fig


def plot_rul_curve(
    curve_df: pd.DataFrame,
    bearing: str,
    selected_models: list[str],
    seed_label: str,
    resolution_label: str = "1-minute",
    cut_snapshot: int | None = None,
) -> go.Figure:
    """Plot Actual RUL vs Predicted RUL over time for one or more models.

    Parameters
    ----------
    curve_df : pd.DataFrame
        Filtered dataframe containing elapsed_time_min, rul_true_min, and rul_pred_min.
        May contain single model or multiple models.
    bearing : str
        Bearing name (e.g. Bearing1_3).
    selected_models : list[str]
        List of model keys to display.
    seed_label : str
        Human-readable seed label ("Seed 0", "Seed 1", "Seed 2", or "Seed Mean (N=3)").
    resolution_label : str
        Data resolution descriptor.
    cut_snapshot : int, optional
        The cut snapshot index if available.
    """
    if curve_df.empty:
        return get_empty_figure("No prediction data for the selected configuration")

    fig = go.Figure()

    # 1. Ground Truth Linear RUL Line
    # Extract unique ground truth points directly from curve_df
    ref_slice = (
        curve_df[["elapsed_time_min", "rul_true_min"]]
        .drop_duplicates(subset=["elapsed_time_min"])
        .sort_values("elapsed_time_min")
    )

    # Dual-layer styling guarantees visibility across both dark and light Streamlit themes:
    # A luminous underlay casing (width=5.0) ensures high contrast on dark backgrounds,
    # while crisp dark dashes (width=2.5) remain prominent on light backgrounds.
    fig.add_trace(
        go.Scatter(
            x=ref_slice["elapsed_time_min"],
            y=ref_slice["rul_true_min"],
            mode="lines",
            name="Actual Linear RUL (casing)",
            line=dict(color="#FFFFFF", width=5.0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ref_slice["elapsed_time_min"],
            y=ref_slice["rul_true_min"],
            mode="lines",
            name="Actual Linear RUL",
            line=dict(color="#0F172A", dash="dash", width=2.5),
            hovertemplate="<b>Actual Linear RUL</b><br>Time: %{x:.1f} min<br>True RUL: %{y:.1f} min<extra></extra>",
        )
    )

    # 2. Add each model's prediction curve
    for m in selected_models:
        m_slice = curve_df[curve_df["model"] == m].sort_values("elapsed_time_min")
        if m_slice.empty:
            continue

        model_color = MODEL_COLORS.get(m, "#4A5568")
        display_name = MODEL_NAMES.get(m, m)

        # Plot predicted RUL line
        fig.add_trace(
            go.Scatter(
                x=m_slice["elapsed_time_min"],
                y=m_slice["rul_pred_min"],
                mode="lines",
                name=f"{display_name} ({seed_label})",
                line=dict(color=model_color, width=2.0),
                hovertemplate=f"<b>{display_name}</b><br>Time: %{{x:.1f}} min<br>Pred: %{{y:.1f}} min<extra></extra>",
            )
        )

        # Highlight Cut-Point prediction with a marker if present
        cut_point = m_slice[m_slice["is_cut_point"]]
        if not cut_point.empty:
            cut_row = cut_point.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[cut_row["elapsed_time_min"]],
                    y=[cut_row["rul_pred_min"]],
                    mode="markers",
                    name=f"{display_name} Cut Pred",
                    marker=dict(symbol="diamond", size=10, color=model_color, line=dict(color="#000", width=1.5)),
                    hovertemplate=(
                        f"<b>{display_name} @ Cut Point</b><br>"
                        f"Time: {cut_row['elapsed_time_min']:.1f} min<br>"
                        f"Actual: {cut_row['rul_true_min']:.1f} min<br>"
                        f"Predicted: {cut_row['rul_pred_min']:.1f} min<br>"
                        f"Error: {cut_row['prediction_error_min']:+.1f} min<extra></extra>"
                    ),
                    showlegend=False,
                )
            )

    # 3. Add Official PHM 2012 Cut Marker if cut point is identified
    cut_rows = curve_df[curve_df["is_cut_point"]]
    if not cut_rows.empty:
        cut_time = float(cut_rows["elapsed_time_min"].iloc[0])

        # Vertical reference line
        fig.add_vline(
            x=cut_time,
            line=dict(color="#E53E3E", width=2, dash="dash"),
            annotation_text="PHM 2012 Cut Point",
            annotation_position="top left",
            annotation_font=dict(color="#E53E3E", size=11),
        )

        # Actual cut marker
        actual_cut_rul = float(cut_rows["rul_true_min"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=[cut_time],
                y=[actual_cut_rul],
                mode="markers",
                name="Actual @ Cut",
                marker=dict(symbol="star", size=12, color="#E53E3E", line=dict(color="#000", width=1.5)),
                hovertemplate=(
                    f"<b>Actual RUL @ Cut Point</b><br>"
                    f"Time: {cut_time:.1f} min<br>"
                    f"Actual: {actual_cut_rul:.1f} min<extra></extra>"
                ),
                showlegend=True,
            )
        )

    title_text = (
        f"<b>Actual vs. Predicted RUL: {bearing}</b> "
        f"<span style='font-size:12px;color:gray;'>({seed_label} | {resolution_label})</span>"
    )

    fig.update_layout(
        title=dict(text=title_text, x=0.02),
        xaxis=dict(title="Elapsed Time (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="Remaining Useful Life (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=80, b=40),
        height=520,
    )
    return fig


# ==============================================================================
# 2. Bearing-Wise Matrix Heatmaps and Condition Comparisons (Step 3)
# ==============================================================================

def plot_bearing_heatmap(
    bearing_metrics_df: pd.DataFrame,
    metric_col: str,
    title: str,
    cbar_title: str,
    colorscale: str = "YlOrRd",
    format_str: str = ".1f",
    higher_is_better: bool = False,
    std_col: str | None = None,
) -> go.Figure:
    """Generate a 5x11 matrix heatmap of models (rows) vs bearings (columns)."""
    from dashboard.config import ALL_TEST_BEARINGS, MODELS

    if bearing_metrics_df.empty or metric_col not in bearing_metrics_df.columns:
        return get_empty_figure(f"Metric '{metric_col}' not available")

    # Pivot metric values: rows=models, cols=bearings
    pivot = bearing_metrics_df.pivot(index="model", columns="bearing", values=metric_col).reindex(
        index=MODELS, columns=ALL_TEST_BEARINGS
    )
    y_labels = [MODEL_NAMES.get(m, m) for m in pivot.index]
    x_labels = pivot.columns.tolist()
    z_values = pivot.values

    # Optional std pivot for hover
    if std_col and std_col in bearing_metrics_df.columns:
        std_pivot = bearing_metrics_df.pivot(index="model", columns="bearing", values=std_col).reindex(
            index=MODELS, columns=ALL_TEST_BEARINGS
        )
        custom_data = std_pivot.values
    else:
        custom_data = None

    # Determine metric name and unit for exact hover formatting
    metric_lower = metric_col.lower()
    cbar_lower = cbar_title.lower()
    if "mae" in metric_lower or "mae" in cbar_lower:
        metric_name = "MAE"
        unit_str = " min"
    elif "phm" in metric_lower or "phm" in cbar_lower:
        metric_name = "PHM Accuracy"
        unit_str = ""
    else:
        metric_name = cbar_title
        unit_str = ""

    # Build 2D hover matrix for guaranteed string formatting across browsers
    hover_matrix = []
    for r_idx, row in enumerate(z_values):
        hover_row = []
        for c_idx, val in enumerate(row):
            m_label = y_labels[r_idx]
            b_label = x_labels[c_idx]
            if pd.isna(val):
                hover_row.append(f"<b>Model:</b> {m_label}<br><b>Bearing:</b> {b_label}<br><b>{metric_name}:</b> N/A")
            elif custom_data is not None and pd.notna(custom_data[r_idx][c_idx]):
                s_val = custom_data[r_idx][c_idx]
                hover_row.append(
                    f"<b>Model:</b> {m_label}<br>"
                    f"<b>Bearing:</b> {b_label}<br>"
                    f"<b>{metric_name}:</b> {val:{format_str}} ± {s_val:{format_str}}{unit_str}"
                )
            else:
                hover_row.append(
                    f"<b>Model:</b> {m_label}<br>"
                    f"<b>Bearing:</b> {b_label}<br>"
                    f"<b>{metric_name}:</b> {val:{format_str}}{unit_str}"
                )
        hover_matrix.append(hover_row)

    # Text annotations inside cells
    text_values = [[f"{v:{format_str}}" if pd.notna(v) else "—" for v in row] for row in z_values]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=x_labels,
            y=y_labels,
            colorscale=colorscale,
            text=text_values,
            texttemplate="%{text}",
            textfont=dict(size=11),
            hovertext=hover_matrix,
            hovertemplate="%{hovertext}<extra></extra>",
            colorbar=dict(title=cbar_title, thickness=16, len=0.85),
            showscale=True,
        )
    )

    direction_note = "Higher is better (↑)" if higher_is_better else "Lower is better (↓)"

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:12px;color:gray;'>Mean across 3 seeds | {direction_note}</span>",
            x=0.02,
        ),
        xaxis=dict(title="Test Bearing", tickangle=-30, tickfont=dict(size=11), showgrid=False),
        yaxis=dict(title="Model Architecture", tickfont=dict(size=12), autorange="reversed", showgrid=False),
        template="plotly_white",
        margin=dict(l=50, r=40, t=75, b=60),
        height=360,
    )
    return fig


def plot_condition_grouped_bar(
    cond_df: pd.DataFrame,
    metric_col: str,
    title: str,
    y_title: str,
    format_str: str = ".1f",
    higher_is_better: bool = False,
    std_col: str | None = None,
) -> go.Figure:
    """Grouped bar chart comparing the five models across the three operating conditions."""
    from dashboard.config import MODELS

    if cond_df.empty or metric_col not in cond_df.columns:
        return get_empty_figure(f"Condition data for '{metric_col}' not available")

    fig = go.Figure()

    # Shorten condition labels for clean x-axis rendering
    cond_short_map = {
        "Condition 1 (1800 rpm, 4000 N)": "Condition 1 (N=5)<br><span style='font-size:10px;'>1800 rpm, 4000 N</span>",
        "Condition 2 (1650 rpm, 4200 N)": "Condition 2 (N=5)<br><span style='font-size:10px;'>1650 rpm, 4200 N</span>",
        "Condition 3 (1500 rpm, 5000 N)": "Condition 3 (N=1)*<br><span style='font-size:10px;'>1500 rpm, 5000 N</span>",
    }

    # Unique conditions in order
    all_conditions = [
        "Condition 1 (1800 rpm, 4000 N)",
        "Condition 2 (1650 rpm, 4200 N)",
        "Condition 3 (1500 rpm, 5000 N)",
    ]
    x_display = [cond_short_map.get(c, c) for c in all_conditions]

    for m in MODELS:
        m_slice = cond_df[cond_df["model"] == m].set_index("condition").reindex(all_conditions).reset_index()
        y_vals = m_slice[metric_col].tolist()
        model_name = MODEL_NAMES.get(m, m)
        model_color = MODEL_COLORS.get(m, "#4A5568")

        error_y = None
        if std_col and std_col in m_slice.columns:
            std_vals = m_slice[std_col].fillna(0).tolist()
            error_y = dict(type="data", array=std_vals, visible=True)

        text_labels = [f"{v:{format_str}}" if pd.notna(v) else "" for v in y_vals]

        fig.add_trace(
            go.Bar(
                name=model_name,
                x=x_display,
                y=y_vals,
                text=text_labels,
                textposition="auto",
                marker_color=model_color,
                error_y=error_y,
                hovertemplate=f"<b>{model_name}</b><br>%{{x}}<br>{y_title}: %{{y:{format_str}}}<extra></extra>",
            )
        )

    direction_note = "Higher is better (↑)" if higher_is_better else "Lower is better (↓)"

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:12px;color:gray;'>*Condition 3 contains only 1 test bearing (Bearing3_3) | {direction_note}</span>",
            x=0.02,
        ),
        xaxis=dict(title="Operating Condition", tickfont=dict(size=11)),
        yaxis=dict(title=y_title, showgrid=True, gridcolor="#E2E8F0"),
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=85, b=50),
        height=420,
    )
    return fig


# ==============================================================================
# 3. Step 4 Error Diagnostics Visualizations
# ==============================================================================

def plot_error_box_by_model(
    df: pd.DataFrame,
    show_outliers: bool = True,
) -> go.Figure:
    """Generate box plots showing signed prediction error distribution by model architecture.

    Residual definition:
        e = rul_pred_min - rul_true_min
        e > 0: Late prediction (overestimation, hazardous delay)
        e < 0: Early prediction (underestimation, conservative early warning)
    """
    from dashboard.config import MODELS

    if df.empty or "rul_pred_min" not in df.columns or "rul_true_min" not in df.columns:
        return get_empty_figure("Prediction data not available for error distribution")

    plot_df = df.copy()
    if "error" not in plot_df.columns:
        plot_df["error"] = plot_df["rul_pred_min"] - plot_df["rul_true_min"]

    fig = go.Figure()

    for m in MODELS:
        m_slice = plot_df[plot_df["model"] == m]
        if m_slice.empty:
            continue
        model_name = MODEL_NAMES.get(m, m)
        model_color = MODEL_COLORS.get(m, "#4A5568")

        fig.add_trace(
            go.Box(
                y=m_slice["error"],
                name=model_name,
                marker_color=model_color,
                boxpoints="outliers" if show_outliers else False,
                jitter=0.2,
                pointpos=0,
                hovertemplate=f"<b>{model_name}</b><br>Signed Error: %{{y:.1f}} min<extra></extra>",
            )
        )

    # Reference zero line
    fig.add_hline(
        y=0,
        line=dict(color="#EF4444", width=1.5, dash="dash"),
        annotation_text="Zero Error (y = 0)",
        annotation_position="top left",
        annotation_font=dict(color="#EF4444", size=11),
    )

    fig.update_layout(
        title=dict(
            text="<b>Signed Prediction Error Distribution by Model</b><br><span style='font-size:12px;color:gray;'>Residual = Predicted RUL − True RUL | Positive = Late (Overestimation), Negative = Early (Underestimation)</span>",
            x=0.02,
        ),
        xaxis=dict(title="Model Architecture", tickfont=dict(size=12)),
        yaxis=dict(title="Prediction Error (minutes)", showgrid=True, gridcolor="#E2E8F0", zeroline=False),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=50, r=30, t=80, b=40),
        height=450,
    )
    return fig


def plot_error_box_by_bearing(
    df: pd.DataFrame,
    model_filter: str = "all",
    show_outliers: bool = True,
) -> go.Figure:
    """Generate box plots of signed prediction error grouped by test bearing.

    Allows filtering by a specific model or comparing all models pooled.
    """
    from dashboard.config import ALL_TEST_BEARINGS

    if df.empty or "rul_pred_min" not in df.columns or "rul_true_min" not in df.columns:
        return get_empty_figure("Prediction data not available for bearing error distribution")

    plot_df = df.copy()
    if "error" not in plot_df.columns:
        plot_df["error"] = plot_df["rul_pred_min"] - plot_df["rul_true_min"]

    if model_filter != "all" and model_filter in MODELS:
        plot_df = plot_df[plot_df["model"] == model_filter]
        model_title = MODEL_NAMES.get(model_filter, model_filter)
        box_color = MODEL_COLORS.get(model_filter, "#2B6CB0")
    else:
        model_title = "All Models"
        box_color = "#3182CE"

    fig = go.Figure()

    for b in ALL_TEST_BEARINGS:
        b_slice = plot_df[plot_df["bearing"] == b]
        if b_slice.empty:
            continue

        fig.add_trace(
            go.Box(
                y=b_slice["error"],
                name=b,
                marker_color=box_color,
                boxpoints="outliers" if show_outliers else False,
                jitter=0.2,
                pointpos=0,
                hovertemplate=f"<b>{b}</b> ({model_title})<br>Signed Error: %{{y:.1f}} min<extra></extra>",
            )
        )

    # Reference zero line
    fig.add_hline(
        y=0,
        line=dict(color="#EF4444", width=1.5, dash="dash"),
        annotation_text="Zero Error",
        annotation_position="top left",
        annotation_font=dict(color="#EF4444", size=10),
    )

    fig.update_layout(
        title=dict(
            text=f"<b>Prediction Error Distribution by Test Bearing: {model_title}</b><br><span style='font-size:12px;color:gray;'>Longer bearings accumulate substantial negative bias due to the 64-min piecewise training cap</span>",
            x=0.02,
        ),
        xaxis=dict(title="Test Bearing", tickangle=-30, tickfont=dict(size=11)),
        yaxis=dict(title="Prediction Error (minutes)", showgrid=True, gridcolor="#E2E8F0", zeroline=False),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=50, r=30, t=80, b=60),
        height=450,
    )
    return fig


def plot_early_late_comparison(early_late_df: pd.DataFrame) -> go.Figure:
    """Generate dual/grouped bar chart of early vs late prediction percentages by model."""
    from dashboard.config import MODELS

    if early_late_df.empty or "late_pct_mean" not in early_late_df.columns:
        return get_empty_figure("Early/Late metric data not available")

    ordered_df = early_late_df.set_index("model").reindex(MODELS).reset_index()

    x_labels = [MODEL_NAMES.get(m, m) for m in ordered_df["model"]]
    late_pct = ordered_df["late_pct_mean"].tolist()
    early_pct = ordered_df["early_pct_mean"].tolist()

    late_text = [f"{v:.1f}%" for v in late_pct]
    early_text = [f"{v:.1f}%" for v in early_pct]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Early (% Error < 0)",
            x=x_labels,
            y=early_pct,
            text=early_text,
            textposition="auto",
            marker_color="#2B6CB0",  # Professional deep blue
            hovertemplate="<b>%{x}</b><br>Early Predictions: %{y:.1f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Bar(
            name="Late (% Error > 0)",
            x=x_labels,
            y=late_pct,
            text=late_text,
            textposition="auto",
            marker_color="#DD6B20",  # High-visibility warning amber/orange
            hovertemplate="<b>%{x}</b><br>Late Predictions: %{y:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="<b>Early vs. Late Prediction Share Across All Test Windows</b><br><span style='font-size:12px;color:gray;'>Early (underestimation, conservative) vs. Late (overestimation, hazardous)</span>",
            x=0.02,
        ),
        xaxis=dict(title="Model Architecture", tickfont=dict(size=12)),
        yaxis=dict(title="Share of Predictions (%)", range=[0, 100], showgrid=True, gridcolor="#E2E8F0"),
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=80, b=40),
        height=400,
    )
    return fig


def plot_error_over_time(
    curve_df: pd.DataFrame,
    bearing: str,
    selected_models: list[str],
    seed_mode: str = "mean",
) -> go.Figure:
    """Generate time-series chart of signed prediction error vs elapsed time for a given bearing."""
    if curve_df.empty or "rul_pred_min" not in curve_df.columns or "rul_true_min" not in curve_df.columns:
        return get_empty_figure("Curve data not available for error over time")

    b_df = curve_df[curve_df["bearing"] == bearing].copy()
    if b_df.empty:
        return get_empty_figure(f"No prediction data for {bearing}")

    if "error" not in b_df.columns:
        b_df["error"] = b_df["rul_pred_min"] - b_df["rul_true_min"]

    # Filter seed
    if seed_mode != "mean":
        try:
            s_int = int(seed_mode.replace("Seed ", ""))
            b_df = b_df[b_df["seed"] == s_int]
            seed_label = f"Seed {s_int}"
        except (ValueError, TypeError):
            seed_label = "Seed Mean"
    else:
        seed_label = "Seed Mean"

    fig = go.Figure()

    # Zero reference line
    fig.add_hline(
        y=0,
        line=dict(color="#0F172A", width=2.0, dash="dash"),
        annotation_text="Zero Error (Perfect Prediction)",
        annotation_position="bottom left",
        annotation_font=dict(color="#0F172A", size=11),
    )

    # Plot signed error curve for each selected model
    for m in selected_models:
        m_df = b_df[b_df["model"] == m]
        if m_df.empty:
            continue

        if seed_mode == "mean":
            agg_df = m_df.groupby("elapsed_time_min", as_index=False).agg({"error": "mean"})
            x_vals = agg_df["elapsed_time_min"]
            y_vals = agg_df["error"]
        else:
            m_sorted = m_df.sort_values("elapsed_time_min")
            x_vals = m_sorted["elapsed_time_min"]
            y_vals = m_sorted["error"]

        model_name = MODEL_NAMES.get(m, m)
        model_color = MODEL_COLORS.get(m, "#4A5568")

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name=model_name,
                line=dict(color=model_color, width=2.5),
                hovertemplate=f"<b>{model_name}</b><br>Time: %{{x:.1f}} min<br>Signed Error: %{{y:+.1f}} min<extra></extra>",
            )
        )

    # Cut point vertical line if present
    cut_rows = b_df[b_df["is_cut_point"]]
    if not cut_rows.empty:
        cut_time = float(cut_rows["elapsed_time_min"].iloc[0])
        fig.add_vline(
            x=cut_time,
            line=dict(color="#E53E3E", width=2, dash="dash"),
            annotation_text="PHM 2012 Cut Point",
            annotation_position="top left",
            annotation_font=dict(color="#E53E3E", size=11),
        )

    fig.update_layout(
        title=dict(
            text=f"<b>Signed Error Trajectory: {bearing}</b> <span style='font-size:12px;color:gray;'>({seed_label})</span>",
            x=0.02,
        ),
        xaxis=dict(title="Elapsed Time (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="Signed Prediction Error (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=80, b=40),
        height=500,
    )
    return fig


def plot_phase_mae_bars(phase_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart showing Mean Absolute Error across the 4 RUL degradation phases."""
    from dashboard.config import MODELS
    from dashboard.data_loader import RUL_PHASES

    if phase_df.empty or "mae_mean" not in phase_df.columns:
        return get_empty_figure("Phase MAE data not available")

    fig = go.Figure()

    for m in MODELS:
        m_slice = phase_df[phase_df["model"] == m].set_index("phase").reindex(RUL_PHASES).reset_index()
        y_vals = m_slice["mae_mean"].tolist()
        model_name = MODEL_NAMES.get(m, m)
        model_color = MODEL_COLORS.get(m, "#4A5568")

        error_y = None
        if "mae_std" in m_slice.columns:
            std_vals = m_slice["mae_std"].fillna(0).tolist()
            error_y = dict(type="data", array=std_vals, visible=True)

        text_labels = [f"{v:.1f}" if pd.notna(v) else "" for v in y_vals]

        fig.add_trace(
            go.Bar(
                name=model_name,
                x=RUL_PHASES,
                y=y_vals,
                text=text_labels,
                textposition="auto",
                marker_color=model_color,
                error_y=error_y,
                hovertemplate=f"<b>{model_name}</b><br>Phase: %{{x}}<br>Phase MAE: %{{y:.1f}} min<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text="<b>Mean Absolute Error by Degradation Phase</b><br><span style='font-size:12px;color:gray;'>Error collapses by an order of magnitude once bearings enter active degradation (≤ 60 min)</span>",
            x=0.02,
            y=0.98,
            yanchor="top",
        ),
        xaxis=dict(title="True Remaining Useful Life Phase", tickfont=dict(size=12)),
        yaxis=dict(title="Phase MAE (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=110, b=40),
        height=450,
    )
    return fig


def plot_phase_bias_bars(phase_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart showing Mean Signed Bias across the 4 RUL degradation phases."""
    from dashboard.config import MODELS
    from dashboard.data_loader import RUL_PHASES

    if phase_df.empty or "bias_mean" not in phase_df.columns:
        return get_empty_figure("Phase Bias data not available")

    fig = go.Figure()

    for m in MODELS:
        m_slice = phase_df[phase_df["model"] == m].set_index("phase").reindex(RUL_PHASES).reset_index()
        y_vals = m_slice["bias_mean"].tolist()
        model_name = MODEL_NAMES.get(m, m)
        model_color = MODEL_COLORS.get(m, "#4A5568")

        error_y = None
        if "bias_std" in m_slice.columns:
            std_vals = m_slice["bias_std"].fillna(0).tolist()
            error_y = dict(type="data", array=std_vals, visible=True)

        text_labels = [f"{v:+.1f}" if pd.notna(v) else "" for v in y_vals]

        fig.add_trace(
            go.Bar(
                name=model_name,
                x=RUL_PHASES,
                y=y_vals,
                text=text_labels,
                textposition="auto",
                marker_color=model_color,
                error_y=error_y,
                hovertemplate=f"<b>{model_name}</b><br>Phase: %{{x}}<br>Mean Signed Bias: %{{y:+.1f}} min<extra></extra>",
            )
        )

    # Reference zero line
    fig.add_hline(
        y=0,
        line=dict(color="#EF4444", width=1.5, dash="dash"),
        annotation_text="Zero Bias",
        annotation_position="bottom left",
        annotation_font=dict(color="#EF4444", size=10),
    )

    fig.update_layout(
        title=dict(
            text="<b>Mean Signed Bias by Degradation Phase</b><br><span style='font-size:12px;color:gray;'>Negative = Early Underestimation (Healthy Phase) | Positive = Late Overestimation (Degraded Phase)</span>",
            x=0.02,
            y=0.98,
            yanchor="top",
        ),
        xaxis=dict(title="True Remaining Useful Life Phase", tickfont=dict(size=12)),
        yaxis=dict(title="Mean Signed Bias (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=110, b=40),
        height=450,
    )
    return fig


# ==============================================================================
# 4. Step 5 Uncertainty & Reliability Visualizations
# ==============================================================================

def plot_uncertainty_curve(
    unc_df: pd.DataFrame,
    bearing: str,
    confidence_level: str = "95% (±1.96σ)",
) -> go.Figure:
    """Plot actual vs predicted RUL with shaded epistemic credible interval for CNN-LSTM Seed 0."""
    if unc_df.empty or "rul_std_min" not in unc_df.columns:
        return get_empty_figure("Uncertainty data not available")

    b_df = unc_df[unc_df["bearing"] == bearing].sort_values("elapsed_time_min").copy()
    if b_df.empty:
        return get_empty_figure(f"No uncertainty predictions for {bearing}")

    # Determine confidence bounds
    if "68%" in confidence_level or "1.0" in confidence_level:
        lower_col = "ci_1sigma_lower" if "ci_1sigma_lower" in b_df.columns else np.maximum(0, b_df["rul_pred_min"] - 1.0 * b_df["rul_std_min"])
        upper_col = "ci_1sigma_upper" if "ci_1sigma_upper" in b_df.columns else b_df["rul_pred_min"] + 1.0 * b_df["rul_std_min"]
        band_name = "±1.0σ (68% Uncertainty Interval)"
    elif "99%" in confidence_level or "2.576" in confidence_level:
        lower_col = "ci_99_lower" if "ci_99_lower" in b_df.columns else np.maximum(0, b_df["rul_pred_min"] - 2.576 * b_df["rul_std_min"])
        upper_col = "ci_99_upper" if "ci_99_upper" in b_df.columns else b_df["rul_pred_min"] + 2.576 * b_df["rul_std_min"]
        band_name = "±2.576σ (99% Uncertainty Interval)"
    else:
        lower_col = "ci_95_lower" if "ci_95_lower" in b_df.columns else np.maximum(0, b_df["rul_pred_min"] - 1.96 * b_df["rul_std_min"])
        upper_col = "ci_95_upper" if "ci_95_upper" in b_df.columns else b_df["rul_pred_min"] + 1.96 * b_df["rul_std_min"]
        band_name = "±1.96σ (95% Uncertainty Interval)"

    t_vals = b_df["elapsed_time_min"].values
    pred_vals = b_df["rul_pred_min"].values
    true_vals = b_df["rul_true_min"].values
    std_vals = b_df["rul_std_min"].values
    lo_vals = b_df[lower_col].values if isinstance(lower_col, str) else lower_col.values
    hi_vals = b_df[upper_col].values if isinstance(upper_col, str) else upper_col.values

    fig = go.Figure()

    # 1. Uncertainty Ribbon (Upper and Lower bounds)
    fig.add_trace(
        go.Scatter(
            x=t_vals,
            y=hi_vals,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="Upper Bound",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=t_vals,
            y=lo_vals,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(214, 158, 46, 0.22)",  # Warm amber translucent band
            hoverinfo="skip",
            showlegend=True,
            name=band_name,
        )
    )

    # 2. Dual-Layer High-Contrast Ground Truth RUL Line
    # Underlay (White casing)
    fig.add_trace(
        go.Scatter(
            x=t_vals,
            y=true_vals,
            mode="lines",
            name="Actual Ground Truth RUL",
            line=dict(color="#FFFFFF", width=5.0, dash="dash"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Foreground dashed line
    fig.add_trace(
        go.Scatter(
            x=t_vals,
            y=true_vals,
            mode="lines",
            name="Actual Ground Truth RUL",
            line=dict(color="#0F172A", width=2.5, dash="dash"),
            hovertemplate="<b>Actual RUL:</b> %{y:.1f} min<extra></extra>",
            showlegend=True,
        )
    )

    # 3. Predicted RUL Line (CNN-LSTM Seed 0)
    fig.add_trace(
        go.Scatter(
            x=t_vals,
            y=pred_vals,
            mode="lines",
            name="CNN-LSTM Prediction (Seed 0)",
            line=dict(color="#D69E2E", width=3.0),
            customdata=np.stack([std_vals, lo_vals, hi_vals], axis=-1),
            hovertemplate=(
                "<b>CNN-LSTM Prediction:</b> %{y:.1f} min<br>"
                "<b>Uncertainty (σ):</b> ±%{customdata[0]:.2f} min<br>"
                "<b>MC Dropout Interval:</b> [%{customdata[1]:.1f}, %{customdata[2]:.1f}] min<extra></extra>"
            ),
            showlegend=True,
        )
    )

    # 4. Cut Point Indicator
    cut_rows = b_df[b_df["is_cut_point"]]
    if not cut_rows.empty:
        cut_time = float(cut_rows["elapsed_time_min"].iloc[0])
        fig.add_vline(
            x=cut_time,
            line=dict(color="#E53E3E", width=2, dash="dash"),
            annotation_text="PHM 2012 Cut Point",
            annotation_position="top left",
            annotation_font=dict(color="#E53E3E", size=11),
        )

    fig.update_layout(
        title=dict(
            text=f"<b>Actual vs. Predicted RUL with MC Dropout Uncertainty: {bearing}</b><br><span style='font-size:12px;color:gray;'>CNN-LSTM Seed 0 | T=30 stochastic forward passes (approximate empirical bounds)</span>",
            x=0.02,
        ),
        xaxis=dict(title="Elapsed Time (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="Remaining Useful Life (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=85, b=40),
        height=520,
    )
    return fig


def plot_uncertainty_over_time(
    unc_df: pd.DataFrame,
    bearing: str,
) -> go.Figure:
    """Plot predictive uncertainty standard deviation (sigma) over elapsed operating lifetime."""
    if unc_df.empty or "rul_std_min" not in unc_df.columns:
        return get_empty_figure("Uncertainty data not available")

    b_df = unc_df[unc_df["bearing"] == bearing].sort_values("elapsed_time_min")
    if b_df.empty:
        return get_empty_figure(f"No uncertainty data for {bearing}")

    t_vals = b_df["elapsed_time_min"]
    std_vals = b_df["rul_std_min"]
    mean_std = float(std_vals.mean())

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=t_vals,
            y=std_vals,
            mode="lines",
            name="Uncertainty σ (MC Dropout)",
            line=dict(color="#D69E2E", width=2.5),
            hovertemplate="<b>Elapsed Time:</b> %{x:.1f} min<br><b>Uncertainty σ:</b> %{y:.2f} min<extra></extra>",
        )
    )

    # Mean uncertainty line
    fig.add_hline(
        y=mean_std,
        line=dict(color="#4A5568", width=1.5, dash="dot"),
        annotation_text=f"Bearing Mean σ: {mean_std:.2f} min",
        annotation_position="bottom right",
        annotation_font=dict(color="#4A5568", size=10),
    )

    # Cut point vertical line
    cut_rows = b_df[b_df["is_cut_point"]]
    if not cut_rows.empty:
        cut_time = float(cut_rows["elapsed_time_min"].iloc[0])
        fig.add_vline(
            x=cut_time,
            line=dict(color="#E53E3E", width=2, dash="dash"),
            annotation_text="Cut Point",
            annotation_position="top left",
            annotation_font=dict(color="#E53E3E", size=10),
        )

    fig.update_layout(
        title=dict(
            text=f"<b>Predictive Uncertainty Evolution Over Time: {bearing}</b><br><span style='font-size:12px;color:gray;'>Standard deviation across T=30 MC Dropout passes in CNN-LSTM (Seed 0)</span>",
            x=0.02,
        ),
        xaxis=dict(title="Elapsed Time (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="Predictive Uncertainty σ (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=40, r=20, t=80, b=40),
        height=380,
    )
    return fig


def plot_uncertainty_across_bearings(bearing_unc_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing mean predictive uncertainty and range across the 11 test bearings."""
    from dashboard.config import ALL_TEST_BEARINGS

    if bearing_unc_df.empty:
        return get_empty_figure("Bearing uncertainty data not available")

    # Exclude pooled summary row for per-bearing comparison
    b_df = bearing_unc_df[bearing_unc_df["bearing"].isin(ALL_TEST_BEARINGS)].copy()
    if b_df.empty:
        return get_empty_figure("No test bearings found in uncertainty summary")

    cond_color_map = {
        "Condition 1 (1800 rpm, 4000 N)": "#3182CE",
        "Condition 2 (1650 rpm, 4200 N)": "#DD6B20",
        "Condition 3 (1500 rpm, 5000 N)": "#38A169",
    }

    fig = go.Figure()

    for cond, group in b_df.groupby("condition", sort=False):
        color = cond_color_map.get(cond, "#4A5568")
        y_err_plus = (group["max_std_min"] - group["mean_std_min"]).values
        y_err_minus = (group["mean_std_min"] - group["min_std_min"]).values

        fig.add_trace(
            go.Bar(
                name=cond,
                x=group["bearing"],
                y=group["mean_std_min"],
                text=[f"{v:.2f}" for v in group["mean_std_min"]],
                textposition="auto",
                marker_color=color,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=y_err_plus,
                    arrayminus=y_err_minus,
                    visible=True,
                    thickness=1.5,
                ),
                customdata=np.stack([group["min_std_min"], group["max_std_min"], group["coverage_95_pct"]], axis=-1),
                hovertemplate=(
                    "<b>%{x}</b> (%{data.name})<br>"
                    "<b>Mean σ:</b> %{y:.2f} min<br>"
                    "<b>Range [Min, Max]:</b> [%{customdata[0]:.2f}, %{customdata[1]:.2f}] min<br>"
                    "<b>Empirical Coverage (95% Interval):</b> %{customdata[2]:.1f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text="<b>Mean Predictive Uncertainty Across Test Bearings</b><br><span style='font-size:12px;color:gray;'>Bars represent mean σ; error bars indicate min–max spread within each run (CNN-LSTM Seed 0)</span>",
            x=0.02,
        ),
        xaxis=dict(title="Test Bearing", tickangle=-30, tickfont=dict(size=11)),
        yaxis=dict(title="Mean Predictive Uncertainty σ (minutes)", showgrid=True, gridcolor="#E2E8F0"),
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=85, b=60),
        height=420,
    )
    return fig


def plot_uncertainty_coverage_by_phase(phase_unc_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing empirical 95% coverage against nominal reference target across degradation phases."""
    from dashboard.data_loader import RUL_PHASES

    if phase_unc_df.empty or "coverage_95_pct" not in phase_unc_df.columns:
        return get_empty_figure("Phase coverage data not available")

    ordered_df = phase_unc_df.set_index("phase").reindex(RUL_PHASES).reset_index()

    x_labels = ordered_df["phase"].tolist()
    cov_vals = ordered_df["coverage_95_pct"].tolist()
    text_labels = [f"{v:.1f}%" if pd.notna(v) else "—" for v in cov_vals]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Empirical Coverage",
            x=x_labels,
            y=cov_vals,
            text=text_labels,
            textposition="auto",
            marker_color="#2B6CB0",
            hovertemplate="<b>Phase:</b> %{x}<br><b>Empirical Coverage (95% Interval):</b> %{y:.1f}%<extra></extra>",
        )
    )

    # Nominal 95% reference line
    fig.add_hline(
        y=95.0,
        line=dict(color="#EF4444", width=2.0, dash="dash"),
        annotation_text="Nominal Reference Target (95.0%)",
        annotation_position="top left",
        annotation_font=dict(color="#EF4444", size=11),
    )

    fig.update_layout(
        title=dict(
            text="<b>Empirical Coverage of 95% MC Dropout Interval vs. Nominal Reference Target</b><br><span style='font-size:12px;color:gray;'>Observed coverage shows poor empirical calibration across all phases against ground truth</span>",
            x=0.02,
        ),
        xaxis=dict(title="Degradation Lifecycle Phase", tickfont=dict(size=12)),
        yaxis=dict(title="Coverage Rate (%)", range=[0, 105], showgrid=True, gridcolor="#E2E8F0"),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=40, r=20, t=80, b=40),
        height=400,
    )
    return fig


# ==============================================================================
# Step 6: Computational Efficiency Charts
# ==============================================================================

def plot_model_parameters(eff_df: pd.DataFrame) -> go.Figure:
    """Generate side-by-side comparison of trainable parameter count and estimated FP32 weight size."""
    if eff_df.empty:
        return get_empty_figure("No efficiency data available")

    models = eff_df["model"].tolist()
    names = [MODEL_NAMES.get(m, m.upper()) for m in models]
    params = eff_df["parameter_count"].tolist()
    sizes_kb = eff_df["model_size_kb"].tolist()
    colors = [MODEL_COLORS.get(m, "#4B5563") for m in models]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "<b>Trainable Parameters (Count)</b>",
            "<b>Estimated FP32 Weight Size (KB)</b>",
        ],
        horizontal_spacing=0.12,
    )

    # 1. Parameter count bar chart
    param_texts = [f"{p:,}" for p in params]
    fig.add_trace(
        go.Bar(
            x=names,
            y=params,
            text=param_texts,
            textposition="auto",
            marker=dict(color=colors),
            hovertemplate="<b>%{x}</b><br>Parameters: %{y:,}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # 2. Model size KB bar chart
    size_texts = [f"{s:.1f} KB" for s in sizes_kb]
    fig.add_trace(
        go.Bar(
            x=names,
            y=sizes_kb,
            text=size_texts,
            textposition="auto",
            marker=dict(color=colors),
            hovertemplate="<b>%{x}</b><br>Estimated FP32 Size: %{y:.2f} KB<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text="<b>Model Complexity: Parameter Count and Estimated FP32 Storage</b><br><span style='font-size:12px;color:gray;'>All parameters are 100% trainable; GRU has lowest estimated FP32 storage (5,729 params, 22.4 KB); MLP is largest (87,681 params, 342.5 KB)</span>",
            x=0.02,
        ),
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=20, t=75, b=40),
    )
    fig.update_yaxes(title_text="Parameter Count", showgrid=True, gridcolor="#E2E8F0", row=1, col=1)
    fig.update_yaxes(title_text="Estimated FP32 Size [KB]", showgrid=True, gridcolor="#E2E8F0", row=1, col=2)
    return fig


def plot_training_duration_comparison(eff_df: pd.DataFrame) -> go.Figure:
    """Plot final benchmark training duration alongside LOBO-CV epoch selection duration.

    Strictly separates final benchmark training on the 6 learning bearings from
    the offline LOBO-CV cross-validation epoch search.
    """
    if eff_df.empty:
        return get_empty_figure("No training duration data available")

    models = eff_df["model"].tolist()
    names = [MODEL_NAMES.get(m, m.upper()) for m in models]
    train_means = eff_df["train_duration_mean_s"].tolist()
    train_stds = eff_df["train_duration_std_s"].tolist()
    lobo_times = eff_df["epoch_selection_duration_s"].tolist()
    colors = [MODEL_COLORS.get(m, "#4B5563") for m in models]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "<b>Final Benchmark Training [s] (Pinned Epochs)</b>",
            "<b>LOBO-CV Search Duration [s] (6 Folds, 15 Epochs)</b>",
        ],
        horizontal_spacing=0.12,
    )

    # 1. Final Training Duration (mean ± std across 3 seeds)
    train_texts = [f"{m:.2f} ± {s:.2f}s" for m, s in zip(train_means, train_stds)]
    fig.add_trace(
        go.Bar(
            x=names,
            y=train_means,
            error_y=dict(type="data", array=train_stds, visible=True),
            text=train_texts,
            textposition="auto",
            marker=dict(color=colors),
            hovertemplate="<b>%{x}</b><br>Final Train Duration: %{y:.2f} s<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # 2. LOBO-CV Search Duration (seconds)
    lobo_texts = [f"{t:.1f}s ({t/60.0:.1f}m)" for t in lobo_times]
    fig.add_trace(
        go.Bar(
            x=names,
            y=lobo_times,
            text=lobo_texts,
            textposition="auto",
            marker=dict(color=colors),
            hovertemplate="<b>%{x}</b><br>LOBO-CV Search: %{y:.1f} s (%{text})<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text="<b>Training Time: Final Benchmark Run vs. Offline LOBO-CV Epoch Search</b><br><span style='font-size:12px;color:gray;'>Final training takes &lt; 3 s for all models; LOBO-CV cross-validation took 1.8 to 11.1 minutes per architecture</span>",
            x=0.02,
        ),
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=20, t=75, b=40),
    )
    fig.update_yaxes(title_text="Duration [seconds]", showgrid=True, gridcolor="#E2E8F0", row=1, col=1)
    fig.update_yaxes(title_text="Duration [seconds]", showgrid=True, gridcolor="#E2E8F0", row=1, col=2)
    return fig


def plot_inference_latency_and_throughput(eff_df: pd.DataFrame) -> go.Figure:
    """Generate side-by-side comparison of amortized batched latency and derived throughput."""
    if eff_df.empty:
        return get_empty_figure("No inference efficiency data available")

    models = eff_df["model"].tolist()
    names = [MODEL_NAMES.get(m, m.upper()) for m in models]
    latencies_us = eff_df["inference_latency_us_mean"].tolist()
    throughputs = eff_df["throughput_windows_per_s"].tolist()
    colors = [MODEL_COLORS.get(m, "#4B5563") for m in models]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "<b>Amortized Batched Latency [µs / window] (↓ Faster)</b>",
            "<b>Derived Throughput [Windows / Second] (↑ Higher)</b>",
        ],
        horizontal_spacing=0.12,
    )

    # 1. Latency per window (µs)
    lat_texts = [f"{lat:.1f} µs" for lat in latencies_us]
    fig.add_trace(
        go.Bar(
            x=names,
            y=latencies_us,
            text=lat_texts,
            textposition="auto",
            marker=dict(color=colors),
            hovertemplate="<b>%{x}</b><br>Amortized Latency: %{y:.1f} µs (%{y/1000:.4f} ms)<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # 2. Throughput (windows/sec)
    tp_texts = [f"{tp/1000.0:.1f}k win/s" for tp in throughputs]
    fig.add_trace(
        go.Bar(
            x=names,
            y=throughputs,
            text=tp_texts,
            textposition="auto",
            marker=dict(color=colors),
            hovertemplate="<b>%{x}</b><br>Derived Throughput: %{y:,.0f} windows/s<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text="<b>Inference Efficiency: Amortized Batched Latency and Derived Throughput</b><br><span style='font-size:12px;color:gray;'>Plausible architectural hypothesis: MLP feedforward matrix multiplications benefit from BLAS vectorization across CPU cores, whereas recurrent models have sequential dependencies</span>",
            x=0.02,
        ),
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=20, t=75, b=40),
    )
    fig.update_yaxes(title_text="Amortized Latency [µs/window]", showgrid=True, gridcolor="#E2E8F0", row=1, col=1)
    fig.update_yaxes(title_text="Derived Throughput [windows/s]", showgrid=True, gridcolor="#E2E8F0", row=1, col=2)
    return fig


def plot_efficiency_performance_tradeoff(
    tradeoff_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    higher_x_better: bool = False,
    higher_y_better: bool = True,
) -> go.Figure:
    """Generate an interactive Pareto trade-off scatter plot with annotations and optimal direction."""
    if tradeoff_df.empty or x_col not in tradeoff_df.columns or y_col not in tradeoff_df.columns:
        return get_empty_figure(f"Data for trade-off ({x_col} vs {y_col}) not available")

    fig = go.Figure()

    for _, row in tradeoff_df.iterrows():
        m = row["model"]
        m_name = MODEL_NAMES.get(m, m.upper())
        color = MODEL_COLORS.get(m, "#4B5563")
        x_val = row[x_col]
        y_val = row[y_col]

        hover_lines = [
            f"<b>{m_name}</b>",
            f"{x_label}: {x_val:,.2f}" if isinstance(x_val, float) else f"{x_label}: {x_val:,}",
            f"{y_label}: {y_val:,.3f}" if isinstance(y_val, float) else f"{y_label}: {y_val:,}",
            f"Parameters: {int(row.get('parameter_count', 0)):,}",
            f"Estimated FP32 Size: {float(row.get('model_size_kb', 0)):.1f} KB",
            f"Amortized Latency: {float(row.get('inference_latency_us_mean', 0)):.1f} µs",
            f"PHM Accuracy: {float(row.get('phm_accuracy_mean', 0)):.3f}",
            f"Full MAE: {float(row.get('full_mae_min', 0)):.1f} min",
        ]

        fig.add_trace(
            go.Scatter(
                x=[x_val],
                y=[y_val],
                mode="markers+text",
                name=m_name,
                text=[m_name],
                textposition="top center",
                textfont=dict(size=12, color=color),
                marker=dict(size=16, color=color, line=dict(width=1.5, color="#1F2937")),
                hovertemplate="<br>".join(hover_lines) + "<extra></extra>",
            )
        )

    # Determine optimal direction guidance
    x_dir = "Higher" if higher_x_better else "Lower"
    y_dir = "Higher" if higher_y_better else "Lower"
    if not higher_x_better and higher_y_better:
        arrow_hint = "Optimal: ↖ Top-Left (Low X, High Y)"
    elif not higher_x_better and not higher_y_better:
        arrow_hint = "Optimal: ↙ Bottom-Left (Low X, Low Y)"
    elif higher_x_better and higher_y_better:
        arrow_hint = "Optimal: ↗ Top-Right (High X, High Y)"
    else:
        arrow_hint = "Optimal: ↘ Bottom-Right (High X, Low Y)"

    fig.add_annotation(
        text=f"<b>{arrow_hint}</b>",
        xref="paper",
        yref="paper",
        x=0.98,
        y=0.03,
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        font=dict(size=11, color="#4B5563"),
        bgcolor="#F3F4F6",
        bordercolor="#D1D5DB",
        borderwidth=1,
        borderpad=4,
    )

    fig.update_layout(
        title=dict(
            text=f"<b>Pareto Trade-Off: {x_label} vs. {y_label}</b><br><span style='font-size:12px;color:gray;'>Balancing computational cost ({x_dir} {x_label} preferred) against predictive performance ({y_dir} {y_label} preferred)</span>",
            x=0.02,
        ),
        xaxis=dict(title=x_label, showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title=y_label, showgrid=True, gridcolor="#E2E8F0"),
        template="plotly_white",
        height=450,
        showlegend=False,
        margin=dict(l=50, r=30, t=75, b=50),
    )
    return fig



