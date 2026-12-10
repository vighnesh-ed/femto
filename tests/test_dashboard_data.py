"""Unit tests for Dashboard Data Loading, Schema Validation, and PHM Scoring.

Verifies:
1. Exact PHM scoring convention and mathematical properties.
2. Loading and schema compliance for all 4 exported artifacts.
3. Safe copy preservation on cached datasets.
4. Correct interpretation of uncertainty bounds and degradation indicators.
"""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from dashboard.config import (
    ALL_TEST_BEARINGS,
    MODELS,
    PREDICTION_REQUIRED_COLUMNS,
    METADATA_REQUIRED_COLUMNS,
    SUMMARY_REQUIRED_COLUMNS,
)
from dashboard.data_loader import (
    compute_phm_accuracy,
    compute_phm_elements,
    compute_phm_score,
    get_cut_points,
    get_model_benchmark_table,
    load_metadata,
    load_predictions_1min,
    load_predictions_parquet,
    load_summary,
    validate_metadata_schema,
    validate_prediction_schema,
    validate_summary_schema,
)
from src.evaluate import phm_score


class TestPHMScoringConvention(unittest.TestCase):
    """Rigorous mathematical tests for the official IEEE PHM 2012 scoring convention."""

    def test_perfect_prediction_produces_one(self):
        """When actual == predicted, accuracy must be exactly 1.0."""
        actual = [100.0, 50.0, 10.0]
        predicted = [100.0, 50.0, 10.0]
        scores = compute_phm_elements(actual, predicted)
        for s in scores:
            self.assertAlmostEqual(s, 1.0, places=7)
        self.assertAlmostEqual(compute_phm_score(actual, predicted), 1.0, places=7)

    def test_early_predictions_between_zero_and_one(self):
        """Early predictions (predicted < actual) must yield scores strictly in (0, 1)."""
        actual = [100.0, 100.0, 100.0]
        predicted = [95.0, 80.0, 50.0]  # Er = +5, +20, +50
        scores = compute_phm_elements(actual, predicted)
        for s in scores:
            self.assertGreater(s, 0.0)
            self.assertLess(s, 1.0)

    def test_late_predictions_between_zero_and_one(self):
        """Late predictions (predicted > actual) must yield scores strictly in (0, 1)."""
        actual = [100.0, 100.0, 100.0]
        predicted = [105.0, 110.0, 120.0]  # Er = -5, -10, -20
        scores = compute_phm_elements(actual, predicted)
        for s in scores:
            self.assertGreater(s, 0.0)
            self.assertLess(s, 1.0)

    def test_increasing_late_overestimation_reduces_accuracy(self):
        """As late overestimation increases, accuracy must strictly decrease."""
        actual = 100.0
        p1, p2, p3 = 102.0, 105.0, 115.0  # Er = -2, -5, -15
        s1 = float(compute_phm_elements([actual], [p1])[0])
        s2 = float(compute_phm_elements([actual], [p2])[0])
        s3 = float(compute_phm_elements([actual], [p3])[0])

        self.assertGreater(s1, s2)
        self.assertGreater(s2, s3)
        # Check exact half-life: Er = -5 should produce 2^(-5/5) = 0.5
        self.assertAlmostEqual(s2, 0.5, places=7)

    def test_increasing_early_underestimation_reduces_accuracy(self):
        """As early underestimation increases, accuracy must strictly decrease."""
        actual = 100.0
        p1, p2, p3 = 90.0, 80.0, 60.0  # Er = +10, +20, +40
        s1 = float(compute_phm_elements([actual], [p1])[0])
        s2 = float(compute_phm_elements([actual], [p2])[0])
        s3 = float(compute_phm_elements([actual], [p3])[0])

        self.assertGreater(s1, s2)
        self.assertGreater(s2, s3)
        # Check exact half-life: Er = +20 should produce 2^(-20/20) = 0.5
        self.assertAlmostEqual(s2, 0.5, places=7)

    def test_all_calculated_scores_remain_within_zero_one_bounds(self):
        """Test scores over a wide continuum of predictions [0, 500] for actual=100."""
        actual = np.full(100, 100.0)
        preds = np.linspace(0.01, 500.0, 100)
        scores = compute_phm_elements(actual, preds)
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))

    def test_matches_reference_phm_score_implementation(self):
        """compute_phm_score must match src.evaluate.phm_score across arbitrary test vectors."""
        actual = [120.0, 85.0, 240.0, 30.0]
        pred = [110.0, 95.0, 220.0, 38.0]
        expected = phm_score(actual, pred)
        actual_val = compute_phm_score(actual, pred)
        self.assertAlmostEqual(actual_val, expected, places=7)


class TestDashboardDataLoading(unittest.TestCase):
    """Verifies that all four exported artifacts load correctly and satisfy schemas."""

    def test_load_predictions_1min(self):
        df = load_predictions_1min(copy=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 43095)
        for col in PREDICTION_REQUIRED_COLUMNS:
            self.assertIn(col, df.columns)
        self.assertEqual(set(df["model"].unique()), set(MODELS))
        self.assertEqual(set(df["bearing"].unique()), set(ALL_TEST_BEARINGS))

    def test_load_predictions_parquet(self):
        df = load_predictions_parquet(copy=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 255540)
        for col in PREDICTION_REQUIRED_COLUMNS:
            self.assertIn(col, df.columns)

    def test_load_metadata(self):
        df = load_metadata(copy=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 15)
        for col in METADATA_REQUIRED_COLUMNS:
            self.assertIn(col, df.columns)
        self.assertEqual(set(df["model"].unique()), set(MODELS))
        self.assertEqual(set(df["seed"].unique()), {0, 1, 2})

    def test_load_summary(self):
        df = load_summary(copy=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 5)
        for col in SUMMARY_REQUIRED_COLUMNS:
            self.assertIn(col, df.columns)
        self.assertEqual(set(df["model"].unique()), set(MODELS))

    def test_copy_guarantee_prevents_cache_mutation(self):
        df1 = load_predictions_1min(copy=True)
        orig_val = df1.iloc[0, 0]
        df1.iloc[0, 0] = "MODIFIED"
        df2 = load_predictions_1min(copy=True)
        self.assertEqual(df2.iloc[0, 0], orig_val)
        self.assertNotEqual(df2.iloc[0, 0], "MODIFIED")


class TestSchemaValidationAndDataSemantics(unittest.TestCase):
    """Verifies schema validation errors and checks key data semantics."""

    def test_validation_rejects_missing_column(self):
        bad_df = pd.DataFrame({"model": ["mlp"], "seed": [0]})
        with self.assertRaises(ValueError):
            validate_prediction_schema(bad_df)

    def test_validation_rejects_invalid_models(self):
        good_df = load_predictions_1min(copy=True).head(10).copy()
        good_df["model"] = "unsupported_model"
        with self.assertRaises(ValueError):
            validate_prediction_schema(good_df)

    def test_uncertainty_availability_semantic(self):
        """Uncertainty (rul_std_min) must be populated for cnn_lstm seed 0 ONLY."""
        df = load_predictions_1min(copy=True)
        cnn_lstm_s0 = df.loc[(df["model"] == "cnn_lstm") & (df["seed"] == 0)]
        self.assertFalse(cnn_lstm_s0["rul_std_min"].isna().any(),
                         "cnn_lstm seed 0 must have valid uncertainty standard deviations")

        other = df.loc[~((df["model"] == "cnn_lstm") & (df["seed"] == 0))]
        self.assertTrue(other["rul_std_min"].isna().all(),
                        "All models and seeds other than cnn_lstm seed 0 must have NaN uncertainty")

    def test_degrading_at_cut_semantic(self):
        """degrading_at_cut is a static boolean per bearing indicating status at cut."""
        df = load_predictions_1min(copy=True)
        # Check that within each bearing, degrading_at_cut is constant across all rows
        for b, g in df.groupby("bearing"):
            self.assertEqual(g["degrading_at_cut"].nunique(), 1,
                             f"degrading_at_cut must be constant per bearing, failed for {b}")

    def test_cut_points_count(self):
        """There must be exactly 11 cut points per model per seed (165 total)."""
        df = load_predictions_1min(copy=True)
        cuts = get_cut_points(df)
        self.assertEqual(len(cuts), 165)
        for (m, s), g in cuts.groupby(["model", "seed"]):
            self.assertEqual(len(g), 11)

    def test_get_model_benchmark_table(self):
        """Test benchmark aggregation table computation."""
        df = load_predictions_1min(copy=True)
        meta = load_metadata(copy=True)
        table = get_model_benchmark_table(df, meta)
        self.assertEqual(len(table), 5)
        self.assertIn("phm_accuracy_mean", table.columns)
        self.assertIn("full_mae_min", table.columns)
        self.assertIn("lobo_epochs", table.columns)
        self.assertIn("training_epochs", table.columns)

        # Verify CNN1D historical settings reflected in table
        cnn1d_row = table.loc[table["model"] == "cnn1d"].iloc[0]
        self.assertEqual(cnn1d_row["lobo_epochs"], 4)
        self.assertEqual(cnn1d_row["training_epochs"], 2)

    def test_get_curve_data_specific_seed(self):
        """get_curve_data for a specific seed returns sorted rows for that seed only."""
        from dashboard.data_loader import get_curve_data
        df = load_predictions_1min(copy=True)
        curve = get_curve_data(df, "Bearing1_3", ["mlp"], seed=0)
        self.assertFalse(curve.empty)
        self.assertTrue((curve["seed"] == 0).all())
        self.assertTrue(curve["elapsed_time_min"].is_monotonic_increasing)

    def test_get_curve_data_seed_mean(self):
        """get_curve_data for 'mean' aggregates predictions across seeds without modifying original data."""
        from dashboard.data_loader import get_curve_data
        df = load_predictions_1min(copy=True)
        curve_mean = get_curve_data(df, "Bearing1_3", ["mlp", "cnn1d"], seed="mean")
        self.assertFalse(curve_mean.empty)
        self.assertEqual(set(curve_mean["model"].unique()), {"mlp", "cnn1d"})
        self.assertTrue(curve_mean["elapsed_time_min"].is_monotonic_increasing)
        # Check that cut point is present and mean accuracy is valid
        cut = curve_mean[curve_mean["is_cut_point"]]
        self.assertEqual(len(cut), 2)  # 1 per model

    def test_get_bearing_slice_metrics(self):
        """get_bearing_slice_metrics returns accurate summary values for a bearing curve."""
        from dashboard.data_loader import get_bearing_slice_metrics, get_curve_data
        df = load_predictions_1min(copy=True)
        curve = get_curve_data(df, "Bearing1_3", ["mlp"], seed=0)
        metrics = get_bearing_slice_metrics(curve, "mlp")
        self.assertIn("mae_min", metrics)
        self.assertIn("rmse_min", metrics)
        self.assertIn("cut_true_rul", metrics)
        self.assertIn("cut_pred_rul", metrics)
        self.assertIn("cut_phm_accuracy", metrics)
        self.assertGreater(metrics["cut_phm_accuracy"], 0.0)
        self.assertLessEqual(metrics["cut_phm_accuracy"], 1.0)

    def test_cut_point_extraction_and_timestamp_consistency(self):
        """Verify cut-point timestamp and True RUL consistency across all 11 test bearings."""
        from dashboard.data_loader import get_bearing_slice_metrics, get_curve_data
        df = load_predictions_1min(copy=True)
        # Check all 11 bearings
        for b in ALL_TEST_BEARINGS:
            curve = get_curve_data(df, b, ["mlp"], seed=0)
            metrics = get_bearing_slice_metrics(curve, "mlp")
            self.assertIn("cut_time_min", metrics, f"Missing cut_time_min for {b}")
            self.assertIn("cut_true_rul", metrics, f"Missing cut_true_rul for {b}")
            self.assertIn("total_duration_min", metrics, f"Missing total_duration_min for {b}")

            # cut_time_min + cut_true_rul should equal the total run lifetime
            computed_total = metrics["cut_time_min"] + metrics["cut_true_rul"]
            self.assertAlmostEqual(
                computed_total,
                metrics["total_duration_min"],
                delta=0.5,
                msg=f"Sum of cut time and true RUL does not match total lifetime for {b}",
            )

    def test_actual_rul_trace_valid_non_empty_and_monotonic(self):
        """Verify that ground truth linear RUL trace is non-empty, contains no NaNs, and is monotonic."""
        from dashboard.data_loader import get_curve_data
        df = load_predictions_1min(copy=True)
        for b in ALL_TEST_BEARINGS:
            curve = get_curve_data(df, b, ["mlp", "1d-cnn"], seed="mean")
            ref_slice = (
                curve[["elapsed_time_min", "rul_true_min"]]
                .drop_duplicates(subset=["elapsed_time_min"])
                .sort_values("elapsed_time_min")
            )
            self.assertFalse(ref_slice.empty, f"Ground truth slice is empty for {b}")
            self.assertFalse(ref_slice["rul_true_min"].isna().any(), f"Found NaNs in rul_true_min for {b}")
            # Final point must reach 0.0 at failure
            self.assertAlmostEqual(ref_slice["rul_true_min"].iloc[-1], 0.0, delta=0.5)
            # Strictly monotonic non-increasing
            diffs = ref_slice["rul_true_min"].diff().dropna()
            self.assertTrue((diffs <= 0.0).all(), f"Actual RUL is not monotonically non-increasing for {b}")

    def test_resolution_cutpoint_consistency(self):
        """Verify that 1-min and Parquet datasets yield identical cut-point values."""
        from dashboard.data_loader import get_bearing_slice_metrics, get_curve_data
        df_1min = load_predictions_1min(copy=True)
        df_pq = load_predictions_parquet(copy=True)

        for b in ALL_TEST_BEARINGS:
            curve_1min = get_curve_data(df_1min, b, ["mlp"], seed=0)
            curve_pq = get_curve_data(df_pq, b, ["mlp"], seed=0)

            m_1min = get_bearing_slice_metrics(curve_1min, "mlp")
            m_pq = get_bearing_slice_metrics(curve_pq, "mlp")

            self.assertAlmostEqual(m_1min["cut_time_min"], m_pq["cut_time_min"], places=3)
            self.assertAlmostEqual(m_1min["cut_true_rul"], m_pq["cut_true_rul"], places=3)

    def test_chart_dual_layer_ground_truth_trace(self):
        """Verify that plot_rul_curve builds both casing and dashed lines for Actual Linear RUL."""
        from dashboard.components.charts import plot_rul_curve
        from dashboard.data_loader import get_curve_data
        df = load_predictions_1min(copy=True)
        curve = get_curve_data(df, "Bearing1_3", ["mlp"], seed=0)
        fig = plot_rul_curve(curve, "Bearing1_3", ["mlp"], "Seed 0")

        trace_names = [t.name for t in fig.data]
        self.assertIn("Actual Linear RUL (casing)", trace_names)
        self.assertIn("Actual Linear RUL", trace_names)

        # Check that actual linear RUL trace has non-empty valid coordinates
        casing_trace = next(t for t in fig.data if t.name == "Actual Linear RUL (casing)")
        main_trace = next(t for t in fig.data if t.name == "Actual Linear RUL")
        self.assertGreater(len(casing_trace.x), 50)
        self.assertGreater(len(main_trace.x), 50)
        self.assertEqual(len(casing_trace.x), len(main_trace.x))



class TestDashboardStreamlitPages(unittest.TestCase):
    """End-to-end integration tests using Streamlit's official AppTest framework."""

    def test_main_app_renders_without_exceptions(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("dashboard/app.py", default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"App execution failed with: {at.exception}")

    def test_overview_page_renders_without_exceptions(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("dashboard/pages/1_overview.py", default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Overview page failed with: {at.exception}")

    def test_curve_explorer_page_renders_without_exceptions(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("dashboard/pages/2_curve_explorer.py", default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Curve explorer failed with: {at.exception}")

    def test_bearing_analysis_page_renders_without_exceptions(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("dashboard/pages/3_bearing_analysis.py", default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Bearing analysis page failed with: {at.exception}")


class TestBearingAnalysisMetrics(unittest.TestCase):
    """Verifies calculations and aggregation logic for Step 3 Bearing Analysis."""

    def test_compute_bearing_model_metrics_shape_and_aggregation(self):
        from dashboard.data_loader import compute_bearing_model_metrics
        df = load_predictions_1min(copy=True)
        metrics_df = compute_bearing_model_metrics(df)

        self.assertEqual(len(metrics_df), 55)  # 5 models * 11 bearings
        expected_cols = [
            "model", "bearing", "condition", "mae_mean", "mae_std",
            "rmse_mean", "rmse_std", "phm_acc_mean", "phm_acc_std",
            "cut_act_mean", "cut_pred_mean", "cut_error_mean",
        ]
        for col in expected_cols:
            self.assertIn(col, metrics_df.columns)

        # No NaNs in core mean metrics
        self.assertFalse(metrics_df["mae_mean"].isna().any())
        self.assertFalse(metrics_df["rmse_mean"].isna().any())
        self.assertFalse(metrics_df["phm_acc_mean"].isna().any())

        # Operating condition mappings count
        c1 = metrics_df[metrics_df["condition"].str.contains("Condition 1")]
        c2 = metrics_df[metrics_df["condition"].str.contains("Condition 2")]
        c3 = metrics_df[metrics_df["condition"].str.contains("Condition 3")]
        self.assertEqual(len(c1), 25)  # 5 models * 5 bearings
        self.assertEqual(len(c2), 25)  # 5 models * 5 bearings
        self.assertEqual(len(c3), 5)   # 5 models * 1 bearing

    def test_compute_condition_summary(self):
        from dashboard.data_loader import (
            compute_bearing_model_metrics,
            compute_condition_summary,
        )
        df = load_predictions_1min(copy=True)
        b_metrics = compute_bearing_model_metrics(df)
        cond_df = compute_condition_summary(b_metrics)

        self.assertEqual(len(cond_df), 15)  # 5 models * 3 conditions
        for col in ["model", "condition", "mae_mean", "phm_mean", "bearing_count"]:
            self.assertIn(col, cond_df.columns)

        # Condition 3 must have bearing_count == 1
        c3_rows = cond_df[cond_df["condition"].str.contains("Condition 3")]
        for _, r in c3_rows.iterrows():
            self.assertEqual(r["bearing_count"], 1)

    def test_compute_best_model_per_bearing_and_ties(self):
        from dashboard.data_loader import (
            compute_bearing_model_metrics,
            compute_best_model_per_bearing,
        )
        df = load_predictions_1min(copy=True)
        b_metrics = compute_bearing_model_metrics(df)
        best_df = compute_best_model_per_bearing(b_metrics)

        self.assertEqual(len(best_df), 11)  # 11 test bearings
        self.assertIn("Best MAE Model", best_df.columns)
        self.assertIn("Best PHM Model", best_df.columns)

        # Bearing2_4: 1D-CNN achieves ~3.33e-5 while others are 0.0 -> must be uniquely 1D-CNN (no false tie)
        b24 = best_df[best_df["Bearing"] == "Bearing2_4"].iloc[0]
        self.assertEqual(b24["Best PHM Model"], "1D-CNN")

        # Bearing2_7: All 5 models score exactly 0.0 -> genuine 5-way tie
        b27 = best_df[best_df["Bearing"] == "Bearing2_7"].iloc[0]
        self.assertEqual(len(b27["Best PHM Model"].split(",")), 5)

    def test_compute_difficult_bearings_ranking(self):
        from dashboard.data_loader import (
            compute_bearing_model_metrics,
            compute_difficult_bearings,
        )
        df = load_predictions_1min(copy=True)
        b_metrics = compute_bearing_model_metrics(df)
        diff_df = compute_difficult_bearings(b_metrics)

        self.assertEqual(len(diff_df), 11)
        self.assertIn("Mean MAE Across Models [min]", diff_df.columns)
        self.assertIn("Mean PHM Across Models", diff_df.columns)
        self.assertIn("Models with MAE > Median", diff_df.columns)
        self.assertIn("Models with PHM < Median", diff_df.columns)

        # Check descending order by MAE
        maes = diff_df["Mean MAE Across Models [min]"].tolist()
        self.assertTrue(all(maes[i] >= maes[i + 1] for i in range(len(maes) - 1)))

    def test_missing_values_handled_gracefully(self):
        from dashboard.data_loader import compute_bearing_model_metrics
        # Subset with 1 bearing only
        df = load_predictions_1min(copy=True)
        df_sub = df[df["bearing"] == "Bearing1_3"].copy()
        metrics_sub = compute_bearing_model_metrics(df_sub)
        self.assertEqual(len(metrics_sub), 5)  # 5 models * 1 bearing


class TestStep4ErrorDiagnostics(unittest.TestCase):
    """Unit tests for Step 4 Error Diagnostics calculations and components."""

    def test_error_sign_convention(self):
        """Verify e = pred - true convention: positive = late, negative = early."""
        pred = 45.0
        true = 40.0
        err = pred - true
        self.assertGreater(err, 0.0)  # Late overprediction

        pred_early = 35.0
        err_early = pred_early - true
        self.assertLess(err_early, 0.0)  # Early underprediction

    def test_compute_early_late_summary(self):
        """Verify model early vs late percentages, bias, MAE, and std across seeds."""
        from dashboard.data_loader import compute_early_late_summary, load_predictions_1min

        df = load_predictions_1min(copy=True)
        el_df = compute_early_late_summary(df)

        self.assertEqual(len(el_df), 5)  # 5 models
        for col in [
            "model", "model_name", "late_pct_mean", "late_pct_std",
            "early_pct_mean", "early_pct_std", "bias_mean", "bias_std",
            "mae_mean", "mae_std", "error_std_mean", "total_windows",
        ]:
            self.assertIn(col, el_df.columns)

        # Sum of late% + early% should be >= 99.8% (almost all non-zero)
        for _, r in el_df.iterrows():
            total_share = r["late_pct_mean"] + r["early_pct_mean"]
            self.assertAlmostEqual(total_share, 100.0, delta=0.5)
            self.assertGreater(r["mae_mean"], 0.0)
            self.assertGreater(r["error_std_mean"], 0.0)

        # 1D-CNN has lowest late percentage (~11.5%)
        cnn1d_late = el_df[el_df["model"] == "cnn1d"]["late_pct_mean"].iloc[0]
        self.assertAlmostEqual(cnn1d_late, 11.5, delta=1.0)

    def test_compute_error_phase_summary(self):
        """Verify degradation phase grouping, sample counts, and error dynamics."""
        from dashboard.data_loader import RUL_PHASES, compute_error_phase_summary, load_predictions_1min

        df = load_predictions_1min(copy=True)
        p_df = compute_error_phase_summary(df)

        # 4 phases * 5 models = 20 rows
        self.assertEqual(len(p_df), 20)

        # Phase > 60 min must have 6,657 windows per model (total across 3 seeds)
        gt60 = p_df[p_df["phase"] == "> 60 min"]
        for _, r in gt60.iterrows():
            self.assertEqual(r["total_windows"], 6657)
            # Healthy phase MAE should be around ~150-165 min due to piecewise cap
            self.assertGreater(r["mae_mean"], 140.0)
            self.assertLess(r["bias_mean"], -140.0)

        # Phase 30-60 min MAE drops significantly
        p30_60 = p_df[p_df["phase"] == "30–60 min"]
        for _, r in p30_60.iterrows():
            self.assertLess(r["mae_mean"], 25.0)

    def test_empty_phase_handling(self):
        """Verify that empty phase subsets are handled safely without crashing."""
        from dashboard.data_loader import compute_error_phase_summary

        # Create dummy df containing only > 60 min
        dummy_df = pd.DataFrame({
            "model": ["mlp"] * 3,
            "seed": [0, 1, 2],
            "bearing": ["Bearing1_3"] * 3,
            "condition": ["Condition 1"] * 3,
            "snapshot_idx": [0, 0, 0],
            "elapsed_time_min": [10.0, 10.0, 10.0],
            "rul_true_min": [100.0, 100.0, 100.0],
            "rul_pred_min": [60.0, 60.0, 60.0],
            "is_cut_point": [False, False, False],
        })
        p_df = compute_error_phase_summary(dummy_df)
        self.assertEqual(len(p_df), 20)  # Still returns 4 phases * 5 models

        # Phases other than > 60 min should have total_windows == 0 and NaN metrics
        empty_phase = p_df[(p_df["phase"] == "0–10 min") & (p_df["model"] == "mlp")].iloc[0]
        self.assertEqual(empty_phase["total_windows"], 0)
        self.assertTrue(np.isnan(empty_phase["mae_mean"]))

    def test_heatmap_hover_matrix_format(self):
        """Verify plot_bearing_heatmap hover formatting displays 'MAE: ... ± ... min'."""
        from dashboard.components.charts import plot_bearing_heatmap
        from dashboard.data_loader import compute_bearing_model_metrics, load_predictions_1min

        df = load_predictions_1min(copy=True)
        bm = compute_bearing_model_metrics(df)

        fig_mae = plot_bearing_heatmap(
            bearing_metrics_df=bm,
            metric_col="mae_mean",
            title="Bearing-Wise MAE",
            cbar_title="MAE [min]",
            std_col="mae_std",
        )
        # Check hovertext array
        heatmap_data = fig_mae.data[0]
        hover_matrix = heatmap_data.hovertext
        self.assertIsNotNone(hover_matrix)
        self.assertEqual(len(hover_matrix), 5)  # 5 models
        self.assertEqual(len(hover_matrix[0]), 11)  # 11 bearings

        # Check sample string contains 'MAE: ' and ' min'
        sample_cell = hover_matrix[0][0]
        self.assertIn("MAE:", sample_cell)
        self.assertIn("min", sample_cell)
        self.assertIn("±", sample_cell)

    def test_apptest_error_diagnostics_page(self):
        """Test headless Streamlit execution of 4_error_diagnostics.py via AppTest."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("dashboard/pages/4_error_diagnostics.py", default_timeout=30)
        at.run()
        self.assertFalse(at.exception)


class TestStep5UncertaintyReliability(unittest.TestCase):
    """Unit tests for Step 5 Uncertainty Quantification and Reliability Analysis."""

    def test_exact_gaussian_interval_multipliers(self):
        """Verify that exact standard Gaussian multipliers (68%: 1.0, 95%: 1.96, 99%: 2.576) are used."""
        from dashboard.data_loader import (
            GAUSSIAN_INTERVAL_MULTIPLIERS,
            get_uncertainty_predictions,
            load_predictions_1min,
        )

        self.assertEqual(GAUSSIAN_INTERVAL_MULTIPLIERS["68%"], 1.0)
        self.assertEqual(GAUSSIAN_INTERVAL_MULTIPLIERS["95%"], 1.96)
        self.assertEqual(GAUSSIAN_INTERVAL_MULTIPLIERS["99%"], 2.576)

        df = load_predictions_1min(copy=True)
        unc_df = get_uncertainty_predictions(df)

        pred = unc_df["rul_pred_min"]
        std = unc_df["rul_std_min"]

        # Check exact multiplier math on dataframe bounds
        np.testing.assert_allclose(unc_df["ci_1sigma_upper"], pred + 1.0 * std, rtol=1e-6)
        np.testing.assert_allclose(unc_df["ci_95_upper"], pred + 1.96 * std, rtol=1e-6)
        np.testing.assert_allclose(unc_df["ci_99_upper"], pred + 2.576 * std, rtol=1e-6)

        np.testing.assert_allclose(unc_df["ci_1sigma_lower"], np.maximum(0.0, pred - 1.0 * std), rtol=1e-6)
        np.testing.assert_allclose(unc_df["ci_95_lower"], np.maximum(0.0, pred - 1.96 * std), rtol=1e-6)
        np.testing.assert_allclose(unc_df["ci_99_lower"], np.maximum(0.0, pred - 2.576 * std), rtol=1e-6)

    def test_resolution_uncertainty_row_counts(self):
        """Verify verified non-null uncertainty counts at both 1-minute and 10-second resolutions."""
        from dashboard.data_loader import load_predictions_1min, load_predictions_parquet

        # 1-minute resolution (CSV)
        df_1min = load_predictions_1min(copy=True)
        self.assertEqual(len(df_1min), 43095)
        cl_1min = df_1min[df_1min["model"] == "cnn_lstm"]
        self.assertEqual(int(cl_1min[cl_1min["seed"] == 0]["rul_std_min"].count()), 2873)
        self.assertEqual(int(cl_1min[cl_1min["seed"] == 1]["rul_std_min"].count()), 0)
        self.assertEqual(int(cl_1min[cl_1min["seed"] == 2]["rul_std_min"].count()), 0)

        # 10-second resolution (Parquet)
        df_parquet = load_predictions_parquet(copy=True)
        self.assertEqual(len(df_parquet), 255540)
        cl_parquet = df_parquet[df_parquet["model"] == "cnn_lstm"]
        self.assertEqual(int(cl_parquet[cl_parquet["seed"] == 0]["rul_std_min"].count()), 17036)
        self.assertEqual(int(cl_parquet[cl_parquet["seed"] == 1]["rul_std_min"].count()), 0)
        self.assertEqual(int(cl_parquet[cl_parquet["seed"] == 2]["rul_std_min"].count()), 0)

    def test_uncertainty_availability_audit(self):
        """Verify that strictly CNN-LSTM Seed 0 has uncertainty, and all other 14 runs are identified as unavailable."""
        from dashboard.data_loader import compute_uncertainty_availability_matrix, load_predictions_1min

        df = load_predictions_1min(copy=True)
        avail = compute_uncertainty_availability_matrix(df)

        self.assertEqual(len(avail), 15)  # 5 models * 3 seeds

        # Filter available runs
        available_runs = avail[avail["has_uncertainty"]]
        self.assertEqual(len(available_runs), 1)

        valid_run = available_runs.iloc[0]
        self.assertEqual(valid_run["model"], "cnn_lstm")
        self.assertEqual(valid_run["seed"], 0)
        self.assertEqual(valid_run["valid_uncertainty_windows"], 2873)

        # All other 14 runs must be unavailable with 0 valid windows
        unavailable_runs = avail[~avail["has_uncertainty"]]
        self.assertEqual(len(unavailable_runs), 14)
        for _, r in unavailable_runs.iterrows():
            self.assertEqual(r["valid_uncertainty_windows"], 0)
            self.assertIn("Unavailable", r["status"])

    def test_no_missing_uncertainty_converted_to_zero(self):
        """Verify that missing uncertainty values are strictly preserved as NaN and never imputed with 0.0."""
        from dashboard.data_loader import get_uncertainty_predictions, load_predictions_1min

        df = load_predictions_1min(copy=True)

        # For models other than cnn_lstm seed 0, rul_std_min must be NaN, NOT 0.0
        other_runs = df[~((df["model"] == "cnn_lstm") & (df["seed"] == 0))]
        self.assertTrue(other_runs["rul_std_min"].isna().all())
        self.assertFalse((other_runs["rul_std_min"] == 0.0).any())

        # get_uncertainty_predictions must strictly return valid rows (2873) without fabricating zero-uncertainty rows
        unc_df = get_uncertainty_predictions(df)
        self.assertEqual(len(unc_df), 2873)
        self.assertTrue(unc_df["rul_std_min"].notna().all())
        # All uncertainty estimates must be strictly positive (no zero-uncertainty points)
        self.assertTrue((unc_df["rul_std_min"] > 0).all())

    def test_empirical_coverage_poor_calibration(self):
        """Verify empirical coverage reflects severe miscalibration (<50%) across all lifecycle stages."""
        from dashboard.data_loader import (
            compute_bearing_uncertainty_summary,
            compute_phase_uncertainty_summary,
            load_predictions_1min,
        )

        df = load_predictions_1min(copy=True)
        b_summary = compute_bearing_uncertainty_summary(df)
        p_summary = compute_phase_uncertainty_summary(df)

        pooled = b_summary[b_summary["bearing"] == "All Bearings (Pooled)"].iloc[0]
        self.assertLess(pooled["coverage_95_pct"], 15.0)  # ~7.7%
        self.assertLess(pooled["coverage_last25_pct"], 35.0)  # ~21.9%

        # Healthy phase coverage (<10%)
        cov_gt60 = p_summary[p_summary["phase"] == "> 60 min"]["coverage_95_pct"].iloc[0]
        self.assertLess(cov_gt60, 10.0)  # ~3.4%

        # Transition phase coverage is higher but still far below 95%
        cov_30_60 = p_summary[p_summary["phase"] == "30–60 min"]["coverage_95_pct"].iloc[0]
        self.assertGreater(cov_30_60, cov_gt60)
        self.assertLess(cov_30_60, 50.0)  # ~33.6%

    def test_uncertainty_bounds_and_indicators(self):
        """Verify symmetric uncertainty interval bounds and boolean coverage indicators."""
        from dashboard.data_loader import get_uncertainty_predictions, load_predictions_1min

        df = load_predictions_1min(copy=True)
        unc_df = get_uncertainty_predictions(df)

        # Lower bounds must be non-negative (RUL cannot be negative)
        self.assertTrue((unc_df["ci_1sigma_lower"] >= 0.0).all())
        self.assertTrue((unc_df["ci_95_lower"] >= 0.0).all())
        self.assertTrue((unc_df["ci_99_lower"] >= 0.0).all())

        # Interval ordering: lower <= pred <= upper
        self.assertTrue((unc_df["ci_95_lower"] <= unc_df["rul_pred_min"] + 1e-6).all())
        self.assertTrue((unc_df["rul_pred_min"] <= unc_df["ci_95_upper"] + 1e-6).all())

        # Check coverage boolean flags
        for cov_col in ["covered_1sigma", "covered_95", "covered_99"]:
            self.assertIn(cov_col, unc_df.columns)
            self.assertEqual(unc_df[cov_col].dtype, bool)

    def test_bearing_uncertainty_summary(self):
        """Verify bearing-wise uncertainty metrics and coverage computation."""
        from dashboard.data_loader import compute_bearing_uncertainty_summary, load_predictions_1min

        df = load_predictions_1min(copy=True)
        b_summary = compute_bearing_uncertainty_summary(df)

        # 11 test bearings + 1 pooled row = 12 rows
        self.assertEqual(len(b_summary), 12)

        pooled_row = b_summary[b_summary["bearing"] == "All Bearings (Pooled)"].iloc[0]
        self.assertEqual(pooled_row["window_count"], 2873)
        self.assertAlmostEqual(pooled_row["mean_std_min"], 5.12, delta=0.1)

        # Last 25% of life coverage must be significantly higher than overall coverage
        self.assertGreater(pooled_row["coverage_last25_pct"], pooled_row["coverage_95_pct"])

    def test_apptest_uncertainty_reliability_page(self):
        """Test headless Streamlit execution of 5_uncertainty_reliability.py via AppTest."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("dashboard/pages/5_uncertainty_reliability.py", default_timeout=30)
        at.run()
        self.assertFalse(at.exception)


class TestStep6ComputationalEfficiency(unittest.TestCase):
    """Unit tests for Step 6 Computational Efficiency data loading, metrics, and page rendering."""

    @classmethod
    def setUpClass(cls):
        from dashboard.data_loader import (
            compute_efficiency_summary,
            compute_efficiency_tradeoffs,
            load_metadata,
            load_predictions_1min,
            load_summary,
        )

        cls.meta_df = load_metadata(copy=True)
        cls.summary_df = load_summary(copy=True)
        cls.preds_df = load_predictions_1min(copy=True)
        cls.eff_df = compute_efficiency_summary(cls.meta_df, cls.summary_df)
        cls.tradeoff_df = compute_efficiency_tradeoffs(cls.preds_df, cls.summary_df, cls.meta_df)

    def test_efficiency_summary_schema_and_ordering(self):
        """Verify schema, row count, and official MODELS ordering for efficiency summary."""
        from dashboard.config import MODELS

        self.assertEqual(len(self.eff_df), 5)
        self.assertEqual(self.eff_df["model"].tolist(), MODELS)

        required_cols = [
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
            "inference_duration_mean_s",
            "inference_duration_std_s",
            "inference_latency_ms_mean",
            "inference_latency_us_mean",
            "throughput_windows_per_s",
            "runs",
        ]
        for col in required_cols:
            self.assertIn(col, self.eff_df.columns, f"Missing required column: {col}")

    def test_complexity_metrics(self):
        """Verify parameter counts, model sizes, and 100% trainable ratio."""
        eff = self.eff_df.set_index("model")

        # GRU is the smallest model
        self.assertEqual(eff.loc["gru", "parameter_count"], 5729)
        self.assertAlmostEqual(eff.loc["gru", "model_size_kb"], 22.38, delta=0.1)
        self.assertAlmostEqual(eff.loc["gru", "relative_size_vs_smallest"], 1.0, delta=1e-3)

        # MLP is the largest model
        self.assertEqual(eff.loc["mlp", "parameter_count"], 87681)
        self.assertAlmostEqual(eff.loc["mlp", "model_size_kb"], 342.50, delta=0.1)
        self.assertAlmostEqual(eff.loc["mlp", "relative_size_vs_smallest"], 15.30, delta=0.1)

        # 100% of parameters are trainable across all architectures
        for m in self.eff_df["model"]:
            self.assertEqual(eff.loc[m, "trainable_parameter_count"], eff.loc[m, "parameter_count"])
            self.assertGreater(eff.loc[m, "model_size_mb"], 0.0)

    def test_training_duration_strict_separation(self):
        """Verify strict separation of final benchmark training vs. offline LOBO-CV search."""
        eff = self.eff_df.set_index("model")

        # Final training is under 3.5 seconds across all models
        for m in self.eff_df["model"]:
            train_s = eff.loc[m, "train_duration_mean_s"]
            self.assertGreater(train_s, 0.0)
            self.assertLess(train_s, 3.5)

        # LOBO-CV search took > 100 seconds across all models
        for m in self.eff_df["model"]:
            lobo_s = eff.loc[m, "epoch_selection_duration_s"]
            self.assertGreater(lobo_s, 100.0)

        # CNN-LSTM had longest LOBO-CV search (~664 s); MLP had shortest (~109.7 s)
        self.assertAlmostEqual(eff.loc["cnn_lstm", "epoch_selection_duration_s"], 664.0, delta=1.0)
        self.assertAlmostEqual(eff.loc["mlp", "epoch_selection_duration_s"], 109.74, delta=1.0)

        # Final training and LOBO-CV duration must be completely different values
        for m in self.eff_df["model"]:
            self.assertNotEqual(
                eff.loc[m, "train_duration_mean_s"],
                eff.loc[m, "epoch_selection_duration_s"],
            )

    def test_inference_latency_and_throughput(self):
        """Verify per-window latency, throughput, and complexity vs. latency inversion."""
        eff = self.eff_df.set_index("model")

        # MLP has lowest latency and highest throughput
        self.assertAlmostEqual(eff.loc["mlp", "inference_latency_us_mean"], 7.8, delta=0.1)
        self.assertGreater(eff.loc["mlp", "throughput_windows_per_s"], 120000.0)

        # GRU has highest latency
        self.assertAlmostEqual(eff.loc["gru", "inference_latency_us_mean"], 41.9, delta=0.1)
        self.assertLess(eff.loc["gru", "throughput_windows_per_s"], 25000.0)

        # Latency vs. Complexity Inversion: MLP is faster than GRU despite being 15x larger
        self.assertLess(eff.loc["mlp", "inference_latency_us_mean"], eff.loc["gru", "inference_latency_us_mean"])
        self.assertGreater(eff.loc["mlp", "parameter_count"], eff.loc["gru", "parameter_count"])

        # Throughput derivation: throughput == 1000.0 / latency_ms_mean
        for m in self.eff_df["model"]:
            expected_tp = 1000.0 / eff.loc[m, "inference_latency_ms_mean"]
            self.assertAlmostEqual(eff.loc[m, "throughput_windows_per_s"], expected_tp, delta=1.0)

    def test_tradeoff_summary_merging(self):
        """Verify Pareto trade-off dataset merging without column collisions."""
        self.assertEqual(len(self.tradeoff_df), 5)
        required_tradeoff_cols = [
            "model",
            "model_name",
            "phm_accuracy_mean",
            "full_mae_min",
            "cut_mae_min",
            "late_share_pct",
            "parameter_count",
            "model_size_kb",
            "train_duration_mean_s",
            "inference_latency_us_mean",
            "throughput_windows_per_s",
        ]
        for c in required_tradeoff_cols:
            self.assertIn(c, self.tradeoff_df.columns, f"Trade-off missing column {c}")

        # 1D-CNN is top on PHM accuracy and lowest late share
        trades = self.tradeoff_df.set_index("model")
        self.assertAlmostEqual(trades.loc["cnn1d", "phm_accuracy_mean"], 0.188, delta=0.01)
        self.assertAlmostEqual(trades.loc["cnn1d", "late_share_pct"], 11.5, delta=0.5)

    def test_chart_generators_step6(self):
        """Verify Plotly figure generators for Step 6."""
        import plotly.graph_objects as go
        from dashboard.components.charts import (
            plot_efficiency_performance_tradeoff,
            plot_inference_latency_and_throughput,
            plot_model_parameters,
            plot_training_duration_comparison,
        )

        fig_params = plot_model_parameters(self.eff_df)
        self.assertIsInstance(fig_params, go.Figure)

        fig_train = plot_training_duration_comparison(self.eff_df)
        self.assertIsInstance(fig_train, go.Figure)

        fig_infer = plot_inference_latency_and_throughput(self.eff_df)
        self.assertIsInstance(fig_infer, go.Figure)

        fig_trade = plot_efficiency_performance_tradeoff(
            self.tradeoff_df,
            x_col="model_size_kb",
            y_col="full_mae_min",
            x_label="Model Size [KB]",
            y_label="Full MAE [min]",
            higher_x_better=False,
            higher_y_better=False,
        )
        self.assertIsInstance(fig_trade, go.Figure)

        # Empty data handling
        import pandas as pd
        empty_fig = plot_model_parameters(pd.DataFrame())
        self.assertIsInstance(empty_fig, go.Figure)

    def test_apptest_computational_efficiency_page(self):
        """Test headless Streamlit execution of 6_computational_efficiency.py via AppTest."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("dashboard/pages/6_computational_efficiency.py", default_timeout=30)
        at.run()
        self.assertFalse(at.exception)


class TestStep7ReproducibilityMethodology(unittest.TestCase):
    """Unit tests for Step 7: Reproducibility & Methodology page and audit data."""

    def test_compute_benchmark_parity_table(self):
        """Verify historical vs exported benchmark parity computation."""
        from dashboard.data_loader import compute_benchmark_parity_table

        parity_df = compute_benchmark_parity_table()
        self.assertEqual(len(parity_df), 5)

        required_cols = [
            "model",
            "model_name",
            "hist_phm_score",
            "exported_phm_score",
            "phm_diff",
            "hist_full_mae",
            "exported_full_mae",
            "mae_diff",
            "status",
        ]
        for col in required_cols:
            self.assertIn(col, parity_df.columns, f"Missing column {col} in parity table")

        pdf = parity_df.set_index("model")

        # MLP, LSTM, GRU, CNN-LSTM match within rounding tolerance (diff < 0.001)
        for m in ["mlp", "lstm", "gru", "cnn_lstm"]:
            self.assertLess(abs(pdf.loc[m, "phm_diff"]), 0.001)
            self.assertLess(abs(pdf.loc[m, "mae_diff"]), 0.01)
            self.assertIn("Within Tolerance", pdf.loc[m, "status"])

        # 1D-CNN has documented minor parity difference (+0.0083 PHM, -0.034 min MAE)
        self.assertAlmostEqual(pdf.loc["cnn1d", "phm_diff"], 0.0083, delta=0.001)
        self.assertAlmostEqual(pdf.loc["cnn1d", "mae_diff"], -0.034, delta=0.01)
        self.assertIn("Documented Divergence", pdf.loc["cnn1d", "status"])

    def test_render_parity_table(self):
        """Verify render_parity_table handles standard and empty data without exceptions."""
        import pandas as pd
        from dashboard.components.tables import render_parity_table
        from dashboard.data_loader import compute_benchmark_parity_table

        parity_df = compute_benchmark_parity_table()
        # Should execute cleanly without error
        render_parity_table(parity_df)
        render_parity_table(pd.DataFrame())

    def test_reproducibility_artifact_counts(self):
        """Verify exact row counts of exported benchmark artifacts."""
        from dashboard.data_loader import (
            load_benchmark_metadata,
            load_benchmark_summary,
            load_predictions_1min,
            load_predictions_parquet,
        )

        df_parquet = load_predictions_parquet()
        self.assertEqual(len(df_parquet), 255540, "Parquet must have exactly 255,540 rows")

        df_1min = load_predictions_1min()
        self.assertEqual(len(df_1min), 43095, "1-min CSV must have exactly 43,095 rows")

        meta_df = load_benchmark_metadata()
        self.assertEqual(len(meta_df), 15, "Metadata must have 15 rows (5 models x 3 seeds)")

        sum_df = load_benchmark_summary()
        self.assertEqual(len(sum_df), 5, "Summary must have 5 rows (5 models)")

    def test_phm_score_and_sign_convention(self):
        """Verify exact PHM 2012 score definition, asymmetry, and sign conventions."""
        import math

        # Definition: Er_i = 100 * (y_true - y_pred) / y_true
        # If Er_i <= 0 (late prediction: y_pred >= y_true): A_i = 2^(Er_i / 5)
        # If Er_i > 0 (early prediction: y_pred < y_true): A_i = 2^(-Er_i / 20)
        y_true = 50.0

        # Late prediction (+10% error): y_pred = 55.0 => Er = 100 * (50 - 55) / 50 = -10%
        y_pred_late = 55.0
        er_late = 100.0 * (y_true - y_pred_late) / y_true
        self.assertEqual(er_late, -10.0)
        a_late = math.pow(2.0, er_late / 5.0)  # 2^(-2) = 0.25
        self.assertEqual(a_late, 0.25)
        penalty_late = 1.0 - a_late
        self.assertEqual(penalty_late, 0.75)

        # Early prediction (-10% error): y_pred = 45.0 => Er = 100 * (50 - 45) / 50 = +10%
        y_pred_early = 45.0
        er_early = 100.0 * (y_true - y_pred_early) / y_true
        self.assertEqual(er_early, 10.0)
        a_early = math.pow(2.0, -er_early / 20.0)  # 2^(-0.5) = 1/sqrt(2) approx 0.7071
        self.assertAlmostEqual(a_early, 0.70710678, places=5)
        penalty_early = 1.0 - a_early
        self.assertAlmostEqual(penalty_early, 0.29289322, places=5)

        # Asymmetric property check: late penalty > early penalty for equal magnitude
        self.assertGreater(penalty_late, penalty_early)

        # Signed error convention: e = y_pred - y_true
        e_late = y_pred_late - y_true
        self.assertGreater(e_late, 0.0)  # positive = late
        e_early = y_pred_early - y_true
        self.assertLess(e_early, 0.0)  # negative = early

    def test_pinned_benchmark_epochs(self):
        """Verify pinned benchmark epochs in config and alignment with metadata."""
        from dashboard.config import BENCHMARK_PINNED_EPOCHS
        from dashboard.data_loader import load_benchmark_metadata

        expected_epochs = {
            "mlp": 1,
            "lstm": 1,
            "gru": 1,
            "cnn1d": 2,
            "cnn_lstm": 1,
        }
        self.assertEqual(BENCHMARK_PINNED_EPOCHS, expected_epochs)

        meta_df = load_benchmark_metadata()
        for model_id, exp_ep in expected_epochs.items():
            model_rows = meta_df[meta_df["model"] == model_id]
            for _, r in model_rows.iterrows():
                self.assertEqual(r["training_epochs"], exp_ep)

    def test_unrounded_phm_difference_reconciliation(self):
        """Verify underlying unrounded 1D-CNN PHM accuracy reconciliation (+0.0083 vs +0.0081)."""
        import pandas as pd
        from dashboard.config import REPORTS_DIR
        from dashboard.data_loader import load_predictions_parquet

        # 1. Summary CSV (3-decimal rounded historical value)
        bench_sum = pd.read_csv(REPORTS_DIR / "benchmark_summary_piecewise.csv").set_index("model")
        hist_sum_1d = float(bench_sum.loc["cnn1d", "phm_score"])  # 0.180
        self.assertAlmostEqual(hist_sum_1d, 0.180, places=3)

        # 2. Cutpoint CSV (full-precision historical value across 33 cuts)
        bench_cuts = pd.read_csv(REPORTS_DIR / "benchmark_cutpoint_piecewise.csv")
        hist_cuts_1d = float(bench_cuts[bench_cuts["model"] == "cnn1d"]["A"].mean())  # ~0.180242
        self.assertAlmostEqual(hist_cuts_1d, 0.180242, places=5)

        # 3. Exported Parquet predictions
        pq = load_predictions_parquet()
        exp_1d = float(pq[(pq["is_cut_point"]) & (pq["model"] == "cnn1d")]["phm_accuracy_at_cut"].mean())  # ~0.188330
        self.assertAlmostEqual(exp_1d, 0.188330, places=5)

        # 4. Difference vs 3-decimal summary: 0.188330 - 0.180000 = +0.008330 (~ +0.0083)
        diff_vs_summary = exp_1d - hist_sum_1d
        self.assertAlmostEqual(diff_vs_summary, 0.008330, places=5)

        # 5. Difference vs full-precision cutpoint CSV: 0.188330 - 0.180242 = +0.008088 (~ +0.0081)
        diff_vs_cutpoints = exp_1d - hist_cuts_1d
        self.assertAlmostEqual(diff_vs_cutpoints, 0.008088, places=5)

    def test_model_input_tensor_dimensions(self):
        """Verify that all models ingest (B, 30, 20) sliding windows (30 snapshots x 20 features)."""
        import torch
        from src.models.mlp import MLP
        from src.models.recurrent import RecurrentRegressor
        from src.models.cnn1d import CNN1D
        from src.models.cnn_lstm import CNNLSTM

        batch_size = 4
        window_len = 30  # 30 snapshots = 5 minutes
        n_features = 20  # 20 engineered statistical and spectral features

        x = torch.randn(batch_size, window_len, n_features)

        # MLP: flattens (B, 30, 20) -> (B, 600)
        mlp = MLP(n_features=n_features, window=window_len)
        out_mlp = mlp(x)
        self.assertEqual(out_mlp.shape, (batch_size,))
        self.assertEqual(mlp.net[1].in_features, 600)  # Linear(600, 128)

        # LSTM: sequentially unrolls across 30 time steps
        lstm = RecurrentRegressor(n_features=n_features, cell="lstm", hidden=32)
        out_lstm = lstm(x)
        self.assertEqual(out_lstm.shape, (batch_size,))
        self.assertEqual(lstm.rnn.input_size, 20)

        # GRU: sequentially unrolls across 30 time steps
        gru = RecurrentRegressor(n_features=n_features, cell="gru", hidden=32)
        out_gru = gru(x)
        self.assertEqual(out_gru.shape, (batch_size,))
        self.assertEqual(gru.rnn.input_size, 20)

        # 1D-CNN: operates along 30 temporal snapshots with 20 input channels
        cnn1d = CNN1D(n_features=n_features, window=window_len)
        out_cnn1d = cnn1d(x)
        self.assertEqual(out_cnn1d.shape, (batch_size,))
        self.assertEqual(cnn1d.conv[0].in_channels, 20)

        # CNN-LSTM: operates along 30 temporal snapshots with 20 input channels
        cnn_lstm = CNNLSTM(n_features=n_features)
        out_cnn_lstm = cnn_lstm(x)
        self.assertEqual(out_cnn_lstm.shape, (batch_size,))

    def test_apptest_reproducibility_methodology_page(self):
        """Test headless Streamlit execution of 7_reproducibility_methodology.py via AppTest."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("dashboard/pages/7_reproducibility_methodology.py", default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

    def test_apptest_main_app_navigation(self):
        """Test headless Streamlit execution of main app.py via AppTest."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("dashboard/app.py", default_timeout=30)
        at.run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()

