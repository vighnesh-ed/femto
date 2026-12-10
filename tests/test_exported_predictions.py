"""Validation test suite for the unified prediction export pipeline.

Validates:
  1. All five models are present (mlp, lstm, gru, cnn1d, cnn_lstm).
  2. Each model has exactly 3 seeds (0, 1, 2) and exactly 17,036 windows per seed.
  3. Bearing IDs and snapshot indices are correctly aligned.
  4. Predictions are finite and non-negative.
  5. True RUL matches the linear ground truth countdown.
  6. Cut-point rows match official cut-point definitions (snapshot_idx == CUTS[b] - 1).
  7. Uncertainty values are valid (finite & non-negative for cnn_lstm seed 0; strictly NaN for others).
  8. 1-minute export is correctly derived from full-resolution export.
  9. Recalculated metrics match existing benchmark CSVs within numerical tolerance.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import load_features
from src.loader import EXPECTED_ACC_COUNTS, PROJECT_ROOT, TEST_BEARINGS

REPORTS_DIR = PROJECT_ROOT / "reports"
PARQUET_PATH = REPORTS_DIR / "benchmark_predictions.parquet"
CSV_1MIN_PATH = REPORTS_DIR / "benchmark_predictions_1min.csv.gz"
META_PATH = REPORTS_DIR / "model_performance_metadata.csv"
BENCHMARK_CSV = REPORTS_DIR / "benchmark_summary_piecewise.csv"

EXPECTED_MODELS = {"mlp", "lstm", "gru", "cnn1d", "cnn_lstm"}
EXPECTED_SEEDS = {0, 1, 2}
EXPECTED_WINDOWS_PER_SEED = 17036
TOTAL_EXPECTED_FULL_ROWS = len(EXPECTED_MODELS) * len(EXPECTED_SEEDS) * EXPECTED_WINDOWS_PER_SEED  # 255,540
CUTS = {b: EXPECTED_ACC_COUNTS["Test_set"][b] for b in TEST_BEARINGS}


class TestExportedPredictions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PARQUET_PATH.exists():
            raise unittest.SkipTest(f"{PARQUET_PATH} does not exist. Run export_predictions.py first.")
        cls.df_full = pd.read_parquet(PARQUET_PATH)
        if CSV_1MIN_PATH.exists():
            cls.df_1min = pd.read_csv(CSV_1MIN_PATH)
        else:
            cls.df_1min = None
        if META_PATH.exists():
            cls.meta_df = pd.read_csv(META_PATH)
        else:
            cls.meta_df = None

    def test_1_models_present(self):
        """1. All five models must be present."""
        models_in_data = set(self.df_full["model"].unique())
        self.assertEqual(models_in_data, EXPECTED_MODELS)

    def test_2_seed_and_window_counts(self):
        """2. Each model has exactly 3 seeds and 17,036 test windows per seed."""
        self.assertEqual(len(self.df_full), TOTAL_EXPECTED_FULL_ROWS)
        for m in EXPECTED_MODELS:
            m_sub = self.df_full[self.df_full["model"] == m]
            seeds_in_model = set(m_sub["seed"].unique())
            self.assertEqual(seeds_in_model, EXPECTED_SEEDS, f"Model {m} seeds mismatch")
            for s in EXPECTED_SEEDS:
                s_sub = m_sub[m_sub["seed"] == s]
                self.assertEqual(
                    len(s_sub),
                    EXPECTED_WINDOWS_PER_SEED,
                    f"Model {m} seed {s} expected {EXPECTED_WINDOWS_PER_SEED} windows, got {len(s_sub)}",
                )

    def test_3_bearing_and_snapshot_alignment(self):
        """3. Bearing IDs and snapshot indices are correctly aligned."""
        sample_run = self.df_full[(self.df_full["model"] == "mlp") & (self.df_full["seed"] == 0)]
        bearings = list(sample_run["bearing"].unique())
        self.assertEqual(bearings, TEST_BEARINGS)

        for b in TEST_BEARINGS:
            b_sub = sample_run[sample_run["bearing"] == b]
            feat_df = load_features(b)
            n_snapshots = len(feat_df)
            expected_snapshots = list(range(29, n_snapshots))
            actual_snapshots = b_sub["snapshot_idx"].tolist()
            self.assertEqual(actual_snapshots, expected_snapshots, f"Snapshot indices mismatch for {b}")

    def test_4_predictions_finite_and_non_negative(self):
        """4. Predicted RUL values are finite and non-negative."""
        self.assertTrue(np.isfinite(self.df_full["rul_pred_min"]).all(), "Found non-finite predictions")
        self.assertTrue((self.df_full["rul_pred_min"] >= 0.0).all(), "Found negative predictions")

    def test_5_true_rul_monotonic_countdown(self):
        """5. True linear RUL matches ground-truth linear countdown."""
        sample_run = self.df_full[(self.df_full["model"] == "mlp") & (self.df_full["seed"] == 0)]
        for b in TEST_BEARINGS:
            b_sub = sample_run[sample_run["bearing"] == b]
            feat_df = load_features(b)
            n = len(feat_df)
            # Row index i of snapshot ending at s has true RUL = (n - 1 - s) * 10 / 60 min
            expected_true_min = (n - 1 - b_sub["snapshot_idx"].to_numpy()) * 10.0 / 60.0
            actual_true_min = b_sub["rul_true_min"].to_numpy()
            np.testing.assert_allclose(actual_true_min, expected_true_min, rtol=1e-5, atol=1e-5)
            # Last snapshot must have true RUL = 0
            self.assertAlmostEqual(actual_true_min[-1], 0.0, places=4)

    def test_6_cut_point_rows(self):
        """6. Cut-point rows match official definitions."""
        for m in EXPECTED_MODELS:
            for s in EXPECTED_SEEDS:
                sub = self.df_full[(self.df_full["model"] == m) & (self.df_full["seed"] == s)]
                cut_rows = sub[sub["is_cut_point"]]
                self.assertEqual(len(cut_rows), len(TEST_BEARINGS), f"Model {m} seed {s} cut count != 11")
                for _, r in cut_rows.iterrows():
                    b = r["bearing"]
                    expected_cut_snap = CUTS[b] - 1
                    self.assertEqual(r["snapshot_idx"], expected_cut_snap)
                    self.assertTrue(np.isfinite(r["phm_accuracy_at_cut"]))
                    self.assertAlmostEqual(r["phm_accuracy_at_cut"] + r["phm_penalty_at_cut"], 1.0, places=5)

    def test_7_uncertainty_validity(self):
        """7. Uncertainty (rul_std_min) is valid: non-negative for cnn_lstm seed 0, NaN for all others."""
        # cnn_lstm seed 0 must have valid std
        cnn_lstm_s0 = self.df_full[(self.df_full["model"] == "cnn_lstm") & (self.df_full["seed"] == 0)]
        self.assertTrue(np.isfinite(cnn_lstm_s0["rul_std_min"]).all(), "Found NaNs in cnn_lstm seed 0 std")
        self.assertTrue((cnn_lstm_s0["rul_std_min"] >= 0.0).all(), "Found negative std in cnn_lstm seed 0")

        # All other combinations must be strictly NaN
        other_runs = self.df_full[~((self.df_full["model"] == "cnn_lstm") & (self.df_full["seed"] == 0))]
        self.assertTrue(other_runs["rul_std_min"].isna().all(), "Expected strictly NaN std for non-MC runs")

    def test_8_one_minute_export_derivation(self):
        """8. The 1-minute export is a valid downsampled subset preserving cutpoints."""
        self.assertIsNotNone(self.df_1min, "benchmark_predictions_1min.csv.gz was not loaded")
        # All cutpoints must be present in the 1-minute export
        full_cuts = self.df_full[self.df_full["is_cut_point"]]
        sub_cuts = self.df_1min[self.df_1min["is_cut_point"]]
        self.assertEqual(len(full_cuts), len(sub_cuts), "Cutpoints were lost in 1-minute export")

        # Total rows should be exactly 43,095
        self.assertEqual(len(self.df_1min), 43095, f"Expected 43,095 rows in 1min export, got {len(self.df_1min)}")

    def test_9_recalculated_metrics_match_benchmark(self):
        """9. Recalculated metrics match existing benchmark CSVs within numerical tolerance."""
        if not BENCHMARK_CSV.exists():
            raise unittest.SkipTest("benchmark_summary_piecewise.csv not found")

        bench = pd.read_csv(BENCHMARK_CSV).set_index("model")

        for m in EXPECTED_MODELS:
            sub = self.df_full[self.df_full["model"] == m]
            seed_scores = []
            for s in EXPECTED_SEEDS:
                cut_sub = sub[(sub["seed"] == s) & sub["is_cut_point"]]
                seed_scores.append(float(cut_sub["phm_accuracy_at_cut"].mean()))

            mean_score = float(np.mean(seed_scores))
            mean_mae = float(np.abs(sub["prediction_error_min"]).mean())

            expected_score = float(bench.loc[m, "phm_score"])
            expected_mae = float(bench.loc[m, "full_curve_MAE_min"])

            # Strict tolerance: PHM score within 0.01, MAE within 0.1 min
            self.assertAlmostEqual(
                mean_score,
                expected_score,
                delta=0.01,
                msg=f"Model {m} PHM score mismatch: got {mean_score:.4f}, expected {expected_score:.4f}",
            )
            self.assertAlmostEqual(
                mean_mae,
                expected_mae,
                delta=0.1,
                msg=f"Model {m} MAE mismatch: got {mean_mae:.2f}, expected {expected_mae:.2f}",
            )

    def test_10_metadata_preserves_epochs_and_transparency(self):
        """10. Metadata correctly documents both LOBO-CV selected and final training epochs."""
        self.assertIsNotNone(self.meta_df, "model_performance_metadata.csv was not loaded")
        required_cols = {
            "model", "seed", "lobo_selected_epochs", "training_epochs",
            "epoch_selection_duration_s", "train_duration_s", "inference_duration_s",
            "parameter_count", "model_size_kb",
        }
        self.assertTrue(required_cols.issubset(set(self.meta_df.columns)))

        # CNN1D must document training_epochs=2 and lobo_selected_epochs=4
        cnn1d_meta = self.meta_df[self.meta_df["model"] == "cnn1d"]
        self.assertEqual(int(cnn1d_meta["training_epochs"].iloc[0]), 2)
        self.assertEqual(int(cnn1d_meta["lobo_selected_epochs"].iloc[0]), 4)

        # Other models should have training_epochs == 1
        for m in ["mlp", "lstm", "gru", "cnn_lstm"]:
            m_meta = self.meta_df[self.meta_df["model"] == m]
            self.assertEqual(int(m_meta["training_epochs"].iloc[0]), 1)


if __name__ == "__main__":
    unittest.main()

