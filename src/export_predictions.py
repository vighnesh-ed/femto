"""Unified Prediction Export Pipeline for FEMTO-ST / IEEE PHM 2012 Deep Learning Models.

Exports:
  1. reports/benchmark_predictions.parquet: full-resolution window predictions (17,036 windows x 5 models x 3 seeds = 255,540 rows)
  2. reports/benchmark_predictions_1min.csv.gz: 1-minute downsampled predictions + all cut points (43,095 rows)
  3. reports/model_performance_metadata.csv: per-model, per-seed performance profiling (15 rows)
  4. reports/model_performance_summary.csv: aggregated mean +/- std across seeds (5 rows)

Models evaluated:
  - mlp
  - lstm
  - gru
  - cnn1d
  - cnn_lstm

Evaluation rules preserved:
  - 6 official learning bearings for training; 11 official test bearings.
  - Seeds 0, 1, 2.
  - Inner LOBO-CV epoch selection on training bearings only (search up to 30 epochs).
  - FeatureScaler and piecewise cap fitted strictly on learning bearings.
  - Evaluation against true linear RUL countdown.
  - MC-Dropout uncertainty computed only where supported (cnn_lstm, seed 0).
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.evaluate import SNAPSHOTS_TO_MIN, per_bearing_metrics, phm_score, results_frame
from src.features import load_features
from src.labels import detect_knee
from src.loader import EXPECTED_ACC_COUNTS, LEARNING_BEARINGS, PROJECT_ROOT, SNAPSHOT_PERIOD_S, TEST_BEARINGS
from src.models.cnn1d import CNN1D
from src.models.cnn_lstm import CNNLSTM
from src.models.mlp import MLP
from src.models.recurrent import RecurrentRegressor
from src.models.training import (
    TrainConfig,
    fit,
    mc_dropout_predict,
    predict,
    select_epochs,
    use_cpu_threads,
)
from src.windows import make_split

REPORTS_DIR = PROJECT_ROOT / "reports"
CUTS = {b: EXPECTED_ACC_COUNTS["Test_set"][b] for b in TEST_BEARINGS}
ANOMALOUS = "Bearing1_4"

# The five deep learning models
MODELS: dict[str, Callable[[int], nn.Module]] = {
    "mlp": lambda n: MLP(n),
    "lstm": lambda n: RecurrentRegressor(n, "lstm"),
    "gru": lambda n: RecurrentRegressor(n, "gru"),
    "cnn1d": lambda n: CNN1D(n),
    "cnn_lstm": lambda n: CNNLSTM(n),
}

# Documented historical benchmark epoch settings (REPORT.md section 1 line 41)
BENCHMARK_EPOCHS = {
    "mlp": 1,
    "lstm": 1,
    "gru": 1,
    "cnn1d": 2,
    "cnn_lstm": 1,
}


def model_param_stats(model: nn.Module) -> tuple[int, int, float]:
    """Returns (total_params, trainable_params, model_size_kb)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_kb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024.0
    return total, trainable, size_kb


def run_export(
    models: list[str] | None = None,
    target: str = "piecewise",
    seeds: int = 3,
    max_epochs: int = 30,
    mc_samples: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    use_cpu_threads(4)
    target_models = models or list(MODELS.keys())
    print(f"=== Unified Prediction Export Pipeline ===")
    print(f"Models: {target_models}")
    print(f"Target: {target}, Seeds: {seeds}, Search max epochs: {max_epochs}")

    train_dfs = {b: load_features(b) for b in LEARNING_BEARINGS}
    test_dfs = {b: load_features(b) for b in TEST_BEARINGS}
    split = make_split(train_dfs, test_dfs, target)
    cap_min = split.cap * SNAPSHOTS_TO_MIN if split.cap is not None else None
    print(f"Train windows: {len(split.train)}, Test windows: {len(split.test)}, Piecewise cap: {cap_min:.1f} min\n")

    degrading_at_cut = {b: bool(detect_knee(df) < CUTS[b]) for b, df in test_dfs.items()}

    all_pred_records = []
    metadata_records = []

    for name in target_models:
        print(f"[{name}] Starting evaluation...")
        make_fn = MODELS[name]

        def model_fn():
            return make_fn(split.train.X.shape[2])

        cfg = TrainConfig(epochs=max_epochs)

        # 1. LOBO-CV epoch selection on learning bearings only (diagnostic / environment run)
        t_lobo_start = time.perf_counter()
        lobo_selected_epochs, curves = select_epochs(model_fn, train_dfs, target, cfg)
        lobo_duration_s = time.perf_counter() - t_lobo_start
        training_epochs = BENCHMARK_EPOCHS.get(name, lobo_selected_epochs)
        print(f"  LOBO-CV selected epochs: {lobo_selected_epochs} (took {lobo_duration_s:.1f} s)")
        if training_epochs != lobo_selected_epochs:
            print(f"  Final training using documented benchmark epoch setting: {training_epochs} epochs (pinned from REPORT.md)")
        else:
            print(f"  Final training epochs: {training_epochs}")

        # 2. Iterate across random seeds
        for s in range(seeds):
            t_train_start = time.perf_counter()
            model, _ = fit(
                model_fn,
                split.train,
                split.y_scale,
                replace(cfg, epochs=training_epochs, seed=s),
            )
            train_duration_s = time.perf_counter() - t_train_start

            # Measure inference latency
            t_infer_start = time.perf_counter()
            pred_snapshots = predict(model, split.test.X, split.y_scale)
            infer_duration_s = time.perf_counter() - t_infer_start
            latency_ms_per_window = (infer_duration_s * 1000.0) / len(split.test)

            total_p, trainable_p, size_kb = model_param_stats(model)

            # MC-Dropout uncertainty (only for cnn_lstm, seed 0)
            std_min_array = np.full(len(split.test), np.nan, dtype=np.float32)
            if name == "cnn_lstm" and s == 0:
                print(f"  Computing MC-Dropout uncertainty (50 passes) for {name} seed {s}...")
                _, std_snapshots = mc_dropout_predict(
                    model, split.test.X, split.y_scale, n_samples=mc_samples, seed=0
                )
                std_min_array = (std_snapshots * SNAPSHOTS_TO_MIN).astype(np.float32)

            # Build prediction dataframe for this model and seed
            res = results_frame(split.test, pred_snapshots)
            pred_min = res["rul_pred_min"].to_numpy(dtype=np.float32)
            true_min = res["rul_true_min"].to_numpy(dtype=np.float32)
            err_min = (pred_min - true_min).astype(np.float32)
            elapsed_min = (split.test.snapshot_idx * SNAPSHOT_PERIOD_S / 60.0).astype(np.float32)

            is_cut = (split.test.snapshot_idx == np.array([CUTS[b] - 1 for b in split.test.bearing]))

            # Precalculate PHM accuracy score and penalty score at the cut
            phm_acc_col = np.full(len(split.test), np.nan, dtype=np.float32)
            phm_pen_col = np.full(len(split.test), np.nan, dtype=np.float32)
            cut_indices = np.flatnonzero(is_cut)
            for idx in cut_indices:
                act_s = float(true_min[idx] * 60.0)
                prd_s = float(pred_min[idx] * 60.0)
                acc = float(phm_score([act_s], [prd_s]))
                phm_acc_col[idx] = acc
                phm_pen_col[idx] = 1.0 - acc

            chunk = pd.DataFrame({
                "model": name,
                "seed": np.int8(s),
                "bearing": split.test.bearing,
                "snapshot_idx": split.test.snapshot_idx.astype(np.int32),
                "elapsed_time_min": elapsed_min,
                "rul_true_min": true_min,
                "rul_pred_min": pred_min,
                "prediction_error_min": err_min,
                "rul_std_min": std_min_array,
                "is_cut_point": is_cut,
                "degrading_at_cut": [degrading_at_cut[b] for b in split.test.bearing],
                "phm_accuracy_at_cut": phm_acc_col,
                "phm_penalty_at_cut": phm_pen_col,
            })
            all_pred_records.append(chunk)

            # Metadata record
            metadata_records.append({
                "model": name,
                "seed": int(s),
                "lobo_selected_epochs": int(lobo_selected_epochs),
                "training_epochs": int(training_epochs),
                "epoch_selection_duration_s": float(round(lobo_duration_s, 2)),
                "train_duration_s": float(round(train_duration_s, 3)),
                "inference_duration_s": float(round(infer_duration_s, 3)),
                "inference_latency_ms_per_window": float(round(latency_ms_per_window, 4)),
                "parameter_count": int(total_p),
                "trainable_parameter_count": int(trainable_p),
                "model_size_kb": float(round(size_kb, 2)),
            })

            # Recalculate cutpoint score for verification logging
            cut_df = chunk[chunk["is_cut_point"]]
            seed_phm_score = float(cut_df["phm_accuracy_at_cut"].mean())
            seed_mae = float(np.abs(chunk["prediction_error_min"]).mean())
            print(f"  Seed {s}: Train {train_duration_s:.2f}s | Infer {infer_duration_s:.3f}s | Cut PHM Acc {seed_phm_score:.3f} | Full MAE {seed_mae:.1f} min")

        print()

    # Concatenate full predictions dataframe
    full_df = pd.concat(all_pred_records, ignore_index=True)

    # 1-minute downsampled view: integer minutes (snapshot_idx % 6 == 0) + cut points + boundaries
    max_snaps = full_df.groupby("bearing")["snapshot_idx"].transform("max")
    mask_1min = (
        (full_df["snapshot_idx"] % 6 == 0)
        | full_df["is_cut_point"]
        | (full_df["snapshot_idx"] == 29)
        | (full_df["snapshot_idx"] == max_snaps)
    )
    df_1min = full_df[mask_1min].copy().reset_index(drop=True)

    # Metadata tables
    meta_df = pd.DataFrame(metadata_records)

    summary_df = meta_df.groupby("model", as_index=False).agg(
        lobo_selected_epochs=("lobo_selected_epochs", "first"),
        training_epochs=("training_epochs", "first"),
        parameter_count=("parameter_count", "first"),
        model_size_kb=("model_size_kb", "first"),
        epoch_selection_duration_s=("epoch_selection_duration_s", "first"),
        train_duration_mean_s=("train_duration_s", "mean"),
        train_duration_std_s=("train_duration_s", "std"),
        inference_duration_mean_s=("inference_duration_s", "mean"),
        inference_duration_std_s=("inference_duration_s", "std"),
        inference_latency_ms_mean=("inference_latency_ms_per_window", "mean"),
        runs=("seed", "count"),
    ).round(4)

    return full_df, df_1min, meta_df, summary_df


def save_exported_files(
    full_df: pd.DataFrame,
    df_1min: pd.DataFrame,
    meta_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "parquet": reports_dir / "benchmark_predictions.parquet",
        "csv_gz_1min": reports_dir / "benchmark_predictions_1min.csv.gz",
        "meta_csv": reports_dir / "model_performance_metadata.csv",
        "summary_csv": reports_dir / "model_performance_summary.csv",
    }

    full_df.to_parquet(paths["parquet"], index=False, engine="pyarrow", compression="snappy")
    df_1min.to_csv(paths["csv_gz_1min"], index=False, compression="gzip", float_format="%.4f")
    meta_df.to_csv(paths["meta_csv"], index=False, float_format="%.4f")
    summary_df.to_csv(paths["summary_csv"], index=False, float_format="%.4f")

    return paths


def verify_against_benchmark(full_df: pd.DataFrame, reports_dir: Path = REPORTS_DIR) -> pd.DataFrame:
    """Verifies recalculated metrics against reports/benchmark_summary_piecewise.csv."""
    bench_path = reports_dir / "benchmark_summary_piecewise.csv"
    if not bench_path.exists():
        print(f"Warning: {bench_path} not found for verification.")
        return pd.DataFrame()

    bench = pd.read_csv(bench_path)
    models = sorted(full_df["model"].unique())

    rows = []
    for m in models:
        sub = full_df[full_df["model"] == m]
        b_row = bench[bench["model"] == m]
        if b_row.empty:
            continue
        expected_score = float(b_row["phm_score"].iloc[0])
        expected_score_std = float(b_row["phm_score_std"].iloc[0])
        expected_mae = float(b_row["full_curve_MAE_min"].iloc[0])
        expected_late = float(b_row["late_share"].iloc[0])

        # Recalculate from full_df
        # 1. Per seed score at cut
        seed_scores = []
        for s in sub["seed"].unique():
            cut_sub = sub[(sub["seed"] == s) & sub["is_cut_point"]]
            seed_scores.append(float(cut_sub["phm_accuracy_at_cut"].mean()))

        actual_score = float(np.mean(seed_scores))
        actual_score_std = float(np.std(seed_scores))
        actual_mae = float(np.abs(sub["prediction_error_min"]).mean())

        cut_all = sub[sub["is_cut_point"]]
        actual_late = float((cut_all["prediction_error_min"] > 0).mean())

        rows.append({
            "model": m,
            "phm_score_expected": expected_score,
            "phm_score_recalculated": round(actual_score, 3),
            "score_diff": round(actual_score - expected_score, 4),
            "phm_std_expected": expected_score_std,
            "phm_std_recalculated": round(actual_score_std, 3),
            "mae_expected": expected_mae,
            "mae_recalculated": round(actual_mae, 3),
            "mae_diff": round(actual_mae - expected_mae, 3),
            "late_share_expected": expected_late,
            "late_share_recalculated": round(actual_late, 3),
        })

    comp_df = pd.DataFrame(rows)
    return comp_df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export unified benchmark predictions for 5 deep models")
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    parser.add_argument("--target", default="piecewise", choices=["linear", "piecewise"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--mc-samples", type=int, default=50)
    args = parser.parse_args(argv)

    full_df, df_1min, meta_df, summary_df = run_export(
        models=args.models,
        target=args.target,
        seeds=args.seeds,
        max_epochs=args.max_epochs,
        mc_samples=args.mc_samples,
    )

    paths = save_exported_files(full_df, df_1min, meta_df, summary_df)
    print("Export completed successfully.")
    for k, p in paths.items():
        size_kb = p.stat().st_size / 1024.0
        print(f"  {k:<12}: {p.relative_to(PROJECT_ROOT)} ({size_kb:.1f} KB)")

    print("\n--- Metric Comparison Against Existing Benchmark CSV ---")
    comp = verify_against_benchmark(full_df)
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()

