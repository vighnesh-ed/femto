"""Live-replay demo: a model predicts a bearing's remaining life snapshot by snapshot.

    python demo.py                          # replay Bearing1_3 with a warning rule at 10 min
    python demo.py --bearing Bearing2_6     # any of the 11 test bearings
    python demo.py --all                    # one-line outcome for all 11 test bearings
    python demo.py --threshold 20 --show    # change the alarm threshold, open the plot window

What it does (same code and rules as the project, no deep-learning install needed):
  1. trains a Random Forest on the 6 LEARNING bearings only (a few seconds),
  2. replays a TEST bearing it has never seen, one 10-second snapshot at a time. The model sees
     only the current snapshot's features, so every prediction is one it could make live,
  3. raises a maintenance warning when predicted RUL stays below the threshold for 3 snapshots,
  4. scores the official PHM 2012 prediction at the challenge's cut point, next to the
     "always predict the average" baseline,
  5. saves a plot to demo_out/.

Prints plain ASCII only, so it also works in a Windows console.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from src.evaluate import SNAPSHOTS_TO_MIN, phm_score, results_frame
from src.features import load_features
from src.labels import detect_knee, smooth, vibration_rms
from src.loader import EXPECTED_ACC_COUNTS, LEARNING_BEARINGS, PROJECT_ROOT, TEST_BEARINGS
from src.models.baselines import make_model
from src.windows import make_split

PERSIST = 3          # snapshots (30 s) the prediction must stay below the threshold
MIN_LEAD_MIN = 2.0   # warning with less lead time than this is "too late"
MAX_LEAD_MIN = 60.0  # warning with more lead time than this is "early"
STEP = 30            # print one row per 30 snapshots (5 minutes of operation)
CUTS = {b: EXPECTED_ACC_COUNTS["Test_set"][b] for b in TEST_BEARINGS}
OUT_DIR = PROJECT_ROOT / "demo_out"


# Same rule as src/maintenance.py (kept here so this file needs no PyTorch).
def first_warning(pred_min: np.ndarray, threshold_min: float, persist: int = PERSIST) -> int | None:
    below = np.asarray(pred_min) < threshold_min
    run = np.convolve(below, np.ones(persist, dtype=int), mode="valid") == persist
    hits = np.flatnonzero(run)
    return int(hits[0] + persist - 1) if hits.size else None


def classify(lead_min: float | None) -> str:
    if lead_min is None:
        return "missed"
    if lead_min < MIN_LEAD_MIN:
        return "too late"
    if lead_min > MAX_LEAD_MIN:
        return "early"
    return "useful"


MEANING = {
    "useful": "warned 2-60 min before failure: time to schedule a stop",
    "too late": "warned under 2 min before failure: not enough time to act",
    "early": "warned over 60 min before failure: bearing replaced too soon",
    "missed": "no warning before failure: unplanned breakdown",
}


def hm(snapshot_idx: int) -> str:
    minutes = int(snapshot_idx * 10 // 60)
    return f"{minutes // 60}h{minutes % 60:02d}"


def train():
    t0 = time.perf_counter()
    train_dfs = {b: load_features(b) for b in LEARNING_BEARINGS}
    test_dfs = {b: load_features(b) for b in TEST_BEARINGS}
    split = make_split(train_dfs, test_dfs, "piecewise")
    model = make_model("rf").fit(split.train.X[:, -1, :], split.train.y)
    pred = model.predict(split.test.X[:, -1, :])
    res = results_frame(split.test, pred)
    print(f"Trained Random Forest on {len(train_dfs)} learning bearings "
          f"({len(split.train)} windows) in {time.perf_counter() - t0:.1f} s. "
          f"RUL label cap {split.cap * SNAPSHOTS_TO_MIN:.0f} min.")
    return split, res, test_dfs


def cut_scores(g, bearing: str, const_min: float):
    """PHM accuracy at the official cut: model vs the constant 'predict the average' baseline."""
    cut = CUTS[bearing]
    row = g[g.snapshot_idx == cut - 1].iloc[0]
    act_s = row.rul_true_min * 60
    return (act_s, row.rul_pred_min * 60, phm_score([act_s], [row.rul_pred_min * 60]),
            phm_score([act_s], [const_min * 60]))


def replay(bearing: str, split, res, test_dfs, threshold: float, speed: float, show: bool) -> None:
    g = res[res.bearing == bearing].sort_values("snapshot_idx").reset_index(drop=True)
    pred_min, true_min, idx = g.rul_pred_min.to_numpy(), g.rul_true_min.to_numpy(), g.snapshot_idx.to_numpy()
    cut = CUTS[bearing]
    cap_min = split.cap * SNAPSHOTS_TO_MIN
    const_min = float(split.train.y.mean() * SNAPSHOTS_TO_MIN)
    iw = first_warning(pred_min, threshold)

    n = len(test_dfs[bearing])
    print(f"\nReplaying {bearing}: {n} snapshots, {n * 10 / 3600:.1f} h of operation until failure.")
    print(f"Alarm rule: predicted RUL below {threshold:g} min for {PERSIST} snapshots in a row.\n")
    print(f"{'time':>6}  {'true RUL':>9}  {'predicted':>9}   predicted RUL (each # = about 2 min, cap {cap_min:.0f})")
    for j in range(len(g)):
        s = int(idx[j])
        events = []
        if s == cut - 1:
            events.append("<-- official challenge cut: the model may see nothing later than this")
        if j == iw:
            events.append(f"*** MAINTENANCE WARNING *** true RUL left: {true_min[j]:.1f} min")
        if s % STEP == STEP - 1 or events or j == len(g) - 1:
            bar = "#" * int(round(min(pred_min[j], cap_min * 1.1) / 2))
            print(f"{hm(s):>6}  {true_min[j]:7.1f} m  {pred_min[j]:7.1f} m   {bar} {' '.join(events)}")
            sys.stdout.flush()
            if speed:
                time.sleep(speed * (6 if events else 1))

    lead = None if iw is None else float(true_min[iw])
    outcome = classify(lead)
    act_s, pred_s, a_model, a_const = cut_scores(g, bearing, const_min)
    print("\n--- result " + "-" * 60)
    if lead is None:
        print(f"Warning: none raised. Outcome: MISSED ({MEANING['missed']}).")
    else:
        print(f"Warning raised at {hm(int(idx[iw]))} with {lead:.1f} min of life left. "
              f"Outcome: {outcome.upper()} ({MEANING[outcome]}).")
    print(f"Official PHM 2012 prediction at the cut: true {act_s:.0f} s, model {pred_s:.0f} s, "
          f"accuracy {a_model:.2f} (1 = perfect).")
    print(f"'Always predict the average' baseline at the same point: {const_min * 60:.0f} s, "
          f"accuracy {a_const:.2f}.")
    knee = detect_knee(test_dfs[bearing])
    print("At the cut this bearing looks " +
          ("DEGRADING (vibration already rising)." if knee < cut else
           "HEALTHY (no vibration rise yet), whatever its remaining life."))

    plot(bearing, test_dfs[bearing], g, cut, iw, threshold, const_min, outcome, show)


def plot(bearing, df, g, cut, iw, threshold, const_min, outcome, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = g.snapshot_idx.to_numpy() * 10 / 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.6]})
    a1.plot(h, g.rul_true_min, color="#1F2933", lw=2, label="true remaining life")
    a1.plot(h, g.rul_pred_min, color="#E9A23B", lw=1.4, label="model prediction (Random Forest)")
    a1.axhline(const_min, color="#7A8B99", ls="--", lw=1, label="'predict the average' baseline")
    top = float(max(g.rul_true_min.max(), g.rul_pred_min.max())) * 1.12
    a1.set_ylim(-top * 0.03, top)
    a1.axvline((cut - 1) * 10 / 3600, color="#2A7F8E", ls=":", lw=1.5)
    a1.text((cut - 1) * 10 / 3600, top * 0.98, "official cut ", color="#2A7F8E", va="top", ha="right", fontsize=9)
    if iw is not None:
        a1.axvline(h[iw], color="#C8553D", lw=1.8)
        a1.text(h[iw], top * 0.98, f"WARNING ({outcome}) ", color="#C8553D", va="top", ha="right", fontsize=9)
    a1.set_ylabel("remaining useful life (min)")
    a1.set_title(f"{bearing}: replayed live, model never saw this bearing "
                 f"(alarm below {threshold:g} min)", loc="left", fontsize=11)
    a1.legend(frameon=False, loc="lower left", fontsize=9)
    rms = smooth(vibration_rms(df))
    a2.semilogy(np.arange(len(rms)) * 10 / 3600, rms, color="#2A7F8E", lw=1.2)
    a2.axvline((cut - 1) * 10 / 3600, color="#2A7F8E", ls=":", lw=1.5)
    if iw is not None:
        a2.axvline(h[iw], color="#C8553D", lw=1.8)
    a2.set_ylabel("vibration RMS (g)")
    a2.set_xlabel("operating time (hours), failure at the right edge")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"demo_{bearing}.png"
    fig.savefig(path, dpi=150)
    print(f"Plot saved to {path.relative_to(PROJECT_ROOT)}")
    if show:
        plt.show()
    plt.close(fig)


def summary_all(split, res, test_dfs, threshold: float) -> None:
    const_min = float(split.train.y.mean() * SNAPSHOTS_TO_MIN)
    print(f"\nAlarm rule: predicted RUL below {threshold:g} min for {PERSIST} snapshots in a row\n")
    print(f"{'bearing':<11}{'life':>7}  {'alarm at':>8}  {'lead':>8}  {'outcome':<9} {'PHM@cut model/avg':>18}  state at cut")
    counts: dict[str, int] = {}
    for b in TEST_BEARINGS:
        g = res[res.bearing == b].sort_values("snapshot_idx").reset_index(drop=True)
        iw = first_warning(g.rul_pred_min.to_numpy(), threshold)
        lead = None if iw is None else float(g.rul_true_min.iloc[iw])
        out = classify(lead)
        counts[out] = counts.get(out, 0) + 1
        _, _, a_m, a_c = cut_scores(g, b, const_min)
        degr = "degrading" if detect_knee(test_dfs[b]) < CUTS[b] else "healthy-looking"
        life = len(test_dfs[b]) * 10 / 60
        at = "-" if iw is None else hm(int(g.snapshot_idx.iloc[iw]))
        ld = "-" if lead is None else f"{lead:.1f} min"
        print(f"{b:<11}{life:5.0f} m  {at:>8}  {ld:>8}  {out:<9} {a_m:>9.2f} /{a_c:5.2f}  {degr}")
    print("\nOutcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))
    print("Read: warnings only work for bearings that visibly degrade first; abrupt failures "
          "give little or no notice.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bearing", default="Bearing1_3", choices=TEST_BEARINGS)
    p.add_argument("--all", action="store_true", help="summarise all 11 test bearings, no replay")
    p.add_argument("--threshold", type=float, default=10.0, help="alarm threshold in minutes")
    p.add_argument("--speed", type=float, default=0.05, help="seconds between printed rows (0 = instant)")
    p.add_argument("--show", action="store_true", help="open the plot window as well as saving it")
    a = p.parse_args()
    split, res, test_dfs = train()
    if a.all:
        summary_all(split, res, test_dfs, a.threshold)
    else:
        replay(a.bearing, split, res, test_dfs, a.threshold, a.speed, a.show)


if __name__ == "__main__":
    main()
