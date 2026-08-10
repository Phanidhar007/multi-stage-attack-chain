"""End-to-end pipeline for Multi-Stage Attack Chain Detection.

generate -> normalize stream -> windowing -> entity-split -> train chain model
(sklearn RF primary + GBC comparison + optional tiny LSTM) -> compare vs the
naive 3-alert baseline -> write results/metrics.md + metrics.json -> save
figures to results/figures/.

Usage:
    python scripts/run_pipeline.py [--seed 42] [--entities 30] [--windows 6]
                                   [--no-lstm] [--lstm-epochs 4]
                                   [--outdir results]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")

from attackchain import detector as detector_mod
from attackchain import evaluate as eval_mod
from attackchain import generator as gen_mod
from attackchain import sequence_model as seq_mod
from attackchain.event_stream import build_windows, to_dataframe
from attackchain.sequence_model import (
    build_features,
    best_f1_threshold,
    build_sequences,
    eval_scores,
    lstm_predict_proba,
    split_by_entity,
    train_lstm,
)


def run_pipeline(args) -> dict:
    t_start = time.time()
    repo = Path(__file__).resolve().parents[1]
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)

    # 1. generate ---------------------------------------------------------
    stream = gen_mod.generate_stream(
        seed=args.seed, n_entities=args.entities,
        windows_per_entity=args.windows,
    )
    gen_mod.save_stream(stream, out_dir / "data" / "events.csv",
                        out_dir / "data" / "chains.json")
    (out_dir / "data" / "config.json").write_text(
        json.dumps(stream["config"], indent=2)
    )
    df = to_dataframe(stream["events"])
    windows = build_windows(df, stream["config"]["window_size"], stream["chains"])

    n_pos = sum(w.label for w in windows)
    print(f"[pipeline] generated {len(stream['events'])} events, "
          f"{len(windows)} windows, {n_pos} campaign-positive")

    # 2. entity-level train/test split + features ------------------------
    train_w, test_w = split_by_entity(windows, test_size=0.30, seed=args.seed)
    Xtr, ytr, names = build_features(train_w)
    Xte, yte, _ = build_features(test_w)
    print(f"[pipeline] train windows={len(train_w)} test windows={len(test_w)} "
          f"features={len(names)}")

    # 3. sklearn chain classifiers ----------------------------------------
    rf = seq_mod.ChainClassifier("rf", seed=args.seed).fit(Xtr, ytr)
    gb = seq_mod.ChainClassifier("gb", seed=args.seed).fit(Xtr, ytr)
    rf_score = rf.predict_proba(Xte)
    gb_score = gb.predict_proba(Xte)

    thr, _, _, _ = best_f1_threshold(yte, rf_score)
    rf_m = eval_mod.eval_chain_detector(yte, rf_score, threshold=thr)
    gb_m = eval_mod.eval_chain_detector(yte, gb_score, threshold=thr)
    rf_m.update(eval_scores(yte, rf_score))
    gb_m.update(eval_scores(yte, gb_score))
    print(f"[pipeline] RF @ thr={thr:.3f}: P={rf_m['precision']:.3f} "
          f"R={rf_m['recall']:.3f} F1={rf_m['f1']:.3f} AP={rf_m['average_precision']:.3f}")

    # 4. optional tiny LSTM (secondary) ----------------------------------
    lstm_score, lstm_info = None, None
    if not args.no_lstm:
        Xs, lens, ys = build_sequences(train_w)
        model = train_lstm(Xs, lens, ys, epochs=args.lstm_epochs)
        if model is not None:
            Xte_s, lens_te, _ = build_sequences(test_w)
            lstm_score = lstm_predict_proba(model, Xte_s, lens_te)
            lstm_thr, _, _, _ = best_f1_threshold(yte, lstm_score)
            lstm_m = eval_mod.eval_chain_detector(yte, lstm_score, threshold=lstm_thr)
            lstm_m.update(eval_scores(yte, lstm_score))
            lstm_info = {"epochs": args.lstm_epochs,
                         "threshold": float(lstm_thr),
                         "train_time_s": round(model.train_time_s, 2)}
            print(f"[pipeline] LSTM @ thr={lstm_thr:.3f}: P={lstm_m['precision']:.3f} "
                  f"R={lstm_m['recall']:.3f} F1={lstm_m['f1']:.3f} "
                  f"({lstm_info['train_time_s']}s)")
        else:
            print("[pipeline] LSTM skipped (torch unavailable)")

    # 5. naive baseline ----------------------------------------------------
    naive_alerts = detector_mod.naive_detector_alerts(df)
    naive_pos = detector_mod.naive_window_positives(windows)
    test_entities = {w.entity for w in test_w}
    test_idx = [i for i, w in enumerate(windows) if w.entity in test_entities]
    naive_pos_test = [naive_pos[i] for i in test_idx]
    comparison = eval_mod.compare_to_naive(
        test_w, yte, rf_score, thr, naive_pos_test,
        [a for a in naive_alerts if a.entity in test_entities],
    )
    print(f"[pipeline] naive alerts={comparison['naive_alert_count']}  "
          f"chain alerts={comparison['chain_alert_count']}  "
          f"FP reduction={comparison['fp_reduction']}")

    # 6. composite campaign alerts (chain detector on test windows) ------
    det = detector_mod.ChainDetector(rf.model, threshold=thr,
                                     window_size=stream["config"]["window_size"])
    alerts = det.raise_alerts(test_w, rf_score)
    example_alerts = [a.as_dict() for a in alerts]

    # 7. figures -----------------------------------------------------------
    if len(test_w) and sum(yte) > 0:
        pos_windows = [w for w in test_w if w.label == 1]
        sample = max(pos_windows, key=lambda w: rf_score[test_w.index(w)])
        fig = eval_mod.plot_timeline(sample,
                                     confidence=float(rf_score[test_w.index(sample)]))
        eval_mod.save_figure(fig, out_dir / "figures" / "killchain_timeline.png")
    fig = eval_mod.plot_fp_reduction(comparison)
    eval_mod.save_figure(fig, out_dir / "figures" / "fp_reduction.png")
    fig = eval_mod.plot_pr_curve(yte, rf_score, lstm_score, naive_pos_test)
    eval_mod.save_figure(fig, out_dir / "figures" / "pr_curve.png")

    # 8. metrics -----------------------------------------------------------
    summary = {
        "n_events": len(stream["events"]),
        "n_windows": len(windows),
        "n_train": len(train_w),
        "n_test": len(test_w),
        "n_positive_windows": int(n_pos),
        "positive_frac": float(n_pos / len(windows)) if windows else 0.0,
        "n_chains": len(stream["chains"]),
        "model_rf": rf_m,
        "model_gb": gb_m,
        "chain_threshold": float(thr),
        "example_alerts": example_alerts,
    }
    if lstm_info:
        summary["model_lstm"] = lstm_m
    md = eval_mod.write_metrics(
        out_dir, summary, comparison, yte, rf_score, lstm_score,
        lstm_info, args.seed, stream["config"], time.time() - t_start,
        names, rf.feature_importances(),
    )
    print("\n" + md)
    print(f"\n[pipeline] done in {time.time() - t_start:.1f}s -> "
          f"{out_dir / 'metrics.md'}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-stage attack chain pipeline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--entities", type=int, default=30)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--no-lstm", action="store_true")
    ap.add_argument("--lstm-epochs", type=int, default=6)
    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
