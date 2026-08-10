"""Chain-level evaluation: precision/recall, FP reduction vs the naive
three-alert baseline, and kill-chain timeline / PR / FP-reduction figures.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import generator as gen_mod
from .detector import NaiveAlert, naive_detector_alerts, naive_window_positives
from .event_stream import Window, to_dataframe
from .sequence_model import best_f1_threshold

STAGE_COLORS = {
    0: "#06b6d4",  # recon      - cyan
    1: "#fbbf24",  # lateral    - amber
    2: "#ef4444",  # exfil      - red
    3: "#52525b",  # benign     - gray
}
EMERALD = "#10b981"
RED = "#ef4444"
PURPLE = "#c084fc"


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return dict(
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
    )


def eval_chain_detector(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5,
) -> Dict[str, float]:
    """Window-level chain detection metrics at a threshold plus PR/ROC."""
    out = dict(threshold=float(threshold))
    out.update(classification_metrics(y_true, (y_score >= threshold).astype(int)))
    pr, rec, thr = precision_recall_curve(y_true, y_score)
    out["average_precision"] = float(average_precision_score(y_true, y_score))
    if len(set(y_true.tolist())) > 1:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            out["roc_auc"] = float("nan")
    return out


def compare_to_naive(
    windows: List[Window],
    y_true: np.ndarray,
    chain_probs: np.ndarray,
    chain_threshold: float,
    naive_pos: List[int],
    naive_alerts: List[NaiveAlert],
) -> Dict[str, object]:
    """Compare the chain detector vs the naive 3-alert baseline.

    Both are scored at the *window* level for chain detection; alert volume
    (how many separate alerts get raised) is also compared.
    """
    chain_pred = (chain_probs >= chain_threshold).astype(int)
    chain_m = classification_metrics(y_true, chain_pred)
    chain_fp = int(((chain_pred == 1) & (y_true == 0)).sum())
    chain_tp = int(((chain_pred == 1) & (y_true == 1)).sum())

    naive_pred = np.asarray(naive_pos, dtype=int)
    naive_m = classification_metrics(y_true, naive_pred)
    naive_fp = int(((naive_pred == 1) & (y_true == 0)).sum())
    naive_tp = int(((naive_pred == 1) & (y_true == 1)).sum())

    # alert-volume level
    naive_alert_count = len(naive_alerts)
    chain_alert_count = int(chain_pred.sum())
    naive_fp_events = sum(1 for a in naive_alerts if not a.in_chain)

    fp_reduction = None
    if naive_fp > 0:
        fp_reduction = 1.0 - (chain_fp / float(naive_fp))
    alert_volume_reduction = None
    if naive_alert_count > 0:
        alert_volume_reduction = 1.0 - (chain_alert_count / float(naive_alert_count))

    return {
        "chain": chain_m,
        "naive": naive_m,
        "chain_fp_windows": chain_fp,
        "naive_fp_windows": naive_fp,
        "chain_tp_windows": chain_tp,
        "naive_tp_windows": naive_tp,
        "naive_alert_count": naive_alert_count,
        "chain_alert_count": chain_alert_count,
        "naive_fp_events": naive_fp_events,
        "fp_reduction": fp_reduction,
        "alert_volume_reduction": alert_volume_reduction,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _stage_of(ev: dict) -> int:
    return int(ev["stage"])


def plot_timeline(window: Window, confidence: Optional[float] = None) -> "plt.Figure":
    """Kill-chain reconstruction: event timeline + entity interaction graph."""
    import matplotlib.pyplot as plt
    import networkx as nx

    from .graph import build_window_graph

    evs = sorted(window.events, key=lambda e: e["ts"])
    fig, (ax_tl, ax_g) = plt.subplots(
        1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    fig.patch.set_facecolor("#030303")

    # ---- timeline -------------------------------------------------------
    ax_tl.set_facecolor("#09090b")
    y = 0
    xs = [e["ts"] for e in evs]
    for e in evs:
        score = max(float(e["ids_alert"]), float(e["insider_score"]), float(e["anomaly_score"]))
        size = 140 + 260 * score
        ax_tl.scatter(
            e["ts"], y, s=size, color=STAGE_COLORS[_stage_of(e)],
            edgecolor="white", linewidth=0.6, zorder=3, alpha=0.95,
        )
        if e["peer"]:
            ax_tl.annotate(
                f"-> {e['peer']}", xy=(e["ts"], y), xytext=(e["ts"], y + 0.28),
                fontsize=7, color="#a1a1aa", ha="center",
                arrowprops=dict(arrowstyle="->", color="#3f3f46", lw=0.8),
            )
    # temporal links between consecutive events
    for i in range(len(evs) - 1):
        ax_tl.annotate(
            "", xy=(evs[i + 1]["ts"], y), xytext=(evs[i]["ts"], y),
            arrowprops=dict(arrowstyle="->", color="#3f3f46", lw=1.0, alpha=0.6),
        )
    # stage labels for chain events
    for e in evs:
        if _stage_of(e) != 3:
            ax_tl.annotate(
                gen_mod.STAGE_NAMES[_stage_of(e)].upper(), xy=(e["ts"], y),
                xytext=(e["ts"], y - 0.34), ha="center", fontsize=8,
                color=STAGE_COLORS[_stage_of(e)], fontweight="bold",
                fontfamily="monospace",
            )
    # kill-chain span shading
    chain_ts = [e["ts"] for e in evs if e["chain_id"] >= 0]
    if chain_ts:
        ax_tl.axvspan(min(chain_ts), max(chain_ts), color="#10b981", alpha=0.10, zorder=1)
    ax_tl.set_xlabel("time (units)", color="#a1a1aa")
    ax_tl.set_ylabel("", color="#a1a1aa")
    ax_tl.set_yticks([])
    ax_tl.set_ylim(-1.1, 0.9)
    ax_tl.tick_params(axis="x", colors="#a1a1aa")
    for sp in ax_tl.spines.values():
        sp.set_color("#27272a")
    conf = f"  |  confidence {confidence:.3f}" if confidence is not None else ""
    ax_tl.set_title(
        f"Kill-chain timeline  -  {window.entity}  win#{window.window_idx}"
        f"  |  label={'CAMPAIGN' if window.label else 'benign'}{conf}",
        color="#e4e4e7", fontsize=11, fontfamily="monospace", loc="left",
    )

    # ---- interaction graph ----------------------------------------------
    G = build_window_graph(evs)
    pos = nx.spring_layout(G, seed=3, k=0.6)
    node_stage = {e["entity"]: _stage_of(e) for e in evs}
    colors = []
    sizes = []
    for n in G.nodes():
        if n == window.entity:
            colors.append(EMERALD)
            sizes.append(900)
        else:
            colors.append("#3f3f46")
            sizes.append(420)
    nx.draw_networkx_edges(
        G, pos, ax=ax_g, edge_color="#3f3f46", alpha=0.7, width=1.0,
        arrows=True, arrowstyle="-|>", arrowsize=9,
    )
    nx.draw_networkx_nodes(G, pos, ax=ax_g, node_color=colors, node_size=sizes,
                           edgecolors="white", linewidths=0.8)
    nx.draw_networkx_labels(
        G, pos, ax=ax_g, font_size=7, font_color="#d4d4d8", font_family="monospace"
    )
    # ring color = worst stage found on entity's events
    if window.entity in G:
        ring = STAGE_COLORS[node_stage.get(window.entity, 3)]
        ax_g.scatter(*pos[window.entity], s=sizes[list(G.nodes()).index(window.entity)],
                     facecolors="none", edgecolors=ring, linewidths=3.0)
    ax_g.set_facecolor("#09090b")
    ax_g.axis("off")
    ax_g.set_title("Temporal entity interaction graph", color="#e4e4e7",
                   fontsize=11, fontfamily="monospace", loc="left")
    fig.tight_layout()
    return fig


def plot_fp_reduction(comparison: Dict[str, object]) -> "plt.Figure":
    """Stacked bar: FP/TP alerts raised by naive vs composite chain detector."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#030303")
    ax.set_facecolor("#09090b")

    naive_tp = comparison["naive_tp_windows"]
    naive_fp = comparison["naive_fp_windows"]
    chain_tp = comparison["chain_tp_windows"]
    chain_fp = comparison["chain_fp_windows"]

    cats = ["Naive\n(3 separate alerts)", "Chain detector\n(composite alerts)"]
    tp = [naive_tp, chain_tp]
    fp = [naive_fp, chain_fp]
    totals = [naive_tp + naive_fp, chain_tp + chain_fp]

    x = np.arange(2)
    b1 = ax.bar(x, tp, color=EMERALD, width=0.5, label="true positive")
    b2 = ax.bar(x, fp, bottom=tp, color=RED, width=0.5, label="false positive")
    for xi, (t, f) in enumerate(zip(tp, fp)):
        ax.text(xi, t + f + 0.4, f"{int(t + f)} alerts", ha="center",
                color="#e4e4e7", fontsize=10, fontfamily="monospace")

    fp_red = comparison.get("fp_reduction")
    vol_red = comparison.get("alert_volume_reduction")
    sub = []
    if fp_red is not None:
        sub.append(f"FP reduction {fp_red * 100:.1f}%")
    if vol_red is not None:
        sub.append(f"alert-volume reduction {vol_red * 100:.1f}%")
    ax.set_title("False-positive reduction: naive vs chain detector", color="#e4e4e7",
                 fontsize=12, fontfamily="monospace", loc="left")
    ax.text(0.01, 0.97, "  |  ".join(sub), transform=ax.transAxes,
            va="top", color="#10b981", fontsize=9, fontfamily="monospace")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, color="#d4d4d8", fontsize=9)
    ax.set_ylabel("window-level alerts", color="#a1a1aa")
    ax.tick_params(axis="y", colors="#a1a1aa")
    for sp in ax.spines.values():
        sp.set_color("#27272a")
    ax.legend(frameon=False, labelcolor="#d4d4d8", loc="upper right")
    fig.tight_layout()
    return fig


def plot_pr_curve(
    y_true: np.ndarray,
    rf_score: np.ndarray,
    lstm_score: Optional[np.ndarray],
    naive_pos: List[int],
) -> "plt.Figure":
    """Precision-recall: chain detector vs the naive operating point."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.patch.set_facecolor("#030303")
    ax.set_facecolor("#09090b")

    def _curve(score, color, label):
        pr, rec, _ = precision_recall_curve(y_true, score)
        ax.plot(rec, pr, color=color, lw=2.2, label=label)

    _curve(rf_score, EMERALD, "Chain detector (RandomForest)")
    if lstm_score is not None:
        _curve(lstm_score, PURPLE, "Chain detector (LSTM, optional)")
    baseline = float((y_true == 1).mean()) if len(y_true) else 0.0
    ax.plot([0, 1], [baseline, baseline], "--", color="#52525b", lw=1.2,
            label=f"no-skill baseline (prev={baseline:.3f})")

    nv = np.asarray(naive_pos, dtype=int)
    np_ = precision_score(y_true, nv, zero_division=0)
    nr_ = recall_score(y_true, nv, zero_division=0)
    ax.scatter(nr_, np_, color=RED, s=90, zorder=5, label="Naive (3 alerts)",
               edgecolors="white", linewidths=1.0)

    ax.set_xlabel("recall", color="#a1a1aa")
    ax.set_ylabel("precision", color="#a1a1aa")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.tick_params(colors="#a1a1aa")
    for sp in ax.spines.values():
        sp.set_color("#27272a")
    ax.set_title("Chain-level precision-recall", color="#e4e4e7",
                 fontsize=12, fontfamily="monospace", loc="left")
    ax.legend(frameon=False, labelcolor="#d4d4d8", loc="best")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Results writing
# ---------------------------------------------------------------------------

def save_figure(fig, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="#030303", bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def write_metrics(
    out_dir: str,
    summary: Dict[str, object],
    comparison: Dict[str, object],
    y_true: np.ndarray,
    rf_score: np.ndarray,
    lstm_score: Optional[np.ndarray],
    lstm_info: Optional[dict],
    seed: int,
    config: dict,
    wall_seconds: float,
    feature_names: List[str],
    importances: Optional[np.ndarray],
) -> str:
    """Write results/metrics.md (REAL numbers) and results/metrics.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def pct(x):
        return "n/a" if x is None else f"{float(x) * 100:.1f}%"

    lines = []
    lines.append("# Multi-Stage Attack Chain Detection - Results")
    lines.append("")
    lines.append(f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
                 f"| seed={seed} | wall time {wall_seconds:.1f}s_")
    lines.append("")
    lines.append(f"Dataset config: {config.get('n_entities', '?')} entities, "
                 f"{config.get('windows_per_entity', '?')} windows/entity of "
                 f"{config.get('window_size', '?')} time-units.")
    lines.append("")

    lines.append("## 1. Dataset")
    lines.append("")
    lines.append(f"- events generated: **{summary.get('n_events', '?')}**")
    lines.append(f"- windows: **{summary.get('n_windows', '?')}** "
                 f"(train {summary.get('n_train', '?')} / test {summary.get('n_test', '?')})")
    lines.append(f"- windows containing a complete kill-chain: "
                 f"**{summary.get('n_positive_windows', '?')}** "
                 f"({summary.get('positive_frac', 0.0) * 100:.1f}%)")
    lines.append(f"- ground-truth complete kill-chains: **{summary.get('n_chains', '?')}**")
    lines.append("")

    lines.append("## 2. Chain-level detection (test windows)")
    lines.append("")
    lines.append("| model | precision | recall | F1 | avg precision | ROC-AUC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in ("rf", "gb", "lstm"):
        m = summary.get(f"model_{name}")
        if not m:
            continue
        lbl = {"rf": "Chain detector (RandomForest)",
               "gb": "Chain detector (GradientBoosting)",
               "lstm": "Chain detector (LSTM - optional)"}[name]
        lines.append(
            f"| {lbl} | {m.get('precision', 0):.3f} | {m.get('recall', 0):.3f} | "
            f"{m.get('f1', 0):.3f} | {m.get('average_precision', 0):.3f} | "
            f"{m.get('roc_auc', 0):.3f} |"
        )
    lines.append("")

    if lstm_info:
        lines.append(f"LSTM path: trained {lstm_info.get('epochs', '?')} epochs, "
                     f"{lstm_info.get('train_time_s', '?')}s CPU "
                     f"(threshold {lstm_info.get('threshold', 0.5):.3f}; "
                     f"secondary/optional).")
        lines.append("")

    lines.append("## 3. False-positive reduction vs the naive 3-alert baseline")
    lines.append("")
    lines.append("| metric | naive (3 alerts) | chain detector |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| window-level precision | {comparison['naive']['precision']:.3f} | "
                 f"{comparison['chain']['precision']:.3f} |")
    lines.append(f"| window-level recall | {comparison['naive']['recall']:.3f} | "
                 f"{comparison['chain']['recall']:.3f} |")
    lines.append(f"| window-level F1 | {comparison['naive']['f1']:.3f} | "
                 f"{comparison['chain']['f1']:.3f} |")
    lines.append(f"| alerts raised | {comparison['naive_alert_count']} | "
                 f"{comparison['chain_alert_count']} |")
    lines.append(f"| false positives | {comparison['naive_fp_events']} events / "
                 f"{comparison['naive_fp_windows']} windows | "
                 f"{comparison['chain_fp_windows']} windows |")
    lines.append(f"| **FP reduction** | | **{pct(comparison.get('fp_reduction'))}** |")
    lines.append(f"| **Alert-volume reduction** | | **{pct(comparison.get('alert_volume_reduction'))}** |")
    lines.append("")
    lines.append("FP reduction = 1 - (chain-detector FP windows / naive FP windows). "
                 "Alert-volume reduction = 1 - (composite alerts / naive per-detector "
                 "alerts).  Both measured on the **test** split; the naive baseline "
                 "also fires on isolated non-chain events (its event-level FP count is "
                 "reported as `false positives` in the table).")
    lines.append("")

    lines.append("## 4. Composite campaign alerts (example, test split)")
    lines.append("")
    alerts = summary.get("example_alerts", [])
    if alerts:
        lines.append("| alert | entity | window | confidence | stages found | chain order |")
        lines.append("| --- | --- | ---: | ---: | --- | --- |")
        for a in alerts[:8]:
            lines.append(
                f"| #{a['alert_id']} | {a['entity']} | {a['window_idx']} | "
                f"{a['confidence']:.3f} | {','.join(a['stages_found'])} | "
                f"{'yes' if a['chain_order'] else 'no'} |"
            )
        lines.append("")
    else:
        lines.append("_No composite alerts raised above threshold on the test split._")
        lines.append("")

    lines.append("## 5. Top sequence features (RandomForest importances)")
    lines.append("")
    if importances is not None and len(importances):
        order = np.argsort(importances)[::-1][:8]
        for idx in order:
            lines.append(f"- `{feature_names[idx]}` : {importances[idx]:.3f}")
    lines.append("")
    lines.append("## 6. Figures")
    lines.append("")
    lines.append("| figure | file |")
    lines.append("| --- | --- |")
    lines.append("| Kill-chain timeline + entity graph | `figures/killchain_timeline.png` |")
    lines.append("| False-positive reduction | `figures/fp_reduction.png` |")
    lines.append("| Chain-level precision-recall | `figures/pr_curve.png` |")

    md = "\n".join(lines)
    (out / "metrics.md").write_text(md, encoding="utf-8")

    json_payload = {
        "generated": datetime.now().isoformat(),
        "seed": seed,
        "config": config,
        "summary": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                    for k, v in summary.items()},
        "comparison": comparison,
        "chain_threshold": summary.get("chain_threshold"),
        "naive_thresholds": {"insider": 0.75, "anomaly": 0.80},
    }
    (out / "metrics.json").write_text(json.dumps(json_payload, indent=2, default=str),
                                      encoding="utf-8")
    return md
