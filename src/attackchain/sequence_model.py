"""Sequence chain classifier (sklearn primary, torch LSTM optional).

Feature engineering per entity-window:

  * ordered stage n-gram indicators (recon-before-lateral-before-exfil, the
    canonical kill-chain signature)
  * stage counts / presence
  * detector score statistics over the window (IDS alerts, insider scores,
    anomaly scores - mean / max / p95, high-score counts)
  * temporal structure (span, mean/min inter-event gap)
  * graph centrality of the entity (degree / betweenness / peers) from the
    temporal event graph

Primary model:  RandomForest (also trains a GradientBoosting for comparison).
Optional model: a small packed-padded torch LSTM (secondary, few epochs).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .event_stream import Window
from . import graph as graph_mod

INSIDER_HI = 0.75
ANOMALY_HI = 0.80


def _has_ordered(seq: List[int], target: List[int]) -> int:
    """Greedy subsequence match: does ``target`` appear in-order in ``seq``?"""
    idx = 0
    for s in seq:
        if s == target[idx]:
            idx += 1
            if idx == len(target):
                return 1
    return 0


def _pct(seq: List[float], q: float) -> float:
    if not seq:
        return 0.0
    return float(np.percentile(np.asarray(seq), q))


def build_features(windows: List[Window]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return (X, y, feature_names) for a list of windows."""
    X: List[List[float]] = []
    y: List[int] = []

    for w in windows:
        evs = sorted(w.events, key=lambda e: e["ts"])
        stages = [int(e["stage"]) for e in evs]

        insiders = [float(e["insider_score"]) for e in evs]
        anomalies = [float(e["anomaly_score"]) for e in evs]
        ids_alert = [int(e["ids_alert"]) for e in evs]
        ts = [float(e["ts"]) for e in evs]
        gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)] or [0.0]

        stage_counts = [float(stages.count(s)) for s in range(4)]
        stage_present = [1.0 if stages.count(s) else 0.0 for s in range(4)]

        lateral_ins = [insiders[i] for i, s in enumerate(stages) if s == 1]
        exfil_anom = [anomalies[i] for i, s in enumerate(stages) if s == 2]

        feats: List[float] = [
            # stage presence / counts
            *stage_present,
            *stage_counts,
            # ordered kill-chain n-grams
            _has_ordered(stages, [0, 1]),
            _has_ordered(stages, [1, 2]),
            _has_ordered(stages, [0, 2]),
            _has_ordered(stages, [0, 1, 2]),
            # detector stats
            float(sum(ids_alert)),
            float(np.mean(ids_alert)) if ids_alert else 0.0,
            float(np.mean(insiders)) if insiders else 0.0,
            float(np.max(insiders)) if insiders else 0.0,
            _pct(insiders, 95),
            float(np.mean(anomalies)) if anomalies else 0.0,
            float(np.max(anomalies)) if anomalies else 0.0,
            _pct(anomalies, 95),
            float(np.max(lateral_ins)) if lateral_ins else 0.0,
            float(np.max(exfil_anom)) if exfil_anom else 0.0,
            float(sum(1 for a in insiders if a > INSIDER_HI)),
            float(sum(1 for a in anomalies if a > ANOMALY_HI)),
            # temporal structure
            float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
            float(np.mean(gaps)),
            float(np.min(gaps)),
            float(len(evs)),
        ]

        # graph centrality features
        gfeats = graph_mod.window_graph_features(evs, w.entity)
        feats += [float(gfeats[k]) for k in [
            "graph_nodes", "graph_edges", "entity_degree", "entity_peers",
            "entity_degree_cent", "entity_betweenness", "graph_density",
        ]]

        X.append(feats)
        y.append(int(w.label))

    names = [
        *(f"stage_present_{s}" for s in range(4)),
        *(f"stage_count_{s}" for s in range(4)),
        "ordered_01", "ordered_12", "ordered_02", "ordered_012",
        "n_ids_alert", "mean_ids_alert",
        "mean_insider", "max_insider", "p95_insider",
        "mean_anomaly", "max_anomaly", "p95_anomaly",
        "max_insider_lateral", "max_anomaly_exfil",
        "n_insider_hi", "n_anomaly_hi",
        "time_span", "mean_gap", "min_gap", "n_events",
        "graph_nodes", "graph_edges", "entity_degree", "entity_peers",
        "entity_degree_cent", "entity_betweenness", "graph_density",
    ]
    assert len(names) == len(X[0]) if X else True
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), names


def split_by_entity(windows: List[Window], test_size: float = 0.30, seed: int = 0):
    """Stratified train/test split at the *entity* level (no leakage)."""
    entities = sorted({w.entity for w in windows})
    labels = []
    for e in entities:
        labels.append(1 if any(w.entity == e and w.label == 1 for w in windows) else 0)
    tr_ents, te_ents = train_test_split(
        entities, test_size=test_size, random_state=seed, stratify=labels
    )
    tr_set, te_set = set(tr_ents), set(te_ents)
    train_windows = [w for w in windows if w.entity in tr_set]
    test_windows = [w for w in windows if w.entity in te_set]
    return train_windows, test_windows


class ChainClassifier:
    """Primary chain-vs-not classifier (scikit-learn)."""

    def __init__(self, kind: str = "rf", seed: int = 0):
        self.kind = kind
        self.seed = seed
        if kind == "rf":
            self.model = RandomForestClassifier(
                n_estimators=250, random_state=seed, class_weight="balanced",
                max_depth=8, min_samples_leaf=1,
            )
        else:
            self.model = GradientBoostingClassifier(
                n_estimators=180, learning_rate=0.06, max_depth=3,
                random_state=seed, subsample=0.9,
            )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def feature_importances(self):
        try:
            return self.model.feature_importances_
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Optional torch LSTM path (secondary).  If torch is missing this degrades
# gracefully to ``None`` and the pipeline simply reports the sklearn path.
# ---------------------------------------------------------------------------

def build_sequences(windows: List[Window], max_len: int = 16) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-event feature vectors: [ids_alert, insider, anomaly, stage one-hot x4].

    Returns (X_padded (N, max_len, 7), lengths (N,), y (N,)).
    """
    N = len(windows)
    X = np.zeros((N, max_len, 7), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int64)
    y = np.zeros((N,), dtype=np.int64)
    for i, w in enumerate(windows):
        evs = sorted(w.events, key=lambda e: e["ts"])[:max_len]
        lengths[i] = len(evs)
        for j, e in enumerate(evs):
            s = int(e["stage"])
            oh = np.zeros(4, dtype=np.float32)
            oh[s] = 1.0
            X[i, j] = np.array([
                float(e["ids_alert"]), float(e["insider_score"]),
                float(e["anomaly_score"]),
            ] + oh.tolist(), dtype=np.float32)
        y[i] = int(w.label)
    return X, lengths, y


def train_lstm(
    X: np.ndarray, lengths: np.ndarray, y: np.ndarray,
    epochs: int = 4, hidden: int = 16, batch_size: int = 16, lr: float = 1e-2,
) -> "Optional[object]":
    """Train a tiny packed-padded LSTM. Returns the model or None if torch
    is unavailable. Intended as a small, fast secondary baseline."""
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover
        print(f"[sequence_model] torch unavailable ({exc}); skipping LSTM path.")
        return None

    torch.manual_seed(0)

    class ChainLSTM(nn.Module):
        def __init__(self, in_dim=7, hidden=16, layers=1):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True)
            self.fc = nn.Linear(hidden, 1)

        def forward(self, x, lens):
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lens.cpu(), batch_first=True, enforce_sorted=False
            )
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
            idx = (lens - 1).clamp(min=0).unsqueeze(1).unsqueeze(2).expand(-1, -1, out.size(2))
            last = out.gather(1, idx).squeeze(1)
            return self.fc(last).squeeze(1)

    model = ChainLSTM(in_dim=7, hidden=hidden, layers=1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    N = X.shape[0]
    model.train()
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            xb = torch.tensor(X[idx], dtype=torch.float32)
            lb = torch.tensor(lengths[idx], dtype=torch.long)
            yb = torch.tensor(y[idx], dtype=torch.float32)
            opt.zero_grad()
            logits = model(xb, lb)
            loss = bce(logits, yb)
            loss.backward()
            opt.step()
    model.eval()
    model.train_time_s = time.time() - t0
    model.epochs = epochs
    return model


def lstm_predict_proba(model, X: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    with torch.no_grad():
        xb = torch.tensor(X, dtype=torch.float32)
        lb = torch.tensor(lengths, dtype=torch.long)
        logits = model(xb, lb)
        probs = torch.sigmoid(logits).numpy()
    return probs.astype(float)


def eval_scores(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """Threshold-free evaluation metrics."""
    if y_score is None or len(y_score) == 0:
        return {}
    pr, rec, thr = precision_recall_curve(y_true, y_score)
    best_idx = int(np.argmax([2 * r * p / (r + p) if (r + p) else 0 for p, r in zip(pr, rec)]))
    out = {
        "average_precision": float(average_precision_score(y_true, y_score)),
    }
    if len(set(y_true.tolist())) > 1:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            out["roc_auc"] = float("nan")
    return out


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float, float, float]:
    """Threshold (and resulting precision/recall/F1) maximizing F1."""
    pr, rec, thr = precision_recall_curve(y_true, y_score)
    best_t, best_f1, best_p, best_r = 0.5, 0.0, 0.0, 0.0
    for p, r, t in zip(pr, rec, thr):
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        if f1 > best_f1:
            best_t, best_f1, best_p, best_r = t, f1, p, r
    return float(best_t), float(best_p), float(best_r), float(best_f1)
