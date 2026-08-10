"""Composite campaign alert logic.

A single entity-window whose sequence matches the kill-chain pattern (recon ->
lateral -> exfil) with corroborating detector scores raises ONE composite
"campaign" alert instead of three isolated per-detector alerts.  This module
also implements the naive baseline: three detectors firing independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .event_stream import Window
from .generator import STAGE_NAMES, ts_to_iso

# Naive per-detector alert thresholds (used by the baseline only)
NAIVE_INSIDER_THR = 0.75
NAIVE_ANOMALY_THR = 0.80


@dataclass
class CampaignAlert:
    """A single composite (chain-level) alert for one entity-window."""

    alert_id: int
    entity: str
    ip: str
    window_idx: int
    t0: float
    t1: float
    confidence: float
    stages_found: List[str] = field(default_factory=list)
    chain_order: bool = False
    graph_peers: int = 0
    source: str = "chain-detector"

    def as_dict(self) -> dict:
        d = dict(
            alert_id=self.alert_id, entity=self.entity, ip=self.ip,
            window_idx=self.window_idx, t0=self.t0, t1=self.t1,
            confidence=round(float(self.confidence), 4),
            stages_found=self.stages_found, chain_order=self.chain_order,
            graph_peers=self.graph_peers, source=self.source,
        )
        d["t0_iso"] = ts_to_iso(self.t0)
        d["t1_iso"] = ts_to_iso(self.t1)
        return d


class ChainDetector:
    """Raises composite campaign alerts from window-level model scores."""

    def __init__(self, model, threshold: float = 0.5, window_size: float = 14.0):
        self.model = model
        self.threshold = float(threshold)
        self.window_size = float(window_size)

    def raise_alerts(self, windows: List[Window], probs: np.ndarray) -> List[CampaignAlert]:
        """Emit a composite alert for every window above ``threshold``."""
        alerts: List[CampaignAlert] = []
        for w, p in zip(windows, probs):
            if p < self.threshold:
                continue
            suspicious = [int(e["stage"]) for e in w.events if int(e["stage"]) in (0, 1, 2)]
            stages_found = sorted({STAGE_NAMES[s] for s in suspicious})
            chain_order = (
                0 in suspicious and 1 in suspicious and 2 in suspicious
                and min(float(e["ts"]) for e in w.events if int(e["stage"]) == 0)
                < min(float(e["ts"]) for e in w.events if int(e["stage"]) == 1)
                < min(float(e["ts"]) for e in w.events if int(e["stage"]) == 2)
            )
            peers = {e.get("peer") for e in w.events if e.get("peer")}
            ip = next((e["ip"] for e in w.events if e.get("ip")), "")
            alerts.append(CampaignAlert(
                alert_id=len(alerts) + 1, entity=w.entity, ip=ip,
                window_idx=w.window_idx, t0=w.t0, t1=w.t1,
                confidence=float(p), stages_found=stages_found,
                chain_order=bool(chain_order), graph_peers=len(peers),
                source="chain-detector",
            ))
        return alerts


@dataclass
class NaiveAlert:
    """One raw alert from a single detector firing independently."""

    event_id: int
    entity: str
    ts: float
    fires: List[str]  # subset of {"ids", "insider", "anomaly"}
    in_chain: bool = False


def naive_detector_alerts(
    df,
    insider_thr: float = NAIVE_INSIDER_THR,
    anomaly_thr: float = NAIVE_ANOMALY_THR,
) -> List[NaiveAlert]:
    """Naive baseline: every detector raises its own alert independently."""
    alerts: List[NaiveAlert] = []
    for row in df.itertuples():
        fires: List[str] = []
        if int(row.ids_alert) == 1:
            fires.append("ids")
        if float(row.insider_score) > insider_thr:
            fires.append("insider")
        if float(row.anomaly_score) > anomaly_thr:
            fires.append("anomaly")
        if fires:
            alerts.append(NaiveAlert(
                event_id=int(row.event_id), entity=row.entity,
                ts=float(row.ts), fires=fires, in_chain=int(row.chain_id) >= 0,
            ))
    return alerts


def naive_window_positives(
    windows: List[Window],
    insider_thr: float = NAIVE_INSIDER_THR,
    anomaly_thr: float = NAIVE_ANOMALY_THR,
) -> List[int]:
    """A window is naive-positive if ANY of the three detectors fired in it."""
    out = []
    for w in windows:
        fired = False
        for e in w.events:
            if int(e["ids_alert"]) == 1:
                fired = True
                break
            if float(e["insider_score"]) > insider_thr:
                fired = True
                break
            if float(e["anomaly_score"]) > anomaly_thr:
                fired = True
                break
        out.append(1 if fired else 0)
    return out
