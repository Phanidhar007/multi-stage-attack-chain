"""Unified event-stream normalization + entity time-windowing.

The three source detectors (IDS, insider-threat, log-anomaly) emit heterogeneous
outputs; this module normalizes them into a single event stream and groups
events into fixed-size windows per entity (user/IP).  Each window becomes the
unit of "campaign" detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .generator import ts_to_iso

EVENT_COLUMNS = [
    "event_id", "entity", "ip", "ts", "stage", "true_stage",
    "ids_alert", "insider_score", "anomaly_score", "chain_id", "peer",
]


@dataclass
class Window:
    """A fixed-size time window of one entity's normalized events."""

    entity: str
    window_idx: int
    t0: float
    t1: float
    events: List[dict] = field(default_factory=list)
    label: int = 0              # 1 if a *complete* kill-chain is inside
    chain_ids: List[int] = field(default_factory=list)

    @property
    def n_events(self) -> int:
        return len(self.events)


def to_dataframe(events: List[dict]) -> pd.DataFrame:
    """Normalize raw event dicts into a tidy DataFrame."""
    if not events:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    df = pd.DataFrame(events)
    for col in EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col in ("entity", "ip", "peer") else (0 if col in ("stage", "true_stage") else "")
    df = df[EVENT_COLUMNS].copy()
    df["ts"] = df["ts"].astype(float)
    df["stage"] = df["stage"].astype(int)
    df["true_stage"] = df["true_stage"].astype(int)
    df["chain_id"] = df["chain_id"].astype(int)
    df["ids_alert"] = df["ids_alert"].astype(int)
    df["insider_score"] = df["insider_score"].astype(float)
    df["anomaly_score"] = df["anomaly_score"].astype(float)
    df = df.sort_values(["entity", "ts"]).reset_index(drop=True)
    return df


def build_windows(
    df: pd.DataFrame,
    window_size: float = 14.0,
    chains: Optional[List[dict]] = None,
) -> List[Window]:
    """Group normalized events into per-entity, fixed-size time windows.

    A window is labelled positive (``label=1``) when it contains every stage of
    a *complete* kill-chain (all of recon, lateral, exfil in order) for its
    entity - i.e. the ground-truth campaign is inside this window.
    """
    chains = chains or []
    complete_chains = [c for c in chains if c.get("complete") and c.get("entity")]

    windows: List[Window] = []
    for entity, g in df.groupby("entity", sort=True):
        rows = g.sort_values("ts").to_dict("records")
        by_win: Dict[int, List[dict]] = {}
        for r in rows:
            idx = int(r["ts"] // window_size)
            by_win.setdefault(idx, []).append(r)
        for idx in sorted(by_win):
            t0 = idx * window_size
            t1 = t0 + window_size
            evs = by_win[idx]
            label = 0
            cids: List[int] = []
            for c in complete_chains:
                if c["entity"] != entity:
                    continue
                if c["start_ts"] >= t0 - 1e-6 and c["end_ts"] <= t1 + 1e-6:
                    if any(e["chain_id"] == c["chain_id"] for e in evs):
                        label = 1
                        cids.append(c["chain_id"])
            windows.append(Window(
                entity=entity, window_idx=idx, t0=t0, t1=t1,
                events=evs, label=int(label), chain_ids=cids,
            ))
    return windows


def window_rows_to_df(events: List[dict]) -> pd.DataFrame:
    """Convert a window's event list into a small DataFrame."""
    return to_dataframe(events)
