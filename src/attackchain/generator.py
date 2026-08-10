"""Synthetic multi-stage attack event stream generator.

Generates per-entity (user/IP) sequences of events tagged with a kill-chain
stage (recon=0, lateral=1, exfil=2, benign=3) plus the outputs of three
independent detectors (``ids_alert``, ``insider_score``, ``anomaly_score``).

The stream mixes, per entity-window:

  * **full kill-chains**  ``recon -> lateral -> exfil`` (ground-truth campaigns)
  * **partial chains**    a missing stage (near-miss, hard negatives)
  * **isolated alerts**   single suspicious events (detector noise / FP source)
  * **pure benign**       ordinary activity

Each stage has its own detector-output profile (with realistic miss / false
positive noise) so no single detector sees the full picture - exactly the
situation that motivates sequence-level correlation.  This simulates what a
labeled multi-stage dataset derived from CICIDS-style scenario labels would
look like, without requiring any download.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

STAGE_RECON = 0
STAGE_LATERAL = 1
STAGE_EXFIL = 2
STAGE_BENIGN = 3

STAGE_NAMES = {0: "recon", 1: "lateral", 2: "exfil", 3: "benign"}
STAGE_LABELS = ["recon", "lateral", "exfil", "benign"]
CHAIN_STAGES = [STAGE_RECON, STAGE_LATERAL, STAGE_EXFIL]

# Epoch used to turn unit timestamps into ISO wall-clock times.
EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def ts_to_iso(ts: float) -> str:
    """Convert a unit timestamp into an ISO-8601 wall clock time."""
    return (EPOCH + timedelta(seconds=float(ts))).isoformat()


# Per-stage detector output profiles.
# ids_p      : probability the IDS raises an alert on this event
# insider    : (detect_p, hi_lo, hi_hi, lo_lo, lo_hi)  detect -> uniform(hi)
#              otherwise uniform(lo); models a detector that is elevated when
#              the event is genuinely suspicious.
# anomaly    : same shape for the log-anomaly detector
PROFILES: Dict[int, dict] = {
    STAGE_RECON: dict(
        ids_p=0.72,
        insider=(0.22, 0.45, 0.75, 0.00, 0.30),
        anomaly=(0.28, 0.45, 0.65, 0.00, 0.28),
    ),
    STAGE_LATERAL: dict(
        ids_p=0.32,
        insider=(0.70, 0.60, 0.95, 0.00, 0.30),
        anomaly=(0.38, 0.45, 0.70, 0.00, 0.32),
    ),
    STAGE_EXFIL: dict(
        ids_p=0.22,
        insider=(0.42, 0.45, 0.70, 0.00, 0.30),
        anomaly=(0.78, 0.70, 0.98, 0.00, 0.35),
    ),
    STAGE_BENIGN: dict(
        ids_p=0.05,
        insider=(0.03, 0.50, 0.75, 0.00, 0.30),
        anomaly=(0.04, 0.50, 0.80, 0.00, 0.30),
    ),
}


@dataclass
class Chain:
    """A (possibly partial) kill-chain placed inside one entity-window."""

    chain_id: int
    entity: str
    window: int
    stages: List[int]  # ordered stages actually present
    start_ts: float
    end_ts: float
    events: List[int] = field(default_factory=list)
    complete: bool = True


def _score(rng: np.random.Generator, prof: tuple) -> float:
    """Sample a detector score from a (detect_p, hi_lo, hi_hi, lo_lo, lo_hi)."""
    detect_p, hi_lo, hi_hi, lo_lo, lo_hi = prof
    if rng.random() < detect_p:
        return float(rng.uniform(hi_lo, hi_hi))
    return float(rng.uniform(lo_lo, lo_hi))


def _observed_stage(
    true_stage: int, rng: np.random.Generator, noise: float
) -> int:
    """Imperfect IDS event classification: the *observed* stage tag differs
    from the true one with probability ``noise`` (missed ~60%, mislabeled as
    another attack stage ~40%).  This makes sequence reconstruction realistic:
    the correlator must combine noisy event types with detector scores."""
    if rng.random() >= noise:
        return int(true_stage)
    if rng.random() < 0.6:
        return STAGE_BENIGN  # missed / unclassified
    if true_stage == STAGE_BENIGN:
        return int(rng.choice([STAGE_RECON, STAGE_EXFIL]))
    others = [s for s in CHAIN_STAGES if s != true_stage]
    return int(rng.choice(others))


def make_event(
    eid: int, entity: str, ip: str, ts: float, true_stage: int,
    chain_id: int, peer: str, rng: np.random.Generator,
    stage_noise: float = 0.15,
) -> dict:
    """Create one unified event row with noisy detector outputs.

    ``stage`` is the *observed* event category (what the unified stream
    carries, with classification noise); ``true_stage`` is the ground truth.
    """
    prof = PROFILES[true_stage]
    ids_alert = 1 if rng.random() < prof["ids_p"] else 0
    insider = _score(rng, prof["insider"])
    anomaly = _score(rng, prof["anomaly"])
    observed = _observed_stage(true_stage, rng, stage_noise)
    return dict(
        event_id=int(eid),
        entity=entity,
        ip=ip,
        ts=round(float(ts), 3),
        stage=int(observed),
        true_stage=int(true_stage),
        ids_alert=int(ids_alert),
        insider_score=round(insider, 4),
        anomaly_score=round(anomaly, 4),
        chain_id=int(chain_id),
        peer=peer,
    )


def generate_stream(
    seed: int = 42,
    n_entities: int = 30,
    windows_per_entity: int = 6,
    window_size: float = 14.0,
    n_campaign: Optional[int] = None,
    n_partial: Optional[int] = None,
    n_noisy: Optional[int] = None,
    stage_noise: float = 0.15,
) -> dict:
    """Generate a synthetic multi-stage attack event stream.

    Returns a dict with ``events`` (list of unified event dicts), ``chains``
    (ground-truth kill-chain records), ``config`` and the epoch used for
    ISO timestamps.  Deterministic for a given ``seed``.
    """
    rng = np.random.default_rng(seed)

    if n_entities < 6:
        raise ValueError("n_entities must be >= 6")
    n_campaign = n_campaign if n_campaign is not None else max(4, int(n_entities * 0.45))
    n_partial = n_partial if n_partial is not None else max(3, int(n_entities * 0.25))
    n_noisy = n_noisy if n_noisy is not None else max(2, int(n_entities * 0.15))
    total = n_campaign + n_partial + n_noisy
    if total > n_entities:
        scale = n_entities / float(total)
        n_campaign = max(2, int(n_campaign * scale))
        n_partial = max(2, int(n_partial * scale))
        n_noisy = max(2, int(n_noisy * scale))
        # re-normalise so we do not overshoot
        n_noisy = max(0, n_entities - n_campaign - n_partial)

    users = [f"user-{i:02d}" for i in range(n_entities)]
    ips = [f"10.0.{1 + (i // 250) % 254}.{1 + (i % 254)}" for i in range(n_entities)]
    profiles = (
        ["campaign"] * n_campaign
        + ["partial"] * n_partial
        + ["noisy"] * n_noisy
        + ["clean"] * (n_entities - n_campaign - n_partial - n_noisy)
    )

    def scenario_for(profile: str) -> str:
        r = rng.random()
        if profile == "campaign":
            if r < 0.60:
                return "full"
            if r < 0.80:
                return "partial"
            return "benign"
        if profile == "partial":
            if r < 0.20:
                return "full"
            if r < 0.70:
                return "partial"
            return "benign"
        if profile == "noisy":
            if r < 0.35:
                return "isolated"
            return "benign"
        return "benign"

    events: List[dict] = []
    chains: List[Chain] = []
    eid = 1
    cid = 1

    for ui, profile in enumerate(profiles):
        entity = users[ui]
        ip = ips[ui]
        peers_pool = [u for u in users if u != entity]
        for w in range(windows_per_entity):
            win_start = float(w * window_size)
            scen = scenario_for(profile)

            # background benign activity in every window
            for _ in range(int(rng.integers(1, 4))):
                ts = win_start + float(rng.uniform(0.0, window_size))
                events.append(make_event(eid, entity, ip, ts, STAGE_BENIGN, -1, "", rng, stage_noise))
                eid += 1

            if scen == "full":
                chain, eid = _make_chain(
                    events, chains, rng, eid, cid, entity, ip, w, win_start,
                    CHAIN_STAGES, complete=True, peers_pool=peers_pool,
                    stage_noise=stage_noise,
                )
                chains.append(chain)
                cid += 1
            elif scen == "partial":
                missing = int(rng.integers(0, 3))
                stages = [s for s in CHAIN_STAGES if s != missing]
                chain, eid = _make_chain(
                    events, chains, rng, eid, cid, entity, ip, w, win_start,
                    stages, complete=False, peers_pool=peers_pool,
                    stage_noise=stage_noise,
                )
                chains.append(chain)
                cid += 1
            elif scen == "isolated":
                stage = int(
                    rng.choice([STAGE_RECON, STAGE_EXFIL, STAGE_LATERAL], p=[0.5, 0.3, 0.2])
                )
                ts = win_start + float(rng.uniform(0.0, window_size))
                events.append(make_event(eid, entity, ip, ts, stage, -1, "", rng, stage_noise))
                eid += 1

    events.sort(key=lambda e: e["ts"])
    for i, ev in enumerate(events):
        ev["event_id"] = i + 1

    return {
        "events": events,
        "chains": [asdict(c) for c in chains],
        "config": {
            "seed": int(seed),
            "n_entities": int(n_entities),
            "windows_per_entity": int(windows_per_entity),
            "window_size": float(window_size),
            "n_campaign": int(n_campaign),
            "n_partial": int(n_partial),
            "n_noisy": int(n_noisy),
            "stage_noise": float(stage_noise),
        },
        "epoch": EPOCH.isoformat(),
    }


def _make_chain(
    events: List[dict],
    chains: List[Chain],
    rng: np.random.Generator,
    eid: int,
    cid: int,
    entity: str,
    ip: str,
    w: int,
    win_start: float,
    stages: List[int],
    complete: bool,
    peers_pool: List[str],
    stage_noise: float = 0.15,
) -> tuple:
    """Create the ordered stage events of a (partial) kill-chain."""
    ts = win_start + float(rng.uniform(0.2, 1.0))
    ts_list: List[float] = []
    for i, s in enumerate(stages):
        if i > 0:
            ts += float(rng.uniform(1.0, 3.5))
        ts_list.append(ts)
    if ts_list[-1] > win_start + 13.0:
        shift = win_start + 13.0 - ts_list[-1]
        ts_list = [t + shift for t in ts_list]

    event_ids: List[int] = []
    for s, t in zip(stages, ts_list):
        peer = ""
        if s != STAGE_RECON and peers_pool and rng.random() < 0.6:
            peer = str(rng.choice(peers_pool))
        ev = make_event(eid, entity, ip, t, s, cid, peer, rng, stage_noise)
        events.append(ev)
        event_ids.append(ev["event_id"])
        eid += 1

    chain = Chain(
        chain_id=cid, entity=entity, window=w, stages=stages,
        start_ts=ts_list[0], end_ts=ts_list[-1], events=event_ids,
        complete=complete,
    )
    return chain, eid


def save_stream(stream: dict, events_path: str, chains_path: str) -> None:
    """Persist a generated stream to disk (CSV events + JSON chains)."""
    import pandas as pd

    events_path = Path(events_path)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stream["events"]).to_csv(events_path, index=False)
    chains_path = Path(chains_path)
    chains_path.parent.mkdir(parents=True, exist_ok=True)
    chains_path.write_text(json.dumps(stream["chains"], indent=2))


def load_stream(events_path: str, chains_path: str, config_path: Optional[str] = None) -> dict:
    """Load a persisted stream back from disk."""
    import pandas as pd

    events = pd.read_csv(events_path).to_dict("records")
    chains = json.loads(Path(chains_path).read_text())
    config = {}
    if config_path:
        config = json.loads(Path(config_path).read_text())
    epoch = config.get("epoch", EPOCH.isoformat())
    return {"events": events, "chains": chains, "config": config, "epoch": epoch}
