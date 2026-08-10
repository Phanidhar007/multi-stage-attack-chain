"""LOCAL Streamlit demo for Multi-Stage Attack Chain Detection (AI Shield theme).

Run locally only:
    streamlit run demo/app.py

Shows (1) kill-chain reconstruction timeline + temporal entity graph,
(2) composite campaign alert panel, (3) FP-reduction / precision-recall
metrics measured by scripts/run_pipeline.py (falling back to a live
recomputed mini pipeline if results/ is absent).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib

matplotlib.use("Agg")

from attackchain import detector as detector_mod
from attackchain import evaluate as ev
from attackchain import generator as gen
from attackchain.event_stream import build_windows, to_dataframe
from attackchain.sequence_model import (
    ChainClassifier,
    best_f1_threshold,
    build_features,
    split_by_entity,
)

st.set_page_config(page_title="AI Shield · Kill-Chain Correlator", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
:root {
  --bg: #030303; --card: #09090b; --card-95: rgba(9,9,11,.95);
  --border: #18181b; --border-strong: #27272a;
  --emerald-400: #34d399; --emerald-500: #10b981;
  --purple-400: #c084fc; --cyan-500: #06b6d2;
  --red-400: #f87171; --red-500: #ef4444; --amber-400: #fbbf24;
  --text: #ffffff; --text-2: #d4d4d8; --text-3: #a1a1aa; --text-4: #71717a; --text-5: #52525b;
  --font-heading: "Space Grotesk", sans-serif;
  --font-body: "Plus Jakarta Sans", sans-serif;
  --font-mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  --glow: 0 0 15px rgba(16,185,129,.3);
}
* { box-sizing: border-box; }
html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg) !important; color: var(--text) !important;
  font-family: var(--font-body) !important; line-height: 1.6;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { right: 2rem; }
.block-container { padding-top: 0.5rem !important; max-width: 1200px; }
h1,h2,h3,h4 { font-family: var(--font-heading); letter-spacing: -0.02em; }
.grad-title { background: linear-gradient(135deg,#fff,#f4f4f5 50%,#a1a1aa);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.grad-accent { background: linear-gradient(90deg,#34d399,#5eead4,#06b6d2);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.nav { position: sticky; top:0; z-index:10; background: rgba(3,3,3,.85);
       backdrop-filter: blur(12px); border-bottom: 1px solid rgba(255,255,255,.05); }
.nav-inner { max-width:1200px; margin:0 auto; padding:.8rem 1.5rem; display:flex;
             align-items:center; justify-content:space-between; }
.brand { display:flex; align-items:center; gap:10px; font-family: var(--font-heading);
         font-weight:700; font-size:1.05rem; }
.brand .dot { width:10px; height:10px; border-radius:50%; background: var(--emerald-400);
              box-shadow: 0 0 10px var(--emerald-500); }
.pill { display:inline-flex; align-items:center; gap:8px; padding:8px 16px; border-radius:9999px;
        background: rgba(24,24,27,.6); border:1px solid var(--border-strong); color: var(--text-3);
        font-family: var(--font-mono); font-size:12px; text-decoration:none; transition: all .15s; }
.card { border-radius:16px; border:1px solid var(--border); background: var(--card-95);
        box-shadow: 0 20px 50px rgba(0,0,0,.85); padding: 20px; margin-bottom: 16px; }
.console { border-radius: 24px; border: 1px solid rgba(39,39,42,.8); background: rgba(9,9,11,.9);
           box-shadow: 0 30px 60px -15px rgba(0,0,0,.9), inset 0 1px 0 rgba(255,255,255,.05); }
.grid { display:grid; gap:16px; }
.grid-2 { grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }
.grid-3 { grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
.stat-card { padding:20px; border-radius:16px; border:1px solid var(--border);
  background: var(--card-95); box-shadow:0 8px 30px rgba(0,0,0,.8); }
.stat-card .label { font-family: var(--font-mono); font-size:10px; color: var(--text-4);
  letter-spacing:.12em; text-transform:uppercase; margin-bottom:4px; }
.stat-card .value { font-family: var(--font-mono); font-size:24px; font-weight:800; }
.stat-card .value.green { color: var(--emerald-400); }
.stat-card .value.purple { color: var(--purple-400); }
.badge { font-family: var(--font-mono); font-size:9px; font-weight:700; text-transform:uppercase;
  padding:3px 8px; border-radius:4px; background: rgba(16,185,129,.1); color: var(--emerald-400);
  letter-spacing:.08em; display:inline-block; margin-right:4px; }
.badge.danger { background: rgba(239,68,68,.1); color: var(--red-400); }
.badge.warn { background: rgba(245,158,11,.1); color: var(--amber-400); }
.badge.purple { background: rgba(192,132,252,.1); color: var(--purple-400); }
.badge.cyan { background: rgba(6,182,212,.1); color: var(--cyan-500); }
.badge.gray { background: rgba(113,113,122,.1); color: var(--text-3); }
.dot { width:8px; height:8px; border-radius:50%; background: var(--emerald-400);
  box-shadow: 0 0 10px var(--emerald-500); display:inline-block; }
.mono { font-family: var(--font-mono); }
.muted { color: var(--text-3); }
.section-label { font-family: var(--font-mono); font-size:11px; color: var(--emerald-400);
  letter-spacing:.15em; text-transform:uppercase; margin-bottom: 6px; display:block; }
table { width:100%; border-collapse: collapse; font-size: 13px; }
th { font-family: var(--font-mono); font-size:10px; letter-spacing:.1em; text-transform:uppercase;
  color: var(--text-4); text-align:left; padding: 8px 10px; border-bottom: 1px solid var(--border-strong); }
td { padding: 8px 10px; border-bottom: 1px solid var(--border); color: var(--text-2); }
pre { background: rgba(0,0,0,.5); border:1px solid var(--border); border-radius:12px; padding:14px;
  overflow:auto; font-family: var(--font-mono); font-size:12px; color: var(--text-2); }
.footer { border-top: 1px solid rgba(255,255,255,.05); padding: 2rem 1.5rem; text-align:center;
  color: var(--text-4); font-size: 13px; }
a { color: var(--emerald-400); text-decoration: none; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def pct(x):
    return "n/a" if x is None else f"{float(x) * 100:.1f}%"


def load_real_results() -> dict:
    p = REPO / "results" / "metrics.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@st.cache_resource(show_spinner=False)
def live_mini_pipeline(seed: int = 123):
    """Small freshly-generated dataset so the demo is self-contained."""
    stream = gen.generate_stream(seed=seed, n_entities=16, windows_per_entity=4)
    df = to_dataframe(stream["events"])
    windows = build_windows(df, stream["config"]["window_size"], stream["chains"])
    train_w, test_w = split_by_entity(windows, test_size=0.30, seed=seed)
    Xtr, ytr, names = build_features(train_w)
    Xte, yte, _ = build_features(test_w)
    rf = ChainClassifier("rf", seed=seed).fit(Xtr, ytr)
    rf_score = rf.predict_proba(Xte)
    thr, _, _, _ = best_f1_threshold(yte, rf_score)
    naive_alerts = detector_mod.naive_detector_alerts(df)
    naive_pos = detector_mod.naive_window_positives(windows)
    te = {w.entity for w in test_w}
    naive_pos_test = [naive_pos[windows.index(w)] for w in test_w]
    comparison = ev.compare_to_naive(
        test_w, yte, rf_score, thr, naive_pos_test,
        [a for a in naive_alerts if a.entity in te],
    )
    det = detector_mod.ChainDetector(rf.model, threshold=thr)
    alerts = det.raise_alerts(test_w, rf_score)
    return {
        "stream": stream, "df": df, "windows": windows, "test_w": test_w,
        "yte": yte, "rf_score": rf_score, "threshold": thr, "rf": rf,
        "comparison": comparison, "alerts": alerts,
        "positive_windows": [w for w in windows if w.label == 1],
    }


# --------------------------------------------------------------------------
# chrome
# --------------------------------------------------------------------------

st.markdown(
    '<div class="nav"><div class="nav-inner">'
    '<div class="brand"><span class="dot"></span>AI SHIELD · KILL-CHAIN CORRELATOR</div>'
    '<a class="pill" href="https://github.com/Phanidhar007/multi-stage-attack-chain" target="_blank">'
    'GitHub ↗</a></div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div style="padding:2rem 1.5rem 0.5rem; max-width:1200px; margin:0 auto;">'
    '<span class="section-label">Multi-Stage Attack Chain Detection</span>'
    '<h1 class="grad-title" style="font-size:2.4rem; margin:0 0 .5rem;">'
    'Recon → Lateral → Exfiltration<br>'
    '<span class="grad-accent">one composite alert, not three needles</span></h1>'
    '<p class="muted" style="max-width:860px;">IDS, insider-threat and log-anomaly '
    'outputs are correlated over a time window per user/IP, a temporal sequence '
    'and graph is built, and the entity is scored on whether the observed pattern '
    'matches a known kill-chain. When it does, a single campaign alert fires '
    'instead of three isolated ones.</p></div>',
    unsafe_allow_html=True,
)

real = load_real_results()
live = live_mini_pipeline()

# --------------------------------------------------------------------------
# 1. dataset strip
# --------------------------------------------------------------------------

if real is not None:
    cfg = real.get("config", {})
    summary = real.get("summary", {})
    src = "measured by <b>scripts/run_pipeline.py</b> (seed " + str(real.get("seed")) + ")"
else:
    cfg = live["stream"]["config"]
    summary = {
        "n_events": len(live["stream"]["events"]),
        "n_windows": len(live["windows"]),
        "n_positive_windows": sum(w.label for w in live["windows"]),
    }
    src = "live recomputed mini dataset (seed 123)"

st.markdown('<div style="padding:0 1.5rem; max-width:1200px; margin:0 auto;">'
            '<div class="console card"><div class="grid grid-3">', unsafe_allow_html=True)
for label, value, color in [
    ("Events in stream", str(summary.get("n_events", "?")), ""),
    ("Windows", f"{summary.get('n_windows', '?')}  "
     f"<span class='muted' style='font-size:12px'>campaign+ {summary.get('n_positive_windows','?')}</span>", ""),
    ("Entities", str(cfg.get("n_entities", "?")), ""),
]:
    st.markdown(f'<div class="stat-card"><div class="label">{label}</div>'
                f'<div class="value {color}">{value}</div></div>', unsafe_allow_html=True)
st.markdown('</div>'
            f'<p class="mono muted" style="margin:12px 0 0; font-size:11px;">source: {src} · '
            'window_size=' + str(cfg.get("window_size")) + ' · stage_noise=' + str(cfg.get("stage_noise")) + '</p>'
            '</div></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# 2. kill-chain timeline
# --------------------------------------------------------------------------

st.markdown('<div style="padding:0 1.5rem; max-width:1200px; margin:0 auto;">'
            '<span class="section-label">01 · Kill-Chain Reconstruction</span>'
            '<div class="console card">', unsafe_allow_html=True)

pos = live["positive_windows"]
if pos:
    labels = [f"{w.entity} · win#{w.window_idx} · {len(w.events)} events" for w in pos]
    choice = st.selectbox("Select a campaign window to reconstruct", labels)
    w = pos[labels.index(choice)]
    w_feats, _, _ = build_features([w])
    w_conf = float(live["rf"].predict_proba(w_feats)[0])
    st.markdown(
        '<span class="mono muted" style="font-size:11px;">event nodes colored by '
        '<b>observed stage</b> (recon <span style="color:#06b6d4">■</span> · lateral '
        '<span style="color:#fbbf24">■</span> · exfil <span style="color:#ef4444">■</span> · '
        'benign <span style="color:#52525b">■</span>), node size ∝ detector score, '
        'right panel = temporal interaction graph.</span>',
        unsafe_allow_html=True,
    )
    st.pyplot(ev.plot_timeline(w, confidence=w_conf), width="stretch")
else:
    st.markdown('<p class="muted">No campaign windows in the live mini dataset.</p>',
                unsafe_allow_html=True)
st.markdown('</div></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# 3. composite campaign alert panel
# --------------------------------------------------------------------------

st.markdown('<div style="padding:0 1.5rem; max-width:1200px; margin:0 auto;">'
            '<span class="section-label">02 · Composite Campaign Alerts</span>'
            '<div class="console card">', unsafe_allow_html=True)

if real is not None and real.get("summary", {}).get("example_alerts"):
    alerts = real["summary"]["example_alerts"][:6]
    conf_thr = real.get("chain_threshold", 0.5)
else:
    alerts = [a.as_dict() for a in live["alerts"]][:6]
    conf_thr = live.get("threshold", 0.5)

if alerts:
    cols = st.columns(2)
    for i, a in enumerate(alerts):
        badges = "".join(
            f'<span class="badge {cl}">{s}</span>'
            for s, cl in [
                ("recon", "cyan"), ("lateral", "warn"), ("exfil", "danger"),
            ] if s in a.get("stages_found", [])
        )
        order = '<span class="badge" style="color:#10b981">ordered ✓</span>' \
            if a.get("chain_order") else '<span class="badge gray">partial</span>'
        conf = float(a.get("confidence", 0.0))
        pct_ = f"{conf * 100:.1f}%"
        with cols[i % 2]:
            st.markdown(
                f'<div class="stat-card"><div class="label">campaign alert #{a.get("alert_id")} · '
                f'{a.get("entity")} · win {a.get("window_idx")} · {a.get("t0_iso")}</div>'
                f'<div class="value green">{pct_}</div>'
                f'<div style="margin-top:8px;">{badges} {order}</div>'
                f'<div class="mono muted" style="margin-top:6px; font-size:11px;">'
                f'peers touched: {a.get("graph_peers", 0)} · stages: '
                f'{",".join(a.get("stages_found", [])) or "—"}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown(f'<p class="mono muted" style="font-size:11px; margin-top:4px;">'
                f'confidence ≥ threshold {conf_thr:.3f} raises one composite alert per '
                'entity-window.</p>', unsafe_allow_html=True)
else:
    st.markdown('<p class="muted">No composite alerts above threshold on the test split.</p>',
                unsafe_allow_html=True)
st.markdown('</div></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# 4. metrics
# --------------------------------------------------------------------------

if real is not None:
    comparison = real.get("comparison", {})
    models = {k: real.get("summary", {}).get(f"model_{k}") for k in ("rf", "gb", "lstm")}
else:
    comparison = live["comparison"]
    models = {"rf": None, "gb": None, "lstm": None}

st.markdown('<div style="padding:0 1.5rem; max-width:1200px; margin:0 auto;">'
            '<span class="section-label">03 · Measured Metrics</span>'
            '<div class="console card"><div class="grid grid-3">', unsafe_allow_html=True)

fp_red = comparison.get("fp_reduction")
vol_red = comparison.get("alert_volume_reduction")
rf_m = models.get("rf")
lstm_m = models.get("lstm")

for label, value, color in [
    ("False-positive reduction", pct(fp_red), "green"),
    ("Alert-volume reduction", pct(vol_red), "green"),
    ("Chain F1 · RandomForest", f"{rf_m.get('f1', 0):.3f}" if rf_m else "live", "purple"),
    ("Chain precision · RF", f"{rf_m.get('precision', 0):.3f}" if rf_m else "live", ""),
    ("Chain recall · RF", f"{rf_m.get('recall', 0):.3f}" if rf_m else "live", ""),
    ("LSTM F1 (optional)", f"{lstm_m.get('f1', 0):.3f}" if lstm_m else "—", ""),
]:
    st.markdown(f'<div class="stat-card"><div class="label">{label}</div>'
                f'<div class="value {color}">{value}</div></div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

naive = comparison.get("naive", {})
chain = comparison.get("chain", {})
st.markdown(
    f'<table style="margin-top:14px;"><thead><tr><th>window-level metric</th>'
    f'<th>naive · 3 separate alerts</th><th>chain detector · composite</th></tr></thead><tbody>'
    f'<tr><td>precision</td><td>{naive.get("precision",0):.3f}</td><td>{chain.get("precision",0):.3f}</td></tr>'
    f'<tr><td>recall</td><td>{naive.get("recall",0):.3f}</td><td>{chain.get("recall",0):.3f}</td></tr>'
    f'<tr><td>F1</td><td>{naive.get("f1",0):.3f}</td><td>{chain.get("f1",0):.3f}</td></tr>'
    f'<tr><td>alerts raised (test)</td><td>{comparison.get("naive_alert_count","?")}</td>'
    f'<td>{comparison.get("chain_alert_count","?")}</td></tr></tbody></table>',
    unsafe_allow_html=True,
)
st.markdown('</div></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# 5. figures
# --------------------------------------------------------------------------

st.markdown('<div style="padding:0 1.5rem; max-width:1200px; margin:0 auto;">'
            '<span class="section-label">04 · Charts</span>'
            '<div class="grid grid-2">', unsafe_allow_html=True)

fig_dir = REPO / "results" / "figures"
if (fig_dir / "fp_reduction.png").exists() and (fig_dir / "pr_curve.png").exists():
    with st.container():
        st.image(str(fig_dir / "fp_reduction.png"), width="stretch")
        st.image(str(fig_dir / "pr_curve.png"), width="stretch")
else:
    # live figures from the mini pipeline
    with st.container():
        st.pyplot(ev.plot_fp_reduction(comparison), width="stretch")
        yte = live["yte"]
        lstm_s = None
        st.pyplot(ev.plot_pr_curve(yte, live["rf_score"], lstm_s,
                                   detector_mod.naive_window_positives(live["test_w"])),
                  width="stretch")
st.markdown('</div></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer">AI SHIELD · multi-stage attack chain detection · '
    'recon → lateral → exfil → one composite alert · '
    '<a href="https://opencode.ai" target="_blank">run locally: streamlit run demo/app.py</a></div>',
    unsafe_allow_html=True,
)
