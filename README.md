# Multi-Stage Attack Chain Detection

Correlate the outputs of three independent detectors — **IDS**, **insider-threat**,
and **log-anomaly** models — over a time window per entity (user/IP), build a
temporal sequence/graph of events, and classify whether the sequence matches a
known **kill-chain pattern** (`recon → lateral movement → exfiltration`).
Instead of raising three isolated alerts, the system raises a single composite
**campaign alert** with confidence.

![AI Shield-style demo](demo/README.md)

---

## 🌐 Live demo

**https://multi-stage-attack-chain.vercel.app** — live results dashboard: real metrics from `results/metrics.md` plus charts from `results/figures/` (AI Shield dark theme, no model executed server-side).

Interactive **local** demo (Streamlit): `streamlit run demo/app.py` — see [demo/README.md](demo/README.md).

## 1. Threat model

**The problem.** Modern intrusions are multi-stage. An attacker typically
(a) *reconnoiters* (port scans, directory traversal, credential stuffing),
(b) moves *laterally* (pass-the-hash, SMB/T1570-style moves between hosts), then
(c) *exfiltrates* data (large outbound transfers, HTTP tunnels). A single
detector — an IDS signature, an insider-threat scorer, or a log-anomaly model —
sees only one slice:

- the **IDS** fires on the recon scan but is silent during stealthy lateral moves;
- the **insider-threat model** catches the anomalous credential use but not the scan;
- the **log-anomaly model** flags the exfiltration burst but the first two stages
  already happened.

Independently, each alert is a needle with low prior probability of being a
campaign. Raised as three separate alerts they overwhelm analysts with
false positives (alert fatigue), and — worse — an attacker who evades a single
detector at each stage sails through.

**Adversary assumptions.** A patient, organized attacker (APT-style) who
operates *within* the network over minutes-to-days, tries to stay under any one
detector's threshold, but must still perform the full sequence of observable
actions. Each action class is *partially* observed (noisy IDS event
classification), so no single stage is a smoking gun.

**Why correlation works.** A kill-chain is *jointly* unlikely: the probability
of three unrelated events lining up in the correct temporal order with
corroborating detector scores and touching the same lateral-movement graph
footprint is far lower than any one stage firing alone. This project learns
exactly that joint structure and emits one composite alert per detected
campaign, cutting false positives versus the "3 separate alerts" baseline.

**What this project demonstrates**
- A synthetic, per-entity multi-stage event stream (simulating CICIDS-style
  scenario labels) mixing full kill-chains, partial chains, isolated alerts and
  benign activity, with a configurable seed.
- Sequence + temporal-graph feature engineering (ordered stage n-grams,
  detector-score statistics, entity centrality computed with `networkx`,
  inter-event time gaps).
- A chain-vs-not classifier (scikit-learn RandomForest primary,
  GradientBoosting comparison, plus a small packed-padded torch LSTM as an
  optional/secondary path) and a composite campaign-alert layer.
- Measured **false-positive reduction** vs the naive 3-alert baseline and
  **chain-level precision/recall**.

---

## 2. Repo layout

```
multi-stage-attack-chain/
  README.md
  requirements.txt
  .gitignore
  src/attackchain/
    __init__.py
    generator.py       # synthetic multi-stage event stream generator
    event_stream.py    # unified event-stream normalization + windowing
    graph.py           # temporal event graph + entity centrality (networkx)
    sequence_model.py  # chain classifier (sklearn primary, torch LSTM optional)
    detector.py        # composite campaign alert logic + naive baseline
    evaluate.py        # chain precision/recall, FP reduction, timeline figures
  scripts/
    run_pipeline.py    # end-to-end pipeline -> results/metrics.md + figures
  notebooks/
    attack_chain_experiment.ipynb
  demo/
    app.py             # LOCAL streamlit app (AI Shield dark theme)
    README.md
  results/
    metrics.md         # REAL numbers from an actual run of run_pipeline.py
    figures/           # killchain_timeline.png, fp_reduction.png, pr_curve.png
```

---

## 3. Setup

```bash
cd multi-stage-attack-chain
python -m venv .venv && .venv\Scripts\activate   # (Windows) or source .venv/bin/activate
pip install -r requirements.txt
```

All dependencies (numpy, scikit-learn, pandas, matplotlib, networkx, torch CPU,
streamlit) are standard and pre-installed in the target environment. The repo
runs end-to-end with **only** these — heavy libraries such as
`pytorch-geometric-temporal`, `torch-geometric` or `dice-ml` are **not** used
(temporal-graph features are computed manually with `networkx`).

---

## 4. Run the pipeline (training + evaluation)

```bash
python scripts/run_pipeline.py                # full run, seed=42
python scripts/run_pipeline.py --seed 7 --entities 40 --windows 6
python scripts/run_pipeline.py --no-lstm      # skip the optional LSTM path
```

What happens (all in ~5-10 s on CPU):

1. **Generate** a synthetic multi-stage event stream (seeded, per entity/user-IP:
   full kill-chains, partial chains, isolated alerts, benign background; each
   event carries `ids_alert`, `insider_score`, `anomaly_score` and a *noisy*
   observed stage to model imperfect IDS event classification).
2. **Normalize + window** events into a unified stream and per-entity time
   windows; a window is *positive* iff it contains a complete
   `recon→lateral→exfil` chain (ground truth from generation).
3. **Train** the chain classifier on entity-level train/test splits (no leakage)
   and evaluate chain-level precision/recall/F1.
4. **Compare** against the naive baseline (three detectors firing independently)
   → false-positive reduction, alert-volume reduction.
5. **Write** `results/metrics.md` (real numbers), `results/metrics.json`,
   `results/data/events.csv`, and save figures to `results/figures/`.

---

## 5. Run the demo (local Streamlit, AI Shield dark theme)

```bash
streamlit run demo/app.py
```

The demo shows the **kill-chain reconstruction** (timeline of events colored by
stage, temporal links, entity interaction graph), the **composite campaign alert
panel** (entity, window, confidence, stages found, chain-order check) and the
**FP-reduction / precision-recall metrics** from `results/`. If the results
folder is absent it recomputes a small dataset live. See `demo/README.md`.

---

## 6. Notebook

`notebooks/attack_chain_experiment.ipynb` walks through the same experiment
cell-by-cell: generation → features → RF/GBC/LSTM → naive comparison → figures.

```bash
jupyter notebook notebooks/attack_chain_experiment.ipynb
```

---

## 7. Results (from an actual run, seed 42)

| model | precision | recall | F1 | avg precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chain detector (RandomForest) | 0.769 | 0.714 | 0.741 | 0.825 | 0.912 |
| Chain detector (GradientBoosting) | 0.692 | 0.643 | 0.667 | 0.839 | 0.905 |
| Chain detector (LSTM, optional) | 1.000 | 0.714 | 0.833 | 0.909 | 0.952 |

| metric | naive (3 separate alerts) | chain detector |
| --- | ---: | ---: |
| window-level precision | 0.483 | 0.769 |
| window-level recall | 1.000 | 0.714 |
| window-level F1 | 0.651 | 0.741 |
| alerts raised (test) | 48 | 13 |
| **FP reduction** | | **80.0%** |
| **Alert-volume reduction** | | **72.9%** |

Full numbers in [`results/metrics.md`](results/metrics.md). Re-run
`python scripts/run_pipeline.py` to regenerate them.

**Takeaway.** The naive baseline fires on almost every chain (recall 1.0) but
pays for it with ~50% precision and 48 separate alerts. Correlating stages,
detector scores and graph centrality cuts false positives by 80% and alert
volume by ~73% while keeping chain-level detection strong — exactly the
analyst-fatigue reduction a kill-chain correlator is meant to deliver.

---

## 8. Design notes / deviations

- **Stage tags are noisy observations.** The unified stream carries an
  *observed* event category per event (with ~15% misclassification noise),
  mimicking imperfect IDS event typing; ground truth for campaign labels comes
  only from the generator's chain records, not from the observed tags.
- **LSTM is optional/secondary.** Torch is used only for a tiny packed-padded
  LSTM (6 epochs, ~0.3 s). The sklearn RandomForest path is the guaranteed
  primary classifier; the pipeline degrades gracefully if torch is missing.
- **Temporal graphs are manual networkx**, not PyG Temporal — per window, nodes
  are the entity + peers it touched, edges are event interactions; the entity's
  degree / betweenness centrality / distinct-peer count become features.
