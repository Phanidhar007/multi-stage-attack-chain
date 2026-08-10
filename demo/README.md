# Local Demo - Kill-Chain Correlator (AI Shield theme)

A **live results dashboard** is deployed at https://multi-stage-attack-chain.vercel.app (real metrics + figures, AI Shield theme). This Streamlit app is the full local version — it visualizes multi-stage attack chain detection.

## Run

```bash
cd multi-stage-attack-chain
streamlit run demo/app.py
```

Open the printed `http://localhost:8501` URL.

> Requires the packages in `requirements.txt` (streamlit, matplotlib, sklearn,
> networkx, numpy, pandas). No API keys, no network access, no downloads.

## What you see

1. **Dataset strip** - the generated event stream (events / windows /
   campaign-positive windows / entities), sourced from the real pipeline run in
   `results/metrics.json` when present, otherwise a small dataset generated live
   in the browser session (seed 123).
2. **01 · Kill-Chain Reconstruction** - pick a campaign window; left panel is a
   *timeline graph* with event nodes colored by observed stage
   (`recon` cyan, `lateral` amber, `exfil` red, `benign` gray), node size
   proportional to detector score, arrows = temporal links; right panel is the
   *temporal entity interaction graph* (networkx) showing the lateral-movement
   footprint of the campaign.
3. **02 · Composite Campaign Alerts** - one card per campaign alert (entity,
   window, confidence, stages found, chain-order check, peers touched) - the
   "one alert instead of three" result.
4. **03 · Measured Metrics** - false-positive reduction, alert-volume
   reduction, chain-level precision/recall/F1 (RandomForest primary, LSTM
   optional), plus the naive-vs-chain comparison table.
5. **04 · Charts** - the FP-reduction bar chart and the chain-level
   precision-recall curve saved by `scripts/run_pipeline.py`.

## Regenerate the underlying numbers

The metrics and figures come from `results/` (real output of an actual run):

```bash
python scripts/run_pipeline.py --seed 42
streamlit run demo/app.py
```

## Theme

The demo replicates the AI Shield dark theme (near-black `#030303` background,
emerald `#10b981` accent, Space Grotesk / Plus Jakarta Sans fonts, monospace
uppercase labels, stat cards, badges, dark charts).


## 🌐 Live demo

https://multi-stage-attack-chain.vercel.app — real metrics + figures dashboard (AI Shield theme).
