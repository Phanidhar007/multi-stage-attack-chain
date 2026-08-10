"""Multi-Stage Attack Chain Detection.

Correlate IDS + insider-threat + log-anomaly detector outputs over a time
window per entity (user/IP), build a temporal sequence/graph, classify whether
the sequence matches a known kill-chain pattern (recon -> lateral movement ->
exfiltration) and raise a single composite "campaign" alert instead of
isolated per-detector alerts.

Modules:
  generator       - synthetic multi-stage attack event stream generator
  event_stream    - unified event-stream normalization + windowing
  graph           - temporal event graph + entity centrality (networkx)
  sequence_model  - chain classifier (sklearn primary, torch LSTM optional)
  detector        - composite campaign alert logic
  evaluate        - chain precision/recall, FP reduction, timeline viz
"""

from . import generator, event_stream, graph, sequence_model, detector, evaluate

__version__ = "1.0.0"
