"""Temporal event graph + entity centrality (networkx).

For every entity-window we build a small graph:

  * nodes  = the entity + any peer it touched during the window
  * edges  = one per event; an event with a ``peer`` becomes an edge
    ``(entity, peer)`` (lateral-movement footprint), otherwise a self-loop

Centrality of the entity in this window graph (degree, betweenness, number of
distinct peers, graph density) is a strong signal that separates genuine
lateral movement inside a campaign from isolated alert noise.
"""

from __future__ import annotations

from typing import Dict, List

import networkx as nx


def build_window_graph(window_events: List[dict]) -> nx.Graph:
    """Build the interaction graph for one entity-window."""
    G = nx.Graph()
    for e in window_events:
        G.add_node(e["entity"])
        peer = e.get("peer") or ""
        if peer:
            G.add_node(peer)
    for e in window_events:
        peer = e.get("peer") or ""
        if peer:
            if G.has_edge(e["entity"], peer):
                G[e["entity"]][peer]["weight"] = G[e["entity"]][peer].get("weight", 1) + 1
            else:
                G.add_edge(e["entity"], peer, weight=1)
        else:
            # self-loop marker: keep the node connected to itself
            G.add_edge(e["entity"], e["entity"], weight=1)
    return G


def window_graph_features(window_events: List[dict], entity: str) -> Dict[str, float]:
    """Feature vector describing the entity's role in the window graph."""
    G = build_window_graph(window_events)
    feats: Dict[str, float] = dict(
        graph_nodes=0.0, graph_edges=0.0, entity_degree=0.0, entity_peers=0.0,
        entity_degree_cent=0.0, entity_betweenness=0.0, graph_density=0.0,
    )
    if not G or entity not in G:
        return feats

    peers = {e.get("peer") for e in window_events if e.get("peer") and e["entity"] == entity}
    feats["graph_nodes"] = float(G.number_of_nodes())
    feats["graph_edges"] = float(G.number_of_edges())
    feats["entity_degree"] = float(G.degree(entity))
    feats["entity_peers"] = float(len(peers))

    try:
        dc = nx.degree_centrality(G)
        feats["entity_degree_cent"] = float(dc.get(entity, 0.0))
    except Exception:
        feats["entity_degree_cent"] = 0.0

    try:
        if G.number_of_nodes() <= 60:  # keep it cheap
            bc = nx.betweenness_centrality(G)
            feats["entity_betweenness"] = float(bc.get(entity, 0.0))
    except Exception:
        feats["entity_betweenness"] = 0.0

    try:
        feats["graph_density"] = float(nx.density(G))
    except Exception:
        feats["graph_density"] = 0.0

    return feats
