#!/usr/bin/env python3
"""
Візуалізація графів переходів.
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

def plot_transition_graph(graph, title="Transition Graph", max_nodes=64):
    G = graph.graph
    nodes = list(G.nodes())
    if len(nodes) > max_nodes:
        degrees = dict(G.degree())
        nodes = sorted(nodes, key=lambda n: degrees[n], reverse=True)[:max_nodes]
        G = G.subgraph(nodes)

    pos = nx.spring_layout(G, k=0.5, seed=42)
    plt.figure(figsize=(14, 10))

    edges = G.edges()
    weights = [G[u][v].get('weight', 1) for u, v in edges]
    max_w = max(weights) if weights else 1
    nx.draw_networkx_edges(G, pos, width=[w / max_w * 3 for w in weights], alpha=0.6)

    degrees = dict(G.degree())
    node_colors = [degrees[n] / max(degrees.values()) for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_size=400, node_color=node_colors, cmap=plt.cm.viridis)
    nx.draw_networkx_labels(G, pos, font_size=8)

    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    return plt