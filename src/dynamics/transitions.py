#!/usr/bin/env python3
"""
Граф переходів між SUBIT-станами.
"""

import networkx as nx
from collections import Counter, defaultdict
import numpy as np

class TransitionGraph:
    def __init__(self, states):
        self.states = states
        self.graph = nx.DiGraph()
        self.transition_counts = defaultdict(Counter)
        self._build()

    def _build(self):
        for i in range(len(self.states) - 1):
            s = self.states[i]
            t = self.states[i + 1]
            self.transition_counts[s][t] += 1
            self.graph.add_edge(s, t, weight=self.transition_counts[s][t])

    def transition_matrix(self):
        nodes = sorted(self.graph.nodes())
        idx = {n: i for i, n in enumerate(nodes)}
        P = np.zeros((len(nodes), len(nodes)))
        for s in self.transition_counts:
            total = sum(self.transition_counts[s].values())
            for t, count in self.transition_counts[s].items():
                P[idx[s], idx[t]] = count / total
        return P, nodes

    def stationary_distribution(self):
        P, nodes = self.transition_matrix()
        eigvals, eigvecs = np.linalg.eig(P.T)
        idx = np.argmax(np.abs(eigvals - 1.0))
        pi = np.real(eigvecs[:, idx])
        pi = pi / np.sum(pi)
        return {nodes[i]: pi[i] for i in range(len(nodes))}