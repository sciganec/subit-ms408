#!/usr/bin/env python3
"""
Ω-класифікація: STABLE / METASTABLE / CYCLIC / CHAOTIC.
"""

import numpy as np
import networkx as nx

class OmegaClassifier:
    @staticmethod
    def classify(graph, max_cycle_len=5):
        P, nodes = graph.transition_matrix()
        # Ентропія переходів
        entropy = -np.sum(P * np.log2(P + 1e-12))
        # Стаціонарний розподіл
        pi = np.array(list(graph.stationary_distribution().values()))
        # Перевірка наявності циклів
        has_cycles = OmegaClassifier._has_cycles(graph, max_cycle_len)

        if entropy < 1.0 and np.max(pi) > 0.5:
            return "STABLE"
        elif entropy < 2.0 and has_cycles:
            return "CYCLIC"
        elif entropy < 2.0:
            return "METASTABLE"
        else:
            return "CHAOTIC"

    @staticmethod
    def _has_cycles(graph, max_len=5):
        try:
            cycles = list(nx.simple_cycles(graph.graph, length_bound=max_len))
            return len(cycles) > 0
        except:
            return False