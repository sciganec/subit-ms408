#!/usr/bin/env python3
"""
SUBIT-проєкція: PCA/UMAP → 3 координати → 6-бітний стан.
"""

import numpy as np
from sklearn.decomposition import PCA

class SUBITProjection:
    def __init__(self, n_dims=3, n_bins=4):
        self.n_dims = n_dims
        self.n_bins = n_bins
        self.pca = PCA(n_components=n_dims)
        self.fitted = False

    def fit(self, X):
        self.pca.fit(X)
        self.fitted = True
        return self

    def transform(self, X):
        if not self.fitted:
            raise ValueError("Модель не навчена. Викличте .fit() спочатку.")
        Z = self.pca.transform(X)
        # Квантуємо кожну вісь на n_bins рівнів
        states = []
        for row in Z:
            q = []
            for d in range(self.n_dims):
                min_val = np.min(Z[:, d])
                max_val = np.max(Z[:, d])
                if max_val - min_val > 1e-10:
                    qval = int((row[d] - min_val) / (max_val - min_val) * (self.n_bins - 1) + 0.5)
                    qval = max(0, min(self.n_bins - 1, qval))
                else:
                    qval = 0
                q.append(qval)
            # Кодуємо як SUBIT-стан
            bits_per_dim = int(np.ceil(np.log2(self.n_bins)))
            state = ''.join(format(qi, f'0{bits_per_dim}b') for qi in q)
            states.append(state)
        return states

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)