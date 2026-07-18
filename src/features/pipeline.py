#!/usr/bin/env python3
"""
Витяг ознак для SUBIT-проєкції та інваріантів.
"""

import numpy as np
from collections import Counter

def extract_features(tokens):
    """
    Повертає матрицю ознак для токенів.
    Ознаки: довжина, унікальні гліфи, повторюваність, ентропія, голосні/приголосні.
    """
    features = []
    for token in tokens:
        if not token:
            continue
        length = len(token)
        unique = len(set(token))
        repetition = 1 - unique / length if length > 0 else 0
        entropy = compute_entropy(token)
        vowel_ratio = sum(1 for c in token if c in 'aeio') / length if length > 0 else 0
        features.append([length, unique, repetition, entropy, vowel_ratio])
    return np.array(features)

def compute_entropy(token):
    freq = Counter(token)
    probs = np.array([freq[c] / len(token) for c in freq])
    return -np.sum(probs * np.log2(probs + 1e-12))