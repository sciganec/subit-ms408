#!/usr/bin/env python3
"""
Voynich-TOPOS · Experiment H1.1 (FIXED)
Lexical Ecology of the Herbal Section
"""

import re
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm

# ============================================================
# 1. ПРАВИЛЬНА ТОКЕНІЗАЦІЯ
# ============================================================

def tokenize_voynich_line(line):
    """
    Правильна токенізація рядка MS408.
    Розділювачі: .,;: пробіли, дужки, комбінації
    """
    # Видаляємо спеціальні маркери <...> та [...]
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    line = re.sub(r'\{[^\}]+\}', '', line)
    
    # Видаляємо залишкові спеціальні символи
    line = re.sub(r'[<>{}()\[\]]', '', line)
    
    # Розбиваємо по розділювачах: .,;: пробіли
    tokens = re.split(r'[.,;:\s]+', line)
    
    # Фільтруємо порожні токени та токени, що складаються тільки з цифр
    tokens = [t.strip() for t in tokens if t.strip() and not t.strip().isdigit()]
    
    return tokens

def load_voynich_corpus(filepath):
    """Завантажує весь корпус з правильною токенізацією"""
    all_tokens = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = tokenize_voynich_line(line)
            all_tokens.extend(tokens)
    return all_tokens

# ============================================================
# 2. ЗАВАНТАЖЕННЯ ТА ПЕРЕВІРКА
# ============================================================

def audit_tokens(tokens):
    """Базова перевірка токенів"""
    counter = Counter(tokens)
    print(f"\n📊 СТАТИСТИКА ТОКЕНІВ")
    print("=" * 60)
    print(f"  Загальна кількість токенів:  {len(tokens):,}")
    print(f"  Унікальних токенів:          {len(counter):,}")
    print(f"  Type/Token Ratio (TTR):      {len(counter)/len(tokens):.4f}")
    
    print(f"\n  🏆 ТОП-20 найчастіших токенів:")
    print("    " + "-" * 40)
    for i, (word, count) in enumerate(counter.most_common(20), 1):
        print(f"    {i:2}. {word:20} {count:>5}")
    
    return counter

# ============================================================
# 3. АНАЛІЗ ЛЕКСИЧНОЇ ЕКОЛОГІЇ
# ============================================================

def compute_zipf(tokens):
    freq = Counter(tokens)
    sorted_freq = sorted(freq.values(), reverse=True)
    ranks = np.arange(1, len(sorted_freq) + 1)
    return ranks, np.array(sorted_freq)

def fit_zipf(ranks, freqs):
    log_ranks = np.log(ranks)
    log_freqs = np.log(freqs)
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_ranks, log_freqs)
    return -slope, r_value**2

def compute_hapax_distribution(tokens):
    freq = Counter(tokens)
    hapax_dist = Counter(freq.values())
    total_words = len(tokens)
    unique_words = len(freq)
    
    hapax = hapax_dist.get(1, 0)
    dis = hapax_dist.get(2, 0)
    tris = hapax_dist.get(3, 0)
    
    return {
        'hapax': hapax,
        'hapax_ratio': hapax / unique_words if unique_words > 0 else 0,
        'dis': dis,
        'tris': tris,
        'hapax_legomena_ratio': hapax / total_words if total_words > 0 else 0,
        'unique_words': unique_words,
        'total_words': total_words,
    }

def compute_heaps_law(tokens, steps=20):
    step_size = max(1, len(tokens) // steps)
    vocab_sizes = []
    token_counts = []
    vocab = set()
    
    for i in range(0, len(tokens), step_size):
        chunk = tokens[:i+step_size]
        vocab.update(chunk)
        vocab_sizes.append(len(vocab))
        token_counts.append(len(chunk))
    
    log_tokens = np.log(token_counts)
    log_vocab = np.log(vocab_sizes)
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_tokens, log_vocab)
    
    return {
        'beta': slope,
        'r_squared': r_value**2,
        'token_counts': token_counts,
        'vocab_sizes': vocab_sizes,
    }

def compute_burstiness(tokens):
    freq = Counter(tokens)
    top_words = [w for w, _ in freq.most_common(20)]
    
    burstiness_values = []
    for word in top_words:
        positions = [i for i, w in enumerate(tokens) if w == word]
        if len(positions) < 2:
            continue
        intervals = np.diff(positions)
        mu = np.mean(intervals)
        sigma = np.std(intervals)
        if mu + sigma > 0:
            B = (sigma - mu) / (sigma + mu)
            burstiness_values.append(B)
    
    return {
        'mean_burstiness': np.mean(burstiness_values) if burstiness_values else 0,
    }

def compute_conditional_entropy(tokens):
    freq = Counter(tokens)
    unique = list(set(tokens))
    word_to_idx = {w: i for i, w in enumerate(unique)}
    
    n = len(unique)
    trans = np.zeros((n, n))
    for i in range(len(tokens) - 1):
        idx1 = word_to_idx[tokens[i]]
        idx2 = word_to_idx[tokens[i+1]]
        trans[idx1, idx2] += 1
    
    row_sums = trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans = trans / row_sums
    
    probs = np.array([freq[w] / len(tokens) for w in unique])
    cond_entropy = 0
    for i in range(n):
        if probs[i] > 0:
            for j in range(n):
                if trans[i, j] > 0:
                    cond_entropy -= probs[i] * trans[i, j] * np.log2(trans[i, j])
    
    return cond_entropy

# ============================================================
# 4. ОСНОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("=" * 70)
    print("VOYNICH-TOPOS · Experiment H1.1 (FIXED)")
    print("Lexical Ecology of the Herbal Section")
    print("=" * 70)
    
    # Завантаження
    print("\n📂 Завантаження корпусу з правильною токенізацією...")
    tokens = load_voynich_corpus('data/raw/voynich_eva.txt')
    
    print(f"\n  Загалом токенів: {len(tokens):,}")
    
    # Перевірка токенізації
    counter = audit_tokens(tokens)
    
    # 1. Zipf
    print("\n📊 АНАЛІЗ ЛЕКСИЧНОЇ ЕКОЛОГІЇ")
    print("=" * 70)
    
    print("\n  📈 Zipf-розподіл:")
    ranks, freqs = compute_zipf(tokens)
    alpha, r2 = fit_zipf(ranks, freqs)
    print(f"    α = {alpha:.4f}, R² = {r2:.4f}")
    
    # 2. Hapax
    print("\n  📚 Hapax-розподіл:")
    hapax_data = compute_hapax_distribution(tokens)
    print(f"    Hapax legomena: {hapax_data['hapax']} ({hapax_data['hapax_ratio']*100:.1f}% словника)")
    print(f"    Hapax legomena ratio: {hapax_data['hapax_legomena_ratio']*100:.1f}% тексту")
    print(f"    Dis legomena: {hapax_data['dis']}")
    print(f"    Tris legomena: {hapax_data['tris']}")
    
    # 3. Heaps
    print("\n  📈 Закон Гіпса (Heaps):")
    heaps_data = compute_heaps_law(tokens)
    print(f"    β = {heaps_data['beta']:.4f}, R² = {heaps_data['r_squared']:.4f}")
    
    # 4. Burstiness
    print("\n  🔥 Burstiness:")
    burst_data = compute_burstiness(tokens)
    print(f"    Середня пульсація: {burst_data['mean_burstiness']:.4f}")
    
    # 5. Умовна ентропія
    print("\n  🧠 Умовна ентропія:")
    cond_entropy = compute_conditional_entropy(tokens)
    print(f"    H(w₂|w₁) = {cond_entropy:.4f} біт")
    
    # Збереження
    print("\n💾 Збереження результатів...")
    Path('results').mkdir(exist_ok=True)
    
    with open('results/h1_1_fixed_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'tokens_count': len(tokens),
            'unique_words': len(set(tokens)),
            'ttr': len(set(tokens)) / len(tokens),
            'top_20': counter.most_common(20),
            'zipf': {'alpha': alpha, 'r_squared': r2},
            'hapax': hapax_data,
            'heaps': heaps_data,
            'burstiness': burst_data,
            'cond_entropy': cond_entropy,
        }, f, indent=2)
    
    print("\n✅ ГОТОВО!")
    print(f"   Результати збережено в results/h1_1_fixed_results.json")

if __name__ == '__main__':
    main()