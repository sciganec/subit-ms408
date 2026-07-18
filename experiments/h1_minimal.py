#!/usr/bin/env python3
"""
Voynich-TOPOS · Experiment H1 (Minimal Prototype)
Structural Dynamics of the Herbal Section
"""

import re
import random
import json
from collections import Counter
from pathlib import Path

import numpy as np
import networkx as nx
from tqdm import tqdm

# ------------------------------
# 1. Завантаження корпусу
# ------------------------------

def load_herbal_eva(filepath):
    """Завантажує EVA-транскрипцію, видаляючи спеціальні символи."""
    tokens = []
    folio_pattern = re.compile(r'^f(\d+)([rv])\.\d+')
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Видаляємо спеціальні символи (якщо вони є)
            # Наприклад: <%>fachys... -> fachys
            line = re.sub(r'<[^>]+>', '', line)      # видаляємо <...>
            line = re.sub(r'\[[^\]]+\]', '', line)   # видаляємо [...]
            line = re.sub(r'[{}<>()\[\]]', '', line) # видаляємо всі дужки
            
            parts = line.split()
            if not parts:
                continue
            
            label = parts[0]
            match = folio_pattern.match(label)
            if not match:
                continue
            
            folio_num = int(match.group(1))
            # Herbal: 1r – 66v
            if 1 <= folio_num <= 66:
                tokens.extend(parts[1:])
    
    return tokens

# ------------------------------
# 2. Відстань Левенштейна
# ------------------------------

def lev_distance(a, b):
    m, n = len(a), len(b)
    prev = np.arange(n+1, dtype=int)
    for i, ca in enumerate(a, 1):
        curr = np.full(n+1, i, dtype=int)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j-1] + 1, prev[j] + 1, prev[j-1] + cost)
        prev = curr
    return prev[-1]

# ------------------------------
# 3. Побудова графа слів
# ------------------------------

def build_word_graph(tokens, threshold=0.6):
    unique = list(set(tokens))
    
    # Фільтруємо занадто короткі або довгі слова (викиди)
    unique = [w for w in unique if 1 <= len(w) <= 20]
    
    if not unique:
        print("ПОПЕРЕДЖЕННЯ: Немає валідних слів після фільтрації")
        return nx.Graph()
    
    G = nx.Graph()
    G.add_nodes_from(unique)
    
    words_list = list(unique)
    n = len(words_list)
    print(f"Побудова графа з {n} вершинами...")
    
    # Для великих корпусів використовуємо вибірку
    if n > 1000:
        print("Завеликий корпус, використовуємо вибірку для прискорення...")
        words_list = random.sample(words_list, min(500, n))
        G = nx.Graph()
        G.add_nodes_from(words_list)
        n = len(words_list)
    
    # Обмежуємо порівняння для прискорення
    max_compare = min(n, 200)
    
    for i in tqdm(range(max_compare)):
        for j in range(i+1, min(i+50, n)):
            w1, w2 = words_list[i], words_list[j]
            d = lev_distance(w1, w2)
            norm_d = d / max(len(w1), len(w2), 1)
            if norm_d < threshold:
                G.add_edge(w1, w2, weight=norm_d)
    
    return G

# ------------------------------
# 4. Обчислення інваріантів
# ------------------------------

def compute_invariants(G, tokens):
    invariants = {}
    
    invariants['n_nodes'] = G.number_of_nodes()
    invariants['n_edges'] = G.number_of_edges()
    
    degrees = [d for _, d in G.degree()]
    invariants['mean_degree'] = np.mean(degrees) if degrees else 0
    invariants['density'] = nx.density(G)
    
    if G.number_of_nodes() > 0:
        invariants['clustering'] = nx.average_clustering(G)
    else:
        invariants['clustering'] = 0
    
    if G.number_of_nodes() > 2:
        invariants['transitivity'] = nx.transitivity(G)
    else:
        invariants['transitivity'] = 0
    
    if G.number_of_nodes() > 1 and nx.is_connected(G):
        invariants['diameter'] = nx.diameter(G)
        invariants['avg_path_length'] = nx.average_shortest_path_length(G)
    else:
        invariants['diameter'] = -1
        invariants['avg_path_length'] = -1
    
    if G.number_of_nodes() > 1:
        pr = nx.pagerank(G)
        pr_values = np.array(list(pr.values()))
        invariants['pagerank_entropy'] = -np.sum(pr_values * np.log2(pr_values + 1e-12))
    else:
        invariants['pagerank_entropy'] = 0
    
    lengths = [len(w) for w in tokens if w]
    if lengths:
        freq = Counter(lengths)
        total = sum(freq.values())
        probs = np.array([count/total for count in freq.values()])
        invariants['lexical_entropy'] = -np.sum(probs * np.log2(probs + 1e-12))
    else:
        invariants['lexical_entropy'] = 0
    
    return invariants

# ------------------------------
# 5. Випадковий корпус
# ------------------------------

def generate_random_corpus(tokens, seed=42):
    random.seed(seed)
    
    # Отримуємо всі символи з оригіналу
    all_chars = set(''.join(tokens))
    if not all_chars:
        all_chars = {'a', 'b', 'c'}  # fallback
    char_list = list(all_chars)
    
    lengths = [len(w) for w in tokens]
    random_tokens = []
    for L in lengths:
        word = ''.join(random.choice(char_list) for _ in range(L))
        random_tokens.append(word)
    return random_tokens

# ------------------------------
# 6. Основна функція
# ------------------------------

def main():
    print("=== VOYNICH-TOPOS · Experiment H1 ===\n")
    
    # Завантаження
    print("1. Завантаження Herbal Section...")
    herbal_tokens = load_herbal_eva('data/raw/voynich_eva.txt')
    
    if not herbal_tokens:
        print("ПОМИЛКА: Не вдалося завантажити токени.")
        print("Переконайтеся, що файл data/raw/voynich_eva.txt існує")
        return
    
    print(f"Завантажено {len(herbal_tokens)} токенів.")
    
    # Нормалізація
    herbal_tokens_norm = [w.lower() for w in herbal_tokens if w]
    
    if not herbal_tokens_norm:
        print("ПОМИЛКА: Немає валідних токенів після нормалізації")
        return
    
    print(f"Після нормалізації: {len(herbal_tokens_norm)} токенів")
    
    # Побудова графа
    print("\n2. Побудова графа слів для Herbal...")
    G_herbal = build_word_graph(herbal_tokens_norm)
    print(f"Граф: {G_herbal.number_of_nodes()} вершин, {G_herbal.number_of_edges()} ребер.")
    
    # Інваріанти Herbal
    print("\n3. Обчислення інваріантів для Herbal...")
    inv_herbal = compute_invariants(G_herbal, herbal_tokens_norm)
    
    # Випадковий корпус
    print("\n4. Генерація випадкового корпусу...")
    random_tokens = generate_random_corpus(herbal_tokens_norm)
    G_random = build_word_graph(random_tokens)
    print(f"Граф Random: {G_random.number_of_nodes()} вершин, {G_random.number_of_edges()} ребер.")
    inv_random = compute_invariants(G_random, random_tokens)
    
    # Результати
    print("\n5. РЕЗУЛЬТАТИ:")
    print("=" * 70)
    print(f"{'Інваріант':<25} {'Herbal':>12} {'Random':>12} {'Різниця':>12}")
    print("-" * 70)
    
    for key in sorted(inv_herbal.keys()):
        val_h = inv_herbal[key]
        val_r = inv_random.get(key, 0)
        diff = val_h - val_r
        if isinstance(val_h, float):
            print(f"{key:<25} {val_h:12.4f} {val_r:12.4f} {diff:12.4f}")
        else:
            print(f"{key:<25} {str(val_h):>12} {str(val_r):>12} {str(diff):>12}")
    
    # Збереження
    print("\n6. Збереження результатів...")
    results = {
        'herbal': {
            'tokens_count': len(herbal_tokens),
            'graph': {'nodes': G_herbal.number_of_nodes(), 'edges': G_herbal.number_of_edges()},
            'invariants': inv_herbal
        },
        'random': {
            'tokens_count': len(random_tokens),
            'graph': {'nodes': G_random.number_of_nodes(), 'edges': G_random.number_of_edges()},
            'invariants': inv_random
        }
    }
    
    Path('results').mkdir(exist_ok=True)
    with open('results/h1_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    nx.write_graphml(G_herbal, 'results/herbal_graph.graphml')
    nx.write_graphml(G_random, 'results/random_graph.graphml')
    
    print("Готово! Результати збережено в папці results/")

if __name__ == '__main__':
    main()