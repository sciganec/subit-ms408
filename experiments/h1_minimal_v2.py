#!/usr/bin/env python3
"""
Voynich-TOPOS · Experiment H1 (Version 2)
Adapted for clean text without folio metadata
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
# 1. Завантаження корпусу (оновлена версія)
# ------------------------------

def load_herbal_eva(filepath):
    """
    Завантажує текстовий файл, де кожен рядок містить слова Voynichese.
    Видаляє спеціальні символи та повертає список слів.
    """
    tokens = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Видаляємо спеціальні символи
            line = re.sub(r'<[^>]+>', '', line)      # <...>
            line = re.sub(r'\[[^\]]+\]', '', line)   # [...]
            line = re.sub(r'\{[^\}]+\}', '', line)   # {...}
            line = re.sub(r'[{}<>()\[\]]', '', line) # всі дужки
            line = re.sub(r'[;:,!@#\$%\^&\*]', '', line)  # розділові знаки
            
            # Розділяємо на слова
            words = line.split()
            if words:
                tokens.extend(words)
    
    return tokens

# ------------------------------
# 2. Відстань Левенштейна
# ------------------------------

def lev_distance(a, b):
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return max(m, n)
    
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

def build_word_graph(tokens, threshold=0.6, max_words=300):
    """
    Будує граф слів на основі відстані Левенштейна.
    Для великих корпусів використовує вибірку.
    """
    # Унікальні слова
    unique = list(set(tokens))
    
    # Фільтруємо занадто короткі або довгі слова
    unique = [w for w in unique if 2 <= len(w) <= 15]
    
    if not unique:
        print("ПОПЕРЕДЖЕННЯ: Немає валідних слів після фільтрації")
        return nx.Graph()
    
    # Якщо занадто багато слів, беремо вибірку
    if len(unique) > max_words:
        print(f"Занадто багато унікальних слів ({len(unique)}), беремо вибірку {max_words}")
        unique = random.sample(unique, max_words)
    
    G = nx.Graph()
    G.add_nodes_from(unique)
    
    n = len(unique)
    print(f"Побудова графа з {n} вершинами...")
    
    # Обмежуємо порівняння для прискорення
    max_compare = min(n, 300)
    
    for i in tqdm(range(max_compare)):
        for j in range(i+1, min(i+80, n)):
            w1, w2 = unique[i], unique[j]
            d = lev_distance(w1, w2)
            norm_d = d / max(len(w1), len(w2), 1)
            if norm_d < threshold and norm_d > 0:
                G.add_edge(w1, w2, weight=norm_d)
    
    print(f"Готово: {G.number_of_nodes()} вершин, {G.number_of_edges()} ребер")
    return G

# ------------------------------
# 4. Обчислення інваріантів
# ------------------------------

def compute_invariants(G, tokens):
    """Обчислює 10 базових структурних інваріантів."""
    invariants = {}
    
    # Основні характеристики графа
    invariants['n_nodes'] = G.number_of_nodes()
    invariants['n_edges'] = G.number_of_edges()
    
    degrees = [d for _, d in G.degree()]
    invariants['mean_degree'] = np.mean(degrees) if degrees else 0
    invariants['density'] = nx.density(G)
    
    # Коефіцієнт кластеризації
    if G.number_of_nodes() > 2:
        invariants['clustering'] = nx.average_clustering(G)
        invariants['transitivity'] = nx.transitivity(G)
    else:
        invariants['clustering'] = 0
        invariants['transitivity'] = 0
    
    # Діаметр та середня довжина шляху
    if G.number_of_nodes() > 1 and nx.is_connected(G):
        try:
            invariants['diameter'] = nx.diameter(G)
            invariants['avg_path_length'] = nx.average_shortest_path_length(G)
        except:
            invariants['diameter'] = -1
            invariants['avg_path_length'] = -1
    else:
        # Для незв'язного графа - беремо найбільшу компоненту
        if G.number_of_nodes() > 1:
            largest = max(nx.connected_components(G), key=len)
            subgraph = G.subgraph(largest)
            try:
                invariants['diameter'] = nx.diameter(subgraph)
                invariants['avg_path_length'] = nx.average_shortest_path_length(subgraph)
            except:
                invariants['diameter'] = -1
                invariants['avg_path_length'] = -1
        else:
            invariants['diameter'] = -1
            invariants['avg_path_length'] = -1
    
    # PageRank ентропія
    if G.number_of_nodes() > 2:
        try:
            pr = nx.pagerank(G)
            pr_values = np.array(list(pr.values()))
            invariants['pagerank_entropy'] = -np.sum(pr_values * np.log2(pr_values + 1e-12))
        except:
            invariants['pagerank_entropy'] = 0
    else:
        invariants['pagerank_entropy'] = 0
    
    # Лексична ентропія (розподіл довжин слів)
    lengths = [len(w) for w in tokens if w]
    if lengths:
        freq = Counter(lengths)
        total = sum(freq.values())
        probs = np.array([count/total for count in freq.values()])
        invariants['lexical_entropy'] = -np.sum(probs * np.log2(probs + 1e-12))
    else:
        invariants['lexical_entropy'] = 0
    
    # Додатковий інваріант: кількість ізольованих вершин
    isolated = sum(1 for d in G.degree() if d[1] == 0)
    invariants['isolated_ratio'] = isolated / G.number_of_nodes() if G.number_of_nodes() > 0 else 1
    
    return invariants

# ------------------------------
# 5. Випадковий корпус
# ------------------------------

def generate_random_corpus(tokens, seed=42):
    """Створює випадковий корпус з тим самим алфавітом і розподілом довжин."""
    random.seed(seed)
    
    # Отримуємо всі символи з оригіналу
    all_chars = set(''.join(tokens))
    if not all_chars:
        all_chars = {'q', 'o', 'k', 'e', 'd', 'y', 'c', 'h', 'a', 'i', 'n', 's', 't'}
    char_list = list(all_chars)
    
    # Розподіл довжин слів
    lengths = [len(w) for w in tokens]
    
    # Генеруємо нові слова
    random_tokens = []
    for L in lengths:
        if L > 0:
            word = ''.join(random.choice(char_list) for _ in range(L))
            random_tokens.append(word)
    
    return random_tokens

# ------------------------------
# 6. Основна функція
# ------------------------------

def main():
    print("=== VOYNICH-TOPOS · Experiment H1 (v2) ===\n")
    print("Завантаження корпусу...")
    
    # Завантаження
    herbal_tokens = load_herbal_eva('data/raw/voynich_eva.txt')
    
    if not herbal_tokens:
        print("ПОМИЛКА: Не вдалося завантажити токени.")
        print("Переконайтеся, що файл data/raw/voynich_eva.txt існує")
        print("і містить текст Voynichese.")
        return
    
    print(f"Завантажено {len(herbal_tokens)} токенів.")
    
    # Фільтрація порожніх токенів
    herbal_tokens = [w for w in herbal_tokens if w]
    print(f"Після фільтрації: {len(herbal_tokens)} токенів.")
    
    if len(herbal_tokens) < 100:
        print("ПОПЕРЕДЖЕННЯ: Дуже мало токенів для аналізу")
    
    # Нормалізація (нижній регістр)
    herbal_tokens_norm = [w.lower() for w in herbal_tokens]
    
    # Статистика
    unique_words = len(set(herbal_tokens_norm))
    print(f"Унікальних слів: {unique_words}")
    
    # Побудова графа
    print("\nПобудова графа слів для Herbal...")
    G_herbal = build_word_graph(herbal_tokens_norm)
    
    if G_herbal.number_of_nodes() == 0:
        print("ПОМИЛКА: Не вдалося побудувати граф")
        return
    
    # Інваріанти Herbal
    print("\nОбчислення інваріантів для Herbal...")
    inv_herbal = compute_invariants(G_herbal, herbal_tokens_norm)
    
    # Випадковий корпус
    print("\nГенерація випадкового корпусу...")
    random.seed(42)
    random_tokens = generate_random_corpus(herbal_tokens_norm, seed=42)
    print(f"Згенеровано {len(random_tokens)} випадкових токенів")
    
    G_random = build_word_graph(random_tokens)
    inv_random = compute_invariants(G_random, random_tokens)
    
    # Результати
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТИ")
    print("="*70)
    print(f"{'Інваріант':<25} {'Herbal':>12} {'Random':>12} {'Різниця':>12}")
    print("-"*70)
    
    for key in sorted(inv_herbal.keys()):
        val_h = inv_herbal[key]
        val_r = inv_random.get(key, 0)
        diff = val_h - val_r
        if isinstance(val_h, float):
            print(f"{key:<25} {val_h:12.4f} {val_r:12.4f} {diff:12.4f}")
        else:
            print(f"{key:<25} {str(val_h):>12} {str(val_r):>12} {str(diff):>12}")
    
    # Збереження
    print("\nЗбереження результатів...")
    Path('results').mkdir(exist_ok=True)
    
    results = {
        'herbal': {
            'tokens_count': len(herbal_tokens),
            'unique_words': unique_words,
            'graph': {
                'nodes': G_herbal.number_of_nodes(),
                'edges': G_herbal.number_of_edges()
            },
            'invariants': inv_herbal
        },
        'random': {
            'tokens_count': len(random_tokens),
            'graph': {
                'nodes': G_random.number_of_nodes(),
                'edges': G_random.number_of_edges()
            },
            'invariants': inv_random
        }
    }
    
    with open('results/h1_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    nx.write_graphml(G_herbal, 'results/herbal_graph.graphml')
    nx.write_graphml(G_random, 'results/random_graph.graphml')
    
    print("✅ Готово! Результати збережено в папці results/")

if __name__ == '__main__':
    main()