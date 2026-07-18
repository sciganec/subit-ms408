#!/usr/bin/env python3
"""
VOYNICH-TOPOS · Experiment H2
Morphological Dynamics of the Herbal Section
"""

import re
import json
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations

import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from tqdm import tqdm

# ============================================================
# 1. ТОКЕНІЗАЦІЯ
# ============================================================

def tokenize_voynich_line(line):
    """Правильна токенізація рядка MS408"""
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    line = re.sub(r'\{[^\}]+\}', '', line)
    line = re.sub(r'[<>{}()\[\]]', '', line)
    tokens = re.split(r'[.,;:\s]+', line)
    tokens = [t.strip() for t in tokens if t.strip() and not t.strip().isdigit()]
    return tokens

def load_voynich_corpus(filepath):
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
# 2. EDIT SCRIPT (відновлення операцій)
# ============================================================

def compute_edit_operations(s1, s2):
    """
    Обчислює мінімальний набір операцій для перетворення s1 → s2.
    Повертає список операцій у форматі (тип, позиція, символ).
    """
    m, n = len(s1), len(s2)
    
    # Ініціалізація матриці DP
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    ops = [[[] for _ in range(n + 1)] for _ in range(m + 1)]
    
    # Базові випадки
    for i in range(m + 1):
        dp[i][0] = i
        ops[i][0] = [('delete', i, s1[i-1]) for i in range(1, i+1)]
    for j in range(n + 1):
        dp[0][j] = j
        ops[0][j] = [('insert', j-1, s2[j-1]) for j in range(1, j+1)]
    
    # Заповнення
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
                ops[i][j] = ops[i-1][j-1].copy()
            else:
                # replace
                replace_cost = dp[i-1][j-1] + 1
                insert_cost = dp[i][j-1] + 1
                delete_cost = dp[i-1][j] + 1
                
                if replace_cost <= insert_cost and replace_cost <= delete_cost:
                    dp[i][j] = replace_cost
                    ops[i][j] = ops[i-1][j-1].copy()
                    ops[i][j].append(('replace', i-1, s1[i-1], s2[j-1]))
                elif insert_cost <= replace_cost and insert_cost <= delete_cost:
                    dp[i][j] = insert_cost
                    ops[i][j] = ops[i][j-1].copy()
                    ops[i][j].append(('insert', j-1, s2[j-1]))
                else:
                    dp[i][j] = delete_cost
                    ops[i][j] = ops[i-1][j].copy()
                    ops[i][j].append(('delete', i-1, s1[i-1]))
    
    return ops[m][n]

def normalize_operation(op):
    """Нормалізує операцію для використання як ключ у графі"""
    if op[0] == 'insert':
        return f"I({op[2]})"
    elif op[0] == 'delete':
        return f"D({op[2]})"
    elif op[0] == 'replace':
        return f"R({op[2]}→{op[3]})"
    else:
        return str(op)

# ============================================================
# 3. ПОБУДОВА ГРАФА ОПЕРАЦІЙ
# ============================================================

def build_operation_graph(tokens, sample_size=1000):
    """
    Будує граф операцій на основі найближчих сусідів.
    """
    # Вибірка унікальних слів для порівняння
    unique = list(set(tokens))
    if len(unique) > sample_size:
        import random
        unique = random.sample(unique, sample_size)
    
    print(f"Порівняння {len(unique)} слів...")
    
    # Граф операцій
    G = nx.DiGraph()
    op_counter = Counter()
    
    # Для кожної пари слів обчислюємо операції
    for i in tqdm(range(min(len(unique), 200))):  # обмеження для прискорення
        for j in range(i+1, min(i+50, len(unique))):
            w1, w2 = unique[i], unique[j]
            
            # Якщо слова дуже різні, пропускаємо
            if abs(len(w1) - len(w2)) > 3:
                continue
            
            ops = compute_edit_operations(w1, w2)
            
            # Додаємо операції до графа
            prev_op = None
            for op in ops:
                op_norm = normalize_operation(op)
                op_counter[op_norm] += 1
                
                if prev_op is not None:
                    G.add_edge(prev_op, op_norm, weight=1)
                prev_op = op_norm
    
    print(f"Граф операцій: {G.number_of_nodes()} вершин, {G.number_of_edges()} ребер")
    
    return G, op_counter

# ============================================================
# 4. АНАЛІЗ ОПЕРАЦІЙ
# ============================================================

def analyze_operations(G, op_counter):
    """Аналізує граф операцій"""
    print("\n📊 АНАЛІЗ ОПЕРАЦІЙ")
    print("=" * 60)
    
    # ТОП-20 операцій
    print("\n  🏆 ТОП-20 операцій:")
    for op, count in op_counter.most_common(20):
        print(f"    {op:20} {count:>5}")
    
    # Статистика графа
    print(f"\n  📈 Статистика графа:")
    print(f"    Вершин: {G.number_of_nodes()}")
    print(f"    Ребер: {G.number_of_edges()}")
    print(f"    Щільність: {nx.density(G):.4f}")
    
    if G.number_of_nodes() > 1:
        print(f"    Середній ступінь: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}")
    
    # Кластери операцій
    if G.number_of_nodes() > 5:
        print(f"\n  🔍 Кластери операцій:")
        # Знаходимо спільноти
        try:
            communities = nx.community.greedy_modularity_communities(G.to_undirected())
            print(f"    Кількість спільнот: {len(communities)}")
            for i, comm in enumerate(communities[:5]):
                print(f"    Спільнота {i+1}: {', '.join(list(comm)[:5])}")
        except:
            print("    (не вдалося знайти спільноти)")
    
    return op_counter

# ============================================================
# 5. SUBIT-ПРОЄКЦІЯ ОПЕРАЦІЙ
# ============================================================

def project_operations_to_subit(G, op_counter):
    """Проєктує операції на SUBIT-64 простір"""
    if G.number_of_nodes() < 3:
        print("⚠️ Замало вершин для SUBIT-проєкції")
        return None
    
    # Створюємо матрицю ознак для операцій
    nodes = list(G.nodes())
    n = len(nodes)
    X = np.zeros((n, n))
    for i, node1 in enumerate(nodes):
        for j, node2 in enumerate(nodes):
            if G.has_edge(node1, node2):
                X[i, j] = G[node1][node2].get('weight', 1)
    
    # PCA
    pca = PCA(n_components=3)
    Z = pca.fit_transform(X)
    
    # Квантуємо в SUBIT-64
    subit_states = []
    for row in Z:
        # Квантуємо кожну вісь на 4 рівні
        who = min(3, int((row[0] - Z[:,0].min()) / (Z[:,0].max() - Z[:,0].min()) * 3.99))
        where = min(3, int((row[1] - Z[:,1].min()) / (Z[:,1].max() - Z[:,1].min()) * 3.99))
        when = min(3, int((row[2] - Z[:,2].min()) / (Z[:,2].max() - Z[:,2].min()) * 3.99))
        
        # Перетворюємо на бінарні рядки
        bigram_map = {0: '00', 1: '01', 2: '10', 3: '11'}
        state = bigram_map[who] + bigram_map[where] + bigram_map[when]
        subit_states.append(state)
    
    print(f"\n  🌐 SUBIT-проєкція:")
    print(f"    Унікальних SUBIT-станів: {len(set(subit_states))}")
    print(f"    Найчастіші стани:")
    for state, count in Counter(subit_states).most_common(10):
        print(f"      {state}: {count}")
    
    return subit_states

# ============================================================
# 6. ОСНОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("=" * 70)
    print("VOYNICH-TOPOS · Experiment H2")
    print("Morphological Dynamics of the Herbal Section")
    print("=" * 70)
    
    # 1. Завантаження
    print("\n📂 Завантаження корпусу...")
    tokens = load_voynich_corpus('data/raw/voynich_eva.txt')
    print(f"  Загалом токенів: {len(tokens):,}")
    print(f"  Унікальних слів: {len(set(tokens)):,}")
    
    # 2. Побудова графа операцій
    print("\n🔧 Побудова графа операцій...")
    G, op_counter = build_operation_graph(tokens, sample_size=500)
    
    # 3. Аналіз операцій
    op_counter = analyze_operations(G, op_counter)
    
    # 4. SUBIT-проєкція
    subit_states = project_operations_to_subit(G, op_counter)
    
    # 5. Збереження
    print("\n💾 Збереження результатів...")
    Path('results').mkdir(exist_ok=True)
    
    results = {
        'tokens_count': len(tokens),
        'unique_words': len(set(tokens)),
        'operations': {
            'top_20': op_counter.most_common(20),
            'graph': {
                'nodes': G.number_of_nodes(),
                'edges': G.number_of_edges(),
                'density': nx.density(G),
            }
        },
        'subit_states': subit_states[:100] if subit_states else None,
    }
    
    with open('results/h2_operations.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    # Збереження графа для візуалізації
    nx.write_graphml(G, 'results/h2_operation_graph.graphml')
    
    print("\n✅ ГОТОВО!")
    print("   Результати збережено в results/h2_operations.json")
    print("   Граф збережено в results/h2_operation_graph.graphml")

if __name__ == '__main__':
    main()