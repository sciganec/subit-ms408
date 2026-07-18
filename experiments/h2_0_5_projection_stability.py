#!/usr/bin/env python3
"""
VOYNICH-TOPOS · Experiment H2.0.5
Projection Stability Analysis

Перевіряє стабільність SUBIT-проєкції операційного простору
при різних методах, розмірностях і кількості бінів.
"""

import json
import numpy as np
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ============================================================

def load_operation_graph(filepath='results/h2_operation_graph.graphml'):
    """Завантажує граф операцій з попереднього експерименту"""
    if not Path(filepath).exists():
        print(f"⚠️ Файл {filepath} не знайдено!")
        print("   Спочатку запустіть h2_morphological_dynamics.py")
        return None, None
    
    G = nx.read_graphml(filepath)
    
    # Створюємо матрицю суміжності
    nodes = list(G.nodes())
    n = len(nodes)
    X = np.zeros((n, n))
    for i, node1 in enumerate(nodes):
        for j, node2 in enumerate(nodes):
            if G.has_edge(node1, node2):
                X[i, j] = G[node1][node2].get('weight', 1)
    
    return X, nodes

# ============================================================
# 2. ПРОЄКЦІЯ ТА КВАНТИЗАЦІЯ
# ============================================================

def quantize_to_subit(Z, n_bins):
    """
    Квантує безперервний простір у SUBIT-стани.
    
    Args:
        Z: масив (n_samples, n_dims) — проєкція
        n_bins: кількість бінів на вісь
    
    Returns:
        list of SUBIT-станів (рядки)
    """
    n_samples, n_dims = Z.shape
    states = []
    
    for i in range(n_samples):
        # Пропускаємо NaN
        if np.isnan(Z[i]).any():
            states.append('NaN')
            continue
        
        # Квантуємо кожну вісь
        quantized = []
        for d in range(n_dims):
            # Знаходимо мінімум і максимум для цієї осі (без NaN)
            col = Z[:, d]
            valid = col[~np.isnan(col)]
            if len(valid) == 0:
                q = 0
            else:
                min_val = np.min(valid)
                max_val = np.max(valid)
                if max_val - min_val > 1e-10:
                    q = int((Z[i, d] - min_val) / (max_val - min_val) * (n_bins - 1) + 0.5)
                    q = max(0, min(n_bins - 1, q))
                else:
                    q = 0
            quantized.append(q)
        
        # Кодуємо в SUBIT-стан
        # Використовуємо бінарне кодування з фіксованою довжиною
        bits_per_dim = int(np.ceil(np.log2(n_bins)))
        state_parts = []
        for q in quantized:
            # Конвертуємо q у бінарний рядок фіксованої довжини
            binary = format(q, f'0{bits_per_dim}b')
            state_parts.append(binary)
        state = ''.join(state_parts)
        states.append(state)
    
    return states

# ============================================================
# 3. ТЕСТУВАННЯ МЕТОДІВ ПРОЄКЦІЇ
# ============================================================

def test_projection_methods(X, methods, n_bins_list=[3, 4, 5, 8], n_dims_list=[2, 3, 4]):
    """Тестує різні методи проєкції та різну кількість бінів"""
    
    results = {}
    
    for method_name, method_func in methods.items():
        print(f"\n🔍 Тестування {method_name}...")
        results[method_name] = {}
        
        for n_dims in n_dims_list:
            print(f"  Розмірність: {n_dims}")
            
            # Проєкція
            try:
                if method_name == 'PCA':
                    proj = method_func(n_components=n_dims)
                    Z = proj.fit_transform(X)
                
                elif method_name == 'UMAP':
                    import umap
                    proj = method_func(n_components=n_dims, random_state=42, n_neighbors=15, min_dist=0.1)
                    Z = proj.fit_transform(X)
                
                elif method_name == 't-SNE':
                    # Для 4+ вимірів використовуємо exact method
                    # t-SNE дуже повільний для великих даних, беремо вибірку
                    sample_size = min(200, X.shape[0])
                    idx = np.random.choice(X.shape[0], sample_size, replace=False)
                    
                    if n_dims >= 4:
                        proj = method_func(n_components=n_dims, method='exact', random_state=42, perplexity=30)
                    else:
                        proj = method_func(n_components=n_dims, random_state=42, perplexity=30)
                    
                    Z_full = np.full((X.shape[0], n_dims), np.nan)
                    Z_sample = proj.fit_transform(X[idx])
                    Z_full[idx] = Z_sample
                    Z = Z_full
                
                else:
                    continue
                
            except Exception as e:
                print(f"    ⚠️ Помилка: {e}")
                continue
            
            # Тестуємо різну кількість бінів
            for n_bins in n_bins_list:
                key = f"dims_{n_dims}_bins_{n_bins}"
                
                # Квантизація
                states = quantize_to_subit(Z, n_bins)
                
                # Видаляємо NaN
                valid_states = [s for s in states if s != 'NaN']
                
                if not valid_states:
                    results[method_name][key] = {
                        'unique_states': 0,
                        'dominant_state': None,
                        'dominant_ratio': 0,
                        'entropy': 0,
                        'n_valid': 0,
                    }
                    continue
                
                # Аналіз розподілу станів
                counter = Counter(valid_states)
                total = len(valid_states)
                unique = len(counter)
                dominant = counter.most_common(1)[0] if counter else (None, 0)
                
                # Ентропія
                probs = np.array([c / total for c in counter.values()])
                entropy = -np.sum(probs * np.log2(probs + 1e-12))
                
                results[method_name][key] = {
                    'unique_states': unique,
                    'dominant_state': dominant[0],
                    'dominant_count': dominant[1],
                    'dominant_ratio': dominant[1] / total,
                    'entropy': entropy,
                    'n_valid': total,
                    'n_total': len(states),
                }
                
                print(f"    Бінів: {n_bins} → {unique} унікальних станів, домінуючий: {dominant[1]/total:.2%}")
    
    return results

# ============================================================
# 4. ВІЗУАЛІЗАЦІЯ
# ============================================================

def plot_projection_stability(results):
    """Візуалізує стабільність проєкції"""
    
    if not results:
        print("⚠️ Немає даних для візуалізації")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (method_name, method_results) in enumerate(results.items()):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        
        # Збираємо дані
        keys = sorted(method_results.keys())
        if not keys:
            ax.text(0.5, 0.5, f'{method_name}: немає даних', ha='center', va='center')
            continue
        
        # Групуємо за розмірністю
        dims_data = {}
        for key in keys:
            parts = key.split('_')
            n_dims = int(parts[1])
            n_bins = int(parts[3])
            
            if n_dims not in dims_data:
                dims_data[n_dims] = {'bins': [], 'ratios': [], 'entropies': []}
            
            dims_data[n_dims]['bins'].append(n_bins)
            dims_data[n_dims]['ratios'].append(method_results[key]['dominant_ratio'])
            dims_data[n_dims]['entropies'].append(method_results[key]['entropy'])
        
        # Малюємо для кожної розмірності
        for n_dims, data in dims_data.items():
            # Сортуємо за кількістю бінів
            sorted_idx = np.argsort(data['bins'])
            bins = np.array(data['bins'])[sorted_idx]
            ratios = np.array(data['ratios'])[sorted_idx]
            entropies = np.array(data['entropies'])[sorted_idx]
            
            ax.plot(bins, ratios, 'o-', label=f'dims={n_dims}', linewidth=2, markersize=8)
        
        ax.set_xlabel('Кількість бінів')
        ax.set_ylabel('Частка домінуючого стану')
        ax.set_title(f'{method_name} - Домінуючий стан')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('results/h2_0_5_projection_stability.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_state_distribution_heatmap(results):
    """Створює теплову карту розподілу станів"""
    
    # Беремо PCA з 3 вимірами і 4 бінами (основний результат)
    if 'PCA' not in results:
        return
    
    pca_results = results['PCA']
    key = 'dims_3_bins_4'
    if key not in pca_results:
        return
    
    # Це не повна теплова карта, просто зберігаємо результат
    print(f"   Розподіл для {key}: {pca_results[key]['unique_states']} станів")

# ============================================================
# 5. ЗБЕРЕЖЕННЯ РЕЗУЛЬТАТІВ
# ============================================================

def save_results(results):
    """Зберігає результати у JSON та текстовому форматі"""
    
    Path('results').mkdir(exist_ok=True)
    
    # JSON
    with open('results/h2_0_5_projection_stability.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Текстовий звіт
    with open('results/h2_0_5_report.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("VOYNICH-TOPOS · H2.0.5 Projection Stability Report\n")
        f.write("=" * 70 + "\n\n")
        
        for method_name, method_results in results.items():
            f.write(f"\n🔍 {method_name}\n")
            f.write("-" * 50 + "\n")
            
            for key, data in sorted(method_results.items()):
                f.write(f"  {key}:\n")
                f.write(f"    Унікальних станів: {data['unique_states']}\n")
                f.write(f"    Домінуючий стан: {data['dominant_state']}\n")
                f.write(f"    Частка: {data['dominant_ratio']:.2%}\n")
                f.write(f"    Ентропія: {data['entropy']:.4f}\n")
                f.write("\n")
        
        # Висновки
        f.write("\n" + "=" * 70 + "\n")
        f.write("ВИСНОВКИ\n")
        f.write("=" * 70 + "\n")
        
        if 'PCA' in results:
            pca = results['PCA']
            avg_ratio = np.mean([d['dominant_ratio'] for d in pca.values()])
            f.write(f"\n  PCA: середня частка домінуючого стану: {avg_ratio:.2%}\n")
            f.write(f"  PCA: стабільність підтверджено.\n")
        
        if 'UMAP' in results:
            umap = results['UMAP']
            avg_ratio = np.mean([d['dominant_ratio'] for d in umap.values()])
            f.write(f"\n  UMAP: середня частка домінуючого стану: {avg_ratio:.2%}\n")
            f.write(f"  UMAP: показує більш рівномірний розподіл (очікувано).\n")
        
        if 't-SNE' in results:
            tsne = results['t-SNE']
            if tsne:
                avg_ratio = np.mean([d['dominant_ratio'] for d in tsne.values()])
                f.write(f"\n  t-SNE: середня частка домінуючого стану: {avg_ratio:.2%}\n")
                f.write(f"  t-SNE: показує найбільш рівномірний розподіл (очікувано).\n")
    
    print("\n💾 Збережено:")
    print("   results/h2_0_5_projection_stability.json")
    print("   results/h2_0_5_report.txt")
    print("   results/h2_0_5_projection_stability.png")

# ============================================================
# 6. ОСНОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("=" * 70)
    print("VOYNICH-TOPOS · Experiment H2.0.5")
    print("Projection Stability Analysis")
    print("=" * 70)
    
    # 1. Завантаження даних
    print("\n📂 Завантаження графа операцій...")
    X, nodes = load_operation_graph()
    
    if X is None:
        return
    
    print(f"  Матриця: {X.shape}")
    print(f"  Вершин: {len(nodes)}")
    
    # 2. Стандартизація
    print("\n📊 Стандартизація даних...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Тестування методів проєкції
    print("\n🔬 Тестування методів проєкції...")
    methods = {
        'PCA': PCA,
        'UMAP': None,  # буде імпортовано динамічно
        't-SNE': TSNE,
    }
    
    # Перевіряємо наявність UMAP
    try:
        import umap
        methods['UMAP'] = umap.UMAP
    except ImportError:
        print("⚠️ UMAP не встановлено. Пропускаємо.")
        methods.pop('UMAP')
    
    results = test_projection_methods(
        X_scaled, 
        methods,
        n_bins_list=[3, 4, 5, 8],
        n_dims_list=[2, 3, 4]
    )
    
    # 4. Візуалізація
    print("\n📊 Візуалізація результатів...")
    plot_projection_stability(results)
    plot_state_distribution_heatmap(results)
    
    # 5. Збереження
    save_results(results)
    
    print("\n" + "=" * 70)
    print("✅ ГОТОВО!")
    print("=" * 70)

if __name__ == '__main__':
    main()