#!/usr/bin/env python3
"""
VoyBench · PCA + Hierarchical Clustering
Геометрія морфодинамічного простору MS408
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import zscore
import seaborn as sns

# ============================================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ============================================================

def load_results(filename='voybench_v1_1_results.json'):
    """Завантажує результати VoyBench"""
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

def build_feature_matrix(results):
    """Будує матрицю ознак з інваріантів"""
    features = [
        'zipf_alpha',
        'heaps_beta',
        'burstiness',
        'graph_density',
        'clustering',
        'symmetry_index',
        'dominant_subit',
        'subit_transition_entropy'
    ]
    
    names = []
    X = []
    
    for name, data in results.items():
        names.append(name)
        row = [data.get(f, 0) for f in features]
        X.append(row)
    
    return np.array(X), names, features

# ============================================================
# 2. СТАНДАРТИЗАЦІЯ
# ============================================================

def standardize(X):
    """Стандартизує матрицю ознак"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

# ============================================================
# 3. МАТРИЦЯ ВІДСТАНЕЙ
# ============================================================

def compute_distance_matrix(X_scaled, names):
    """Обчислює евклідову матрицю відстаней"""
    D = pdist(X_scaled, metric='euclidean')
    D_matrix = squareform(D)
    return D_matrix

def find_nearest(distances, names, target='MS408_Herbal'):
    """Знаходить найближчих сусідів до цільового корпусу"""
    idx = names.index(target)
    distances_to_target = distances[idx]
    
    # Сортуємо за відстанню
    sorted_indices = np.argsort(distances_to_target)
    nearest = []
    for i in sorted_indices[1:]:  # пропускаємо сам target
        if distances_to_target[i] < np.inf:
            nearest.append((names[i], distances_to_target[i]))
    
    return nearest

# ============================================================
# 4. PCA
# ============================================================

def perform_pca(X_scaled, names):
    """Виконує PCA та повертає проєкцію"""
    pca = PCA(n_components=2)
    Z = pca.fit_transform(X_scaled)
    explained_variance = pca.explained_variance_ratio_
    return Z, pca, explained_variance

# ============================================================
# 5. ІЄРАРХІЧНА КЛАСТЕРИЗАЦІЯ
# ============================================================

def perform_clustering(X_scaled, names, method='ward'):
    """Виконує ієрархічну кластеризацію"""
    linkage_matrix = linkage(X_scaled, method=method)
    return linkage_matrix

# ============================================================
# 6. ВІЗУАЛІЗАЦІЇ
# ============================================================

def plot_pca(Z, names, explained_variance, title="PCA: Corpus Space"):
    """Візуалізує PCA-проєкцію"""
    plt.figure(figsize=(12, 10))
    
    # Кольори для різних типів корпусів
    colors = []
    markers = []
    for name in names:
        if 'MS408' in name:
            colors.append('red')
            markers.append('*')
        elif 'Random' in name and 'Zipf' not in name:
            colors.append('gray')
            markers.append('o')
        elif 'Markov' in name:
            colors.append('blue')
            markers.append('s')
        elif 'Cipher' in name:
            colors.append('orange')
            markers.append('D')
        elif 'Zipf' in name:
            colors.append('green')
            markers.append('^')
        else:
            colors.append('purple')
            markers.append('o')
    
    # Розмір для MS408
    sizes = [200 if 'MS408' in n else 100 for n in names]
    
    # Точки
    scatter = plt.scatter(Z[:, 0], Z[:, 1], 
                          c=colors, 
                          s=sizes,
                          alpha=0.8,
                          edgecolors='black',
                          linewidth=0.5)
    
    # Підписи
    for i, name in enumerate(names):
        plt.annotate(name, 
                     (Z[i, 0], Z[i, 1]),
                     fontsize=8,
                     alpha=0.8,
                     xytext=(3, 3),
                     textcoords='offset points')
    
    plt.xlabel(f'PC1 ({explained_variance[0]*100:.1f}%)')
    plt.ylabel(f'PC2 ({explained_variance[1]*100:.1f}%)')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.axhline(0, color='black', linewidth=0.5, alpha=0.3)
    plt.axvline(0, color='black', linewidth=0.5, alpha=0.3)
    
    # Легенда
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', label='MS408'),
        Patch(facecolor='blue', label='Markov'),
        Patch(facecolor='orange', label='Cipher'),
        Patch(facecolor='green', label='Zipf_Random'),
        Patch(facecolor='gray', label='Random'),
    ]
    plt.legend(handles=legend_elements, loc='best')
    
    plt.tight_layout()
    plt.savefig('voybench_pca_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_pca_plot.png")

def plot_dendrogram(linkage_matrix, names, title="Dendrogram: Morphodynamic Similarity"):
    """Візуалізує дендрограму"""
    plt.figure(figsize=(14, 8))
    
    dendrogram(linkage_matrix, 
               labels=names,
               leaf_rotation=45,
               leaf_font_size=9,
               color_threshold=0.7 * max(linkage_matrix[:, 2]))
    
    plt.xlabel('Corpus')
    plt.ylabel('Distance')
    plt.title(title)
    plt.tight_layout()
    plt.savefig('voybench_dendrogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_dendrogram.png")

def plot_heatmap(distances, names, title="Distance Matrix Heatmap"):
    """Візуалізує теплову карту матриці відстаней"""
    plt.figure(figsize=(12, 10))
    
    # Створюємо DataFrame для seaborn
    df = pd.DataFrame(distances, index=names, columns=names)
    
    sns.heatmap(df, 
                annot=False, 
                cmap='viridis',
                square=True,
                cbar_kws={'label': 'Euclidean Distance'},
                linewidths=0.5,
                linecolor='white')
    
    plt.title(title)
    plt.tight_layout()
    plt.savefig('voybench_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_heatmap.png")

def plot_loading_vectors(Z, pca, features, names):
    """Візуалізує факторні навантаження"""
    plt.figure(figsize=(10, 8))
    
    # Точки корпусів
    plt.scatter(Z[:, 0], Z[:, 1], alpha=0.5)
    for i, name in enumerate(names):
        plt.annotate(name, (Z[i, 0], Z[i, 1]), fontsize=8)
    
    # Вектори навантажень
    loadings = pca.components_.T
    scale = 3
    for i, feature in enumerate(features):
        plt.arrow(0, 0, 
                  loadings[i, 0] * scale, 
                  loadings[i, 1] * scale,
                  color='red', 
                  alpha=0.6,
                  head_width=0.05,
                  head_length=0.05)
        plt.text(loadings[i, 0] * scale * 1.1, 
                 loadings[i, 1] * scale * 1.1,
                 feature,
                 color='red',
                 fontsize=9)
    
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('Factor Loadings (Feature Contributions)')
    plt.axhline(0, color='black', linewidth=0.5, alpha=0.3)
    plt.axvline(0, color='black', linewidth=0.5, alpha=0.3)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('voybench_loadings.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_loadings.png")

def print_distance_report(nearest, names, distances):
    """Друкує звіт про відстані"""
    print("\n" + "="*70)
    print("MATRIX OF DISTANCES (Euclidean, standardized)")
    print("="*70)
    
    # Знаходимо індекс MS408
    ms408_idx = names.index('MS408_Herbal')
    
    print(f"\n📏 DISTANCES FROM MS408_Herbal:")
    print("-"*50)
    for name, dist in nearest[:10]:
        print(f"  {name:25} {dist:.4f}")
    
    print("\n" + "-"*50)
    print("FULL DISTANCE MATRIX:")
    print("-"*50)
    
    # Визначаємо ширину для назв
    max_name_len = max(len(n) for n in names)
    col_width = max(10, max_name_len + 2)
    
    # Заголовок
    print(f"{'':>{col_width}}", end="")
    for name in names:
        print(f"{name[:col_width-2]:>{col_width}}", end="")
    print()
    
    # Рядки
    for i, name in enumerate(names):
        print(f"{name[:col_width-2]:>{col_width}}", end="")
        for j in range(len(names)):
            if i == j:
                print(f"{'0.0000':>{col_width}}", end="")
            else:
                print(f"{distances[i][j]:>{col_width}.4f}", end="")
        print()

# ============================================================
# 7. ГОЛОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("="*70)
    print("VoyBench · PCA + Hierarchical Clustering")
    print("Геометрія морфодинамічного простору MS408")
    print("="*70)
    
    # 1. Завантаження даних
    print("\n📂 Завантаження результатів...")
    results = load_results('voybench_v1_1_results.json')
    print(f"   Знайдено корпусів: {len(results)}")
    
    # 2. Матриця ознак
    print("\n📊 Побудова матриці ознак...")
    X, names, features = build_feature_matrix(results)
    print(f"   Розмірність: {X.shape}")
    print(f"   Інваріанти: {', '.join(features)}")
    
    # 3. Стандартизація
    print("\n📊 Стандартизація...")
    X_scaled, scaler = standardize(X)
    
    # 4. Матриця відстаней
    print("\n📊 Обчислення матриці відстаней...")
    distances = compute_distance_matrix(X_scaled, names)
    
    # 5. Найближчі сусіди
    nearest = find_nearest(distances, names)
    print("\n📊 Найближчі до MS408_Herbal:")
    for name, dist in nearest[:5]:
        print(f"   {name}: {dist:.4f}")
    
    # 6. PCA
    print("\n📊 PCA...")
    Z, pca, explained_variance = perform_pca(X_scaled, names)
    print(f"   Пояснена дисперсія: PC1={explained_variance[0]*100:.1f}%, PC2={explained_variance[1]*100:.1f}%")
    
    # 7. Ієрархічна кластеризація
    print("\n📊 Ієрархічна кластеризація...")
    linkage_matrix = perform_clustering(X_scaled, names)
    
    # 8. Візуалізації
    print("\n📊 Генерація візуалізацій...")
    plot_pca(Z, names, explained_variance)
    plot_dendrogram(linkage_matrix, names)
    plot_heatmap(distances, names)
    plot_loading_vectors(Z, pca, features, names)
    
    # 9. Звіт
    print_distance_report(nearest, names, distances)
    
    # 10. Збереження даних
    print("\n💾 Збереження даних...")
    data = {
        'names': names,
        'features': features,
        'X': X.tolist(),
        'X_scaled': X_scaled.tolist(),
        'Z': Z.tolist(),
        'explained_variance': explained_variance.tolist(),
        'distances': distances.tolist(),
        'nearest': nearest
    }
    with open('voybench_pca_data.json', 'w') as f:
        json.dump(data, f, indent=2)
    print("✅ Збережено: voybench_pca_data.json")
    
    print("\n" + "="*70)
    print("✅ ГОТОВО!")
    print("="*70)
    print("\nЗгенеровано файли:")
    print("  voybench_pca_plot.png    - PCA проєкція")
    print("  voybench_dendrogram.png  - Дендрограма")
    print("  voybench_heatmap.png     - Теплова карта відстаней")
    print("  voybench_loadings.png    - Факторні навантаження")
    print("  voybench_pca_data.json   - Структуровані дані")

if __name__ == '__main__':
    main()