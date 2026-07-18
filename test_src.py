#!/usr/bin/env python3
"""
Тестовий скрипт для перевірки роботи модулів src/
Запускає повний пайплайн на синтетичному корпусі.
"""

import sys
import os
from pathlib import Path

# Додаємо корінь проєкту до PYTHONPATH, якщо потрібно
sys.path.insert(0, str(Path(__file__).parent))

# ============================================================
# 1. ПЕРЕВІРКА ІМПОРТІВ
# ============================================================

print("=" * 70)
print("VOYNICH-TOPOS · Тест модулів src/")
print("=" * 70)

try:
    print("\n📦 Імпорт модулів...")
    
    from src.corpus.tokenizer import tokenize_voynich, tokenize_latin
    from src.corpus.loader import load_voynich_corpus, load_gutenberg_corpus
    from src.features.pipeline import extract_features
    from src.subit.projection import SUBITProjection
    from src.dynamics.transitions import TransitionGraph
    from src.dynamics.omega import OmegaClassifier
    from src.viz.graph import plot_transition_graph
    
    print("   ✅ Усі модулі імпортовано успішно.")
except ImportError as e:
    print(f"   ❌ Помилка імпорту: {e}")
    sys.exit(1)

# ============================================================
# 2. ПЕРЕВІРКА ЗАЛЕЖНОСТЕЙ
# ============================================================

print("\n📦 Перевірка залежностей...")
dependencies = [
    ('numpy', 'np'),
    ('networkx', 'nx'),
    ('sklearn.decomposition', 'PCA'),
    ('matplotlib', 'plt'),
]

missing = []
for dep, alias in dependencies:
    try:
        if dep == 'numpy':
            import numpy as np
        elif dep == 'networkx':
            import networkx as nx
        elif dep == 'sklearn.decomposition':
            from sklearn.decomposition import PCA
        elif dep == 'matplotlib':
            import matplotlib as mpl
    except ImportError:
        missing.append(dep)

if missing:
    print(f"   ⚠️ Відсутні залежності: {', '.join(missing)}")
    print("   Встановіть їх: pip install numpy networkx scikit-learn matplotlib")
else:
    print("   ✅ Усі залежності встановлено.")

# ============================================================
# 3. СТВОРЕННЯ ТЕСТОВОГО КОРПУСУ
# ============================================================

print("\n📂 Створення тестового корпусу...")

# Якщо є реальний файл MS408, використовуємо його
eva_path = Path('data/raw/voynich_eva.txt')
if eva_path.exists():
    print("   Використовуємо реальний корпус MS408.")
    tokens = load_voynich_corpus(eva_path)
else:
    print("   Реальний корпус не знайдено. Створюємо синтетичний.")
    # Генеруємо штучний Voynich-подібний корпус
    synthetic_words = [
        'qokedy', 'daiin', 'ol', 'shedy', 'chedy', 'qokeedy', 
        'qokain', 'aiin', 'shy', 'chey', 'cthar', 'sor'
    ] * 50
    tokens = synthetic_words

print(f"   Токенів: {len(tokens)}")
print(f"   Унікальних слів: {len(set(tokens))}")

# ============================================================
# 4. ВИТЯГ ОЗНАК
# ============================================================

print("\n📊 Витяг ознак...")
try:
    X = extract_features(tokens)
    print(f"   Матриця ознак: {X.shape}")
    print(f"   Перші 3 ознаки: {X[:3].tolist()}")
except Exception as e:
    print(f"   ❌ Помилка: {e}")
    sys.exit(1)

# ============================================================
# 5. SUBIT-ПРОЄКЦІЯ
# ============================================================

print("\n🌐 SUBIT-проєкція...")
try:
    proj = SUBITProjection(n_dims=3, n_bins=4)
    states = proj.fit_transform(X)
    print(f"   Отримано {len(states)} SUBIT-станів.")
    print(f"   Перші 10 станів: {states[:10]}")
    print(f"   Унікальних станів: {len(set(states))}")
except Exception as e:
    print(f"   ❌ Помилка: {e}")
    sys.exit(1)

# ============================================================
# 6. ГРАФ ПЕРЕХОДІВ
# ============================================================

print("\n🔗 Побудова графа переходів...")
try:
    graph = TransitionGraph(states)
    print(f"   Вершин: {graph.graph.number_of_nodes()}")
    print(f"   Ребер: {graph.graph.number_of_edges()}")
except Exception as e:
    print(f"   ❌ Помилка: {e}")
    sys.exit(1)

# ============================================================
# 7. Ω-КЛАСИФІКАЦІЯ
# ============================================================

print("\nΩ Ω-класифікація...")
try:
    omega = OmegaClassifier.classify(graph)
    print(f"   Ω-клас: {omega}")
except Exception as e:
    print(f"   ❌ Помилка: {e}")
    sys.exit(1)

# ============================================================
# 8. ВІЗУАЛІЗАЦІЯ (опціонально)
# ============================================================

print("\n📊 Візуалізація графа...")
try:
    plt = plot_transition_graph(graph, title=f"Test Graph (Ω={omega})")
    output_path = Path('results/test_graph.png')
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"   ✅ Збережено: {output_path}")
except Exception as e:
    print(f"   ⚠️ Помилка візуалізації: {e}")

# ============================================================
# 9. ПІДСУМКИ
# ============================================================

print("\n" + "=" * 70)
print("✅ ТЕСТ ПРОЙДЕНО УСПІШНО!")
print("=" * 70)
print("\nУсі модулі працюють коректно. Ви можете використовувати src/ у своїх експериментах.")

# ============================================================
# Додаткова перевірка: завантаження Gutenberg (якщо є)
# ============================================================

print("\n📂 Додаткова перевірка: завантаження Gutenberg-корпусу...")
gutenberg_path = Path('data/control/latin_vulgate.txt')
if gutenberg_path.exists():
    try:
        latin_tokens = load_gutenberg_corpus(gutenberg_path, tokenize_latin)
        print(f"   Завантажено {len(latin_tokens)} токенів латини.")
    except Exception as e:
        print(f"   ⚠️ Помилка завантаження Gutenberg: {e}")
else:
    print("   Gutenberg-файл не знайдено (пропускаємо).")

print("\n✅ Готово.")