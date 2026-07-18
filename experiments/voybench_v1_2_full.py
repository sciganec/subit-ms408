#!/usr/bin/env python3
"""
VoyBench v1.2 — Natural Language Challenge
Повна версія з очищенням текстів Project Gutenberg
"""

import pandas as pd
import json
import re
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import networkx as nx
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. ТОКЕНІЗАЦІЯ ДЛЯ РІЗНИХ МОВ
# ============================================================

def tokenize_voynich(line):
    """Токенізація MS408 (EVA)"""
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    line = re.sub(r'\{[^\}]+\}', '', line)
    line = re.sub(r'[<>{}()\[\]]', '', line)
    tokens = re.split(r'[.,;:\s]+', line)
    return [t.strip() for t in tokens if t.strip() and not t.strip().isdigit()]

def tokenize_latin(text):
    """Токенізація латини (тільки літери)"""
    return re.findall(r'[a-z]+', text.lower())

def tokenize_english(text):
    """Токенізація англійської"""
    return re.findall(r'[a-z]+', text.lower())

def tokenize_italian(text):
    """Токенізація італійської (з діакритиками)"""
    return re.findall(r'[a-zàèéìòù]+', text.lower())

def tokenize_german(text):
    """Токенізація німецької"""
    return re.findall(r'[a-zäöüß]+', text.lower())

# ============================================================
# 2. ОЧИЩЕННЯ ТЕКСТІВ PROJECT GUTENBERG
# ============================================================

def clean_gutenberg_text(text, language='latin'):
    """
    Очищає текст, завантажений з Project Gutenberg.
    Видаляє метадані, заголовки, примітки, залишає тільки основний текст.
    """
    # 1. Видаляємо все до "START OF" і після "END OF"
    start_pattern = r'\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*'
    end_pattern = r'\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*'
    
    start_match = re.search(start_pattern, text, re.IGNORECASE | re.DOTALL)
    end_match = re.search(end_pattern, text, re.IGNORECASE | re.DOTALL)
    
    if start_match:
        text = text[start_match.end():]
    if end_match:
        text = text[:end_match.start()]
    
    # 2. Видаляємо рядки з типовими метаданими
    lines = text.split('\n')
    cleaned_lines = []
    
    skip_patterns = [
        r'^Produced by',
        r'^E-text prepared by',
        r'^Distributed Proofreading',
        r'^Project Gutenberg',
        r'^This eBook is for the use',
        r'^Copyright',
        r'^All rights reserved',
        r'^Transcriber\'s Note',
        r'^\[Illustration',
        r'^\[Image',
        r'^\[Footnote',
        r'^CHAPTER\s+[IVXLCDM]+\s*$',
        r'^BOOK\s+[IVXLCDM]+\s*$',
        r'^PART\s+[IVXLCDM]+\s*$',
        r'^CONTENTS',
        r'^PREFACE',
        r'^INTRODUCTION',
        r'^LIFE OF',
        r'^THE LIFE OF',
        r'^HISTORY OF',
        r'^THE HISTORY OF',
        r'^THE GOSPEL ACCORDING',
        r'^THE BOOK OF',
        r'^[0-9]+\.\s*[A-Z]',  # Нумеровані заголовки
    ]
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        skip = False
        for pattern in skip_patterns:
            if re.search(pattern, line, re.IGNORECASE):
                skip = True
                break
        
        if not skip:
            cleaned_lines.append(line)
    
    # 3. Об'єднуємо назад
    cleaned_text = '\n'.join(cleaned_lines)
    
    # 4. Видаляємо зайві пробіли
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    
    return cleaned_text

def load_and_clean_gutenberg(filepath, tokenizer, language='latin'):
    """Завантажує файл, очищає та токенізує"""
    if not Path(filepath).exists():
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        raw_text = f.read()
    clean_text = clean_gutenberg_text(raw_text, language)
    tokens = tokenizer(clean_text)
    return tokens

# ============================================================
# 3. ГЕНЕРАТОРИ СИНТЕТИЧНИХ КОРПУСІВ
# ============================================================

def generate_random(tokens, seed=42):
    random.seed(seed)
    chars = list(set(''.join(tokens)))
    lengths = [len(w) for w in tokens]
    return [''.join(random.choice(chars) for _ in range(L)) for L in lengths]

def generate_zipf_random(tokens, seed=42):
    random.seed(seed)
    freq = Counter(tokens)
    words = list(freq.keys())
    weights = list(freq.values())
    return random.choices(words, weights=weights, k=len(tokens))

def generate_markov(tokens, order=1, seed=42):
    random.seed(seed)
    model = defaultdict(list)
    for i in range(len(tokens) - order):
        context = tuple(tokens[i:i+order])
        next_word = tokens[i+order]
        model[context].append(next_word)
    if not model:
        return tokens
    start = random.choice(list(model.keys()))
    result = list(start)
    for _ in range(len(tokens) - order):
        context = tuple(result[-order:])
        if context not in model:
            break
        result.append(random.choice(model[context]))
    return result

def apply_substitution(tokens, seed=42):
    random.seed(seed)
    chars = sorted(set(''.join(tokens)))
    shuffled = chars.copy()
    random.shuffle(shuffled)
    mapping = dict(zip(chars, shuffled))
    return [''.join(mapping.get(c, c) for c in w) for w in tokens]

def apply_vigenere(tokens, key="voynich", seed=42):
    random.seed(seed)
    key = key.lower()
    key_chars = [ord(c) - 97 for c in key]
    cipher = []
    key_idx = 0
    for word in tokens:
        new_word = ''
        for c in word:
            if 'a' <= c <= 'z':
                shift = key_chars[key_idx % len(key_chars)]
                new_word += chr((ord(c) - 97 + shift) % 26 + 97)
            else:
                new_word += c
            key_idx += 1
        cipher.append(new_word)
    return cipher

# ============================================================
# 4. ОБЧИСЛЕННЯ EDIT-ОПЕРАЦІЙ
# ============================================================

def compute_edit_operations(s1, s2):
    """Обчислює edit-операції між двома словами"""
    m, n = len(s1), len(s2)
    dp = [[0]*(n+1) for _ in range(m+1)]
    ops = [[[] for _ in range(n+1)] for _ in range(m+1)]
    
    for i in range(1, m+1):
        dp[i][0] = i
        ops[i][0] = [('D', s1[i-1])]
    for j in range(1, n+1):
        dp[0][j] = j
        ops[0][j] = [('I', s2[j-1])]
    
    for i in range(1, m+1):
        for j in range(1, n+1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
                ops[i][j] = ops[i-1][j-1].copy()
            else:
                rep = dp[i-1][j-1] + 1
                ins = dp[i][j-1] + 1
                dele = dp[i-1][j] + 1
                if rep <= ins and rep <= dele:
                    dp[i][j] = rep
                    ops[i][j] = ops[i-1][j-1].copy()
                    ops[i][j].append(('R', s1[i-1], s2[j-1]))
                elif ins <= rep and ins <= dele:
                    dp[i][j] = ins
                    ops[i][j] = ops[i][j-1].copy()
                    ops[i][j].append(('I', s2[j-1]))
                else:
                    dp[i][j] = dele
                    ops[i][j] = ops[i-1][j].copy()
                    ops[i][j].append(('D', s1[i-1]))
    return ops[m][n]

# ============================================================
# 5. КЛАС ДЛЯ ОБЧИСЛЕННЯ ІНВАРІАНТІВ
# ============================================================

class MorphodynamicInvariants:
    """Обчислює 8 інваріантів для корпусу"""
    
    def __init__(self, tokens, name):
        self.tokens = tokens
        self.name = name
        self.op_counter = Counter()
        self.G = None
    
    def compute(self):
        self.zipf_alpha = self._compute_zipf()
        self.heaps_beta = self._compute_heaps()
        self.burstiness = self._compute_burstiness()
        self._build_operation_graph()
        self.graph_density = nx.density(self.G) if self.G else 0
        self.clustering = nx.average_clustering(self.G) if self.G else 0
        self.symmetry_index = self._compute_symmetry()
        self.dominant_subit = self._compute_subit()
        self.subit_transition_entropy = self._compute_subit_entropy()
        return self.to_dict()
    
    def _compute_zipf(self):
        freq = Counter(self.tokens)
        sorted_freq = sorted(freq.values(), reverse=True)
        if len(sorted_freq) < 2:
            return 0
        ranks = np.arange(1, len(sorted_freq)+1)
        log_ranks = np.log(ranks)
        log_freqs = np.log(sorted_freq)
        slope, _, _, _, _ = stats.linregress(log_ranks, log_freqs)
        return -slope
    
    def _compute_heaps(self):
        vocab = set()
        sizes = []
        for i, w in enumerate(self.tokens):
            vocab.add(w)
            if i % 100 == 0 and i > 0:
                sizes.append((i, len(vocab)))
        if len(sizes) < 2:
            return 0
        log_tokens = np.log([s[0] for s in sizes])
        log_vocab = np.log([s[1] for s in sizes])
        slope, _, _, _, _ = stats.linregress(log_tokens, log_vocab)
        return slope
    
    def _compute_burstiness(self):
        freq = Counter(self.tokens)
        bursts = []
        for word, _ in freq.most_common(20):
            pos = [i for i, w in enumerate(self.tokens) if w == word]
            if len(pos) < 2:
                continue
            intervals = np.diff(pos)
            mu = np.mean(intervals)
            sigma = np.std(intervals)
            if mu + sigma > 0:
                bursts.append((sigma - mu) / (sigma + mu))
        return np.mean(bursts) if bursts else 0
    
    def _build_operation_graph(self):
        unique = list(set(self.tokens))
        if len(unique) > 500:
            unique = random.sample(unique, 500)
        self.G = nx.DiGraph()
        for i in range(min(len(unique), 200)):
            for j in range(i+1, min(i+50, len(unique))):
                w1, w2 = unique[i], unique[j]
                if abs(len(w1)-len(w2)) > 3:
                    continue
                ops = compute_edit_operations(w1, w2)
                prev = None
                for op in ops:
                    op_key = str(op)
                    self.op_counter[op_key] += 1
                    if prev:
                        self.G.add_edge(prev, op_key, weight=1)
                    prev = op_key
    
    def _compute_symmetry(self):
        if not self.op_counter:
            return 0
        sym = 0
        total = 0
        for op, cnt in self.op_counter.items():
            inv = None
            if op.startswith("('I'"):
                inv = "('D'" + op[4:]
            elif op.startswith("('D'"):
                inv = "('I'" + op[4:]
            elif op.startswith("('R'"):
                parts = op.split(',')
                if len(parts) >= 3:
                    a = parts[1].strip()
                    b = parts[2].strip().rstrip(')')
                    inv = f"('R', {b}, {a})"
            if inv and inv in self.op_counter:
                sym += min(cnt, self.op_counter[inv])
            total += cnt
        return sym / total if total > 0 else 0
    
    def _compute_subit(self):
        if not self.G or self.G.number_of_nodes() < 3:
            return 0
        nodes = list(self.G.nodes())
        X = np.zeros((len(nodes), len(nodes)))
        for i, n1 in enumerate(nodes):
            for j, n2 in enumerate(nodes):
                if self.G.has_edge(n1, n2):
                    X[i, j] = 1
        try:
            pca = PCA(n_components=3)
            Z = pca.fit_transform(X)
            states = []
            for row in Z:
                q = [int((row[d] - Z[:,d].min()) / (Z[:,d].max() - Z[:,d].min() + 1e-10) * 3.99) for d in range(3)]
                states.append(''.join(str(qi) for qi in q))
            counter = Counter(states)
            if counter:
                return counter.most_common(1)[0][1] / len(states)
        except:
            pass
        return 0
    
    def _compute_subit_entropy(self):
        if len(self.tokens) < 10:
            return 0
        unique = list(set(self.tokens))
        if len(unique) > 200:
            sample = random.sample(unique, 200)
        else:
            sample = unique
        
        chars = set(''.join(sample))
        char_to_idx = {c:i for i,c in enumerate(chars)}
        X = np.zeros((len(sample), len(chars)))
        for i,w in enumerate(sample):
            for c in w:
                if c in char_to_idx:
                    X[i, char_to_idx[c]] += 1
        
        if X.shape[0] < 3:
            return 0
        try:
            pca = PCA(n_components=3)
            Z = pca.fit_transform(X)
            states = []
            for row in Z:
                q = [int((row[d] - Z[:,d].min()) / (Z[:,d].max() - Z[:,d].min() + 1e-10) * 3.99) for d in range(3)]
                states.append(''.join(str(qi) for qi in q))
            trans = defaultdict(Counter)
            for i in range(len(states)-1):
                trans[states[i]][states[i+1]] += 1
            total_entropy = 0
            for from_state, to_counter in trans.items():
                total = sum(to_counter.values())
                for to_state, cnt in to_counter.items():
                    p = cnt / total
                    total_entropy -= p * np.log2(p + 1e-12)
            return total_entropy / len(trans) if trans else 0
        except:
            return 0
    
    def to_dict(self):
        return {
            'corpus': self.name,
            'tokens': len(self.tokens),
            'unique': len(set(self.tokens)),
            'zipf_alpha': self.zipf_alpha,
            'heaps_beta': self.heaps_beta,
            'burstiness': self.burstiness,
            'graph_density': self.graph_density,
            'clustering': self.clustering,
            'symmetry_index': self.symmetry_index,
            'dominant_subit': self.dominant_subit,
            'subit_transition_entropy': self.subit_transition_entropy,
        }

# ============================================================
# 6. ВІЗУАЛІЗАЦІЇ
# ============================================================

def plot_corpus_space(Z, names, explained_variance, title="Corpus Space (PCA)"):
    plt.figure(figsize=(14, 10))
    
    # Кольори
    colors = []
    sizes = []
    for name in names:
        if 'MS408' in name or 'Currier' in name:
            colors.append('red')
            sizes.append(250)
        elif 'Latin' in name or 'English' in name or 'Italian' in name or 'German' in name:
            colors.append('blue')
            sizes.append(120)
        elif 'Cipher' in name or 'Vigenere' in name:
            colors.append('orange')
            sizes.append(120)
        elif 'Markov' in name:
            colors.append('green')
            sizes.append(120)
        elif 'Zipf' in name:
            colors.append('purple')
            sizes.append(120)
        else:
            colors.append('gray')
            sizes.append(100)
    
    plt.scatter(Z[:, 0], Z[:, 1], c=colors, s=sizes, alpha=0.8, edgecolors='black', linewidth=0.5)
    
    for i, name in enumerate(names):
        plt.annotate(name, (Z[i, 0], Z[i, 1]), fontsize=8, alpha=0.9, xytext=(3, 3), textcoords='offset points')
    
    plt.xlabel(f'PC1 ({explained_variance[0]*100:.1f}%)')
    plt.ylabel(f'PC2 ({explained_variance[1]*100:.1f}%)')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.axhline(0, color='black', linewidth=0.5, alpha=0.3)
    plt.axvline(0, color='black', linewidth=0.5, alpha=0.3)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', label='MS408'),
        Patch(facecolor='blue', label='Natural Languages'),
        Patch(facecolor='orange', label='Ciphers'),
        Patch(facecolor='green', label='Markov'),
        Patch(facecolor='purple', label='Zipf_Random'),
        Patch(facecolor='gray', label='Other'),
    ]
    plt.legend(handles=legend_elements, loc='best')
    plt.tight_layout()
    plt.savefig('voybench_v1_2_corpus_space.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_v1_2_corpus_space.png")

def plot_distance_matrix(distances, names):
    """Теплова карта матриці відстаней"""
    plt.figure(figsize=(12, 10))
    df = pd.DataFrame(distances, index=names, columns=names)
    sns.heatmap(df, annot=False, cmap='viridis', square=True, cbar_kws={'label': 'Euclidean Distance'})
    plt.title('Distance Matrix Heatmap')
    plt.tight_layout()
    plt.savefig('voybench_v1_2_distance_heatmap.png', dpi=300)
    plt.close()
    print("✅ Збережено: voybench_v1_2_distance_heatmap.png")

def plot_dendrogram(linkage_matrix, names):
    plt.figure(figsize=(14, 8))
    from scipy.cluster.hierarchy import dendrogram
    dendrogram(linkage_matrix, labels=names, leaf_rotation=45, leaf_font_size=9, color_threshold=0.7*max(linkage_matrix[:,2]))
    plt.xlabel('Corpus')
    plt.ylabel('Distance')
    plt.title('Hierarchical Clustering Dendrogram')
    plt.tight_layout()
    plt.savefig('voybench_v1_2_dendrogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_v1_2_dendrogram.png")

# ============================================================
# 7. ОСНОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("="*70)
    print("VoyBench v1.2 — Natural Language Challenge")
    print("="*70)
    
    # 1. MS408 Herbal
    print("\n📂 MS408 Herbal...")
    herbal = []
    eva_path = Path('data/raw/voynich_eva.txt')
    if eva_path.exists():
        with open(eva_path, 'r', encoding='utf-8') as f:
            for line in f:
                herbal.extend(tokenize_voynich(line))
    else:
        print("   ⚠️ Файл MS408 не знайдено! Створюємо тестові дані...")
        # Для демонстрації створимо синтетичний корпус
        words = ['qokedy', 'daiin', 'ol', 'shedy', 'chedy', 'qokeedy'] * 100
        herbal = [w for w in words]
    print(f"   Токенів: {len(herbal)}")
    
    # 2. Синтетичні корпуси
    print("\n📂 Синтетичні корпуси...")
    synthetic = {
        'Random': generate_random(herbal),
        'Zipf_Random': generate_zipf_random(herbal),
        'Markov-1': generate_markov(herbal, 1),
        'Markov-2': generate_markov(herbal, 2),
        'Substitution_Cipher': apply_substitution(herbal),
    }
    for name, tokens in synthetic.items():
        print(f"   {name}: {len(tokens)} токенів")
    
    # 3. Природні мови (завантаження з Gutenberg)
    print("\n📂 Природні мови...")
    natural = {}
    lang_files = {
        'Latin_Vulgate': ('data/control/latin_vulgate.txt', tokenize_latin, 'latin'),
        'Middle_English': ('data/control/chaucer.txt', tokenize_english, 'english'),
        'Italian_Dante': ('data/control/dante.txt', tokenize_italian, 'italian'),
        'German_Luther': ('data/control/luther.txt', tokenize_german, 'german'),
    }
    
    for name, (fpath, tokenizer, lang) in lang_files.items():
        tokens = load_and_clean_gutenberg(fpath, tokenizer, lang)
        if tokens:
            natural[name] = tokens
            print(f"   {name}: {len(tokens)} токенів")
        else:
            print(f"   ⚠️ {name} не завантажено (файл відсутній)")
    
    # 4. Трансформовані природні мови (шифрування)
    print("\n📂 Трансформовані корпуси...")
    transformed = {}
    for name, tokens in natural.items():
        cipher = apply_substitution(tokens)
        transformed[f'{name}_Cipher'] = cipher
        print(f"   {name}_Cipher: {len(cipher)} токенів")
    
    # 5. Об'єднання всіх корпусів
    all_corpora = {}
    all_corpora['MS408_Herbal'] = herbal
    all_corpora.update(synthetic)
    all_corpora.update(natural)
    all_corpora.update(transformed)
    
    print(f"\n📊 Загалом корпусів: {len(all_corpora)}")
    
    # 6. Обчислення інваріантів
    print("\n🔬 Обчислення інваріантів...")
    results = {}
    for name, tokens in all_corpora.items():
        print(f"   {name}...")
        inv = MorphodynamicInvariants(tokens, name)
        results[name] = inv.compute()
    
    # 7. Збереження результатів у JSON
    with open('voybench_v1_2_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("✅ Збережено: voybench_v1_2_results.json")
    
    # 8. Побудова матриці ознак
    names = list(results.keys())
    features = ['zipf_alpha', 'heaps_beta', 'burstiness', 'graph_density', 
                'clustering', 'symmetry_index', 'dominant_subit', 
                'subit_transition_entropy']
    
    X = []
    for name in names:
        X.append([results[name].get(f, 0) for f in features])
    X = np.array(X)
    
    # 9. Стандартизація та PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    Z = pca.fit_transform(X_scaled)
    
    print(f"\n📊 PCA:")
    print(f"   PC1: {pca.explained_variance_ratio_[0]*100:.1f}%")
    print(f"   PC2: {pca.explained_variance_ratio_[1]*100:.1f}%")
    
    # 10. Матриця відстаней (Euclidean)
    from scipy.spatial.distance import pdist, squareform
    distances = squareform(pdist(X_scaled, metric='euclidean'))
    
    # 11. Найближчі до MS408
    ms408_idx = names.index('MS408_Herbal')
    nearest = []
    for i, name in enumerate(names):
        if i != ms408_idx:
            nearest.append((name, distances[ms408_idx][i]))
    nearest.sort(key=lambda x: x[1])
    
    print("\n📏 НАЙБЛИЖЧІ ДО MS408_Herbal:")
    print("-"*50)
    for name, d in nearest[:10]:
        print(f"   {name:30} {d:.4f}")
    
    # 12. Ієрархічна кластеризація
    from scipy.cluster.hierarchy import linkage
    linkage_matrix = linkage(X_scaled, method='ward')
    
    # 13. Візуалізації
    print("\n📊 Генерація візуалізацій...")
    plot_corpus_space(Z, names, pca.explained_variance_ratio_)
    plot_distance_matrix(distances, names)
    plot_dendrogram(linkage_matrix, names)
    
    # 14. Збереження додаткових даних
    data = {
        'names': names,
        'features': features,
        'X': X.tolist(),
        'X_scaled': X_scaled.tolist(),
        'Z': Z.tolist(),
        'explained_variance': pca.explained_variance_ratio_.tolist(),
        'distances': distances.tolist(),
        'nearest': nearest,
        'results': results
    }
    with open('voybench_v1_2_full_data.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("✅ Збережено: voybench_v1_2_full_data.json")
    
    print("\n" + "="*70)
    print("✅ VOYBENCH v1.2 ЗАВЕРШЕНО!")
    print("="*70)
    print("\nЗгенеровано файли:")
    print("  voybench_v1_2_results.json              - результати інваріантів")
    print("  voybench_v1_2_corpus_space.png          - PCA проєкція")
    print("  voybench_v1_2_distance_heatmap.png      - теплова карта відстаней")
    print("  voybench_v1_2_dendrogram.png            - дендрограма")
    print("  voybench_v1_2_full_data.json            - повні структуровані дані")

if __name__ == '__main__':
    main()