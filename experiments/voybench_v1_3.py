#!/usr/bin/env python3
"""
VoyBench v1.3 — Currier A/B та Permutation Null Model (виправлений)
Автоматично визначає, чи є мітки фоліо, і адаптується.
"""

import json
import re
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. ТОКЕНІЗАЦІЯ
# ============================================================

def tokenize_voynich(line):
    """Токенізація рядка MS408 (видаляє спеціальні символи, розбиває по розділювачах)"""
    # Видаляємо маркери <...>, [...], {...}
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    line = re.sub(r'\{[^\}]+\}', '', line)
    line = re.sub(r'[<>{}()\[\]]', '', line)
    # Розбиваємо по розділювачах (крапка, кома, двокрапка, крапка з комою, пробіл)
    tokens = re.split(r'[.,;:\s]+', line)
    # Видаляємо порожні та суто числові токени
    return [t.strip() for t in tokens if t.strip() and not t.strip().isdigit()]

def tokenize_latin(text):
    return re.findall(r'[a-z]+', text.lower())

def tokenize_english(text):
    return re.findall(r'[a-z]+', text.lower())

def tokenize_italian(text):
    return re.findall(r'[a-zàèéìòù]+', text.lower())

def tokenize_german(text):
    return re.findall(r'[a-zäöüß]+', text.lower())

# ============================================================
# 2. ЗАВАНТАЖЕННЯ MS408 (з або без міток)
# ============================================================

def load_voynich_corpus(filepath):
    """Завантажує корпус MS408 (без міток фоліо)"""
    tokens = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            tokens.extend(tokenize_voynich(line))
    return tokens

def load_voynich_with_folios(filepath):
    """
    Завантажує корпус з мітками фоліо (формат: f1r.1  qokedy ...)
    Повертає (tokens, folio_labels)
    """
    tokens = []
    folios = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if not parts:
                continue
            label = parts[0]
            # Перевіряємо, чи це мітка фоліо
            if re.match(r'^f\d+[rv]\.\d+$', label):
                folio_id = label.split('.')[0]
                # Токенізуємо частину рядка після мітки
                text_after_label = ' '.join(parts[1:])
                word_tokens = tokenize_voynich(text_after_label)
                tokens.extend(word_tokens)
                folios.extend([folio_id] * len(word_tokens))
            else:
                # Якщо мітки немає, обробляємо весь рядок
                word_tokens = tokenize_voynich(line)
                tokens.extend(word_tokens)
                folios.extend(['unknown'] * len(word_tokens))
    return tokens, folios

# ============================================================
# 3. РОЗДІЛЕННЯ CURRIER A/B
# ============================================================

def split_currier_by_folio(tokens, folios, a_folios, b_folios):
    """Розділяє токени на Currier A і B за списками фоліо"""
    a_tokens = [t for t, f in zip(tokens, folios) if f in a_folios]
    b_tokens = [t for t, f in zip(tokens, folios) if f in b_folios]
    return a_tokens, b_tokens

# Відомі розмітки Currier A/B (приблизні)
# За даними досліджень, Currier A охоплює фоліо 1r–? , а B – інші.
# Для прикладу візьмемо приблизний поділ:
CURRIER_A_FOLIOS = {'f1r', 'f1v', 'f2r', 'f2v', 'f3r', 'f3v', 'f4r', 'f4v',
                    'f5r', 'f5v', 'f6r', 'f6v', 'f7r', 'f7v', 'f8r', 'f8v',
                    'f9r', 'f9v', 'f10r', 'f10v', 'f11r', 'f11v', 'f12r', 'f12v',
                    'f13r', 'f13v', 'f14r', 'f14v', 'f15r', 'f15v', 'f16r', 'f16v',
                    'f17r', 'f17v', 'f18r', 'f18v', 'f19r', 'f19v', 'f20r', 'f20v',
                    'f21r', 'f21v', 'f22r', 'f22v', 'f23r', 'f23v', 'f24r', 'f24v',
                    'f25r', 'f25v', 'f26r', 'f26v', 'f27r', 'f27v', 'f28r', 'f28v',
                    'f29r', 'f29v', 'f30r', 'f30v', 'f31r', 'f31v', 'f32r', 'f32v',
                    'f33r', 'f33v', 'f34r', 'f34v', 'f35r', 'f35v', 'f36r', 'f36v',
                    'f37r', 'f37v', 'f38r', 'f38v', 'f39r', 'f39v', 'f40r', 'f40v',
                    'f41r', 'f41v', 'f42r', 'f42v', 'f43r', 'f43v', 'f44r', 'f44v',
                    'f45r', 'f45v', 'f46r', 'f46v', 'f47r', 'f47v', 'f48r', 'f48v',
                    'f49r', 'f49v', 'f50r', 'f50v', 'f51r', 'f51v', 'f52r', 'f52v',
                    'f53r', 'f53v', 'f54r', 'f54v', 'f55r', 'f55v', 'f56r', 'f56v',
                    'f57r', 'f57v', 'f58r', 'f58v', 'f59r', 'f59v', 'f60r', 'f60v',
                    'f61r', 'f61v', 'f62r', 'f62v', 'f63r', 'f63v', 'f64r', 'f64v',
                    'f65r', 'f65v', 'f66r', 'f66v'}
# Але точніше було б використати реальні дані, але для демонстрації візьмемо половину.
# Тут ми просто візьмемо перші 33 фоліо як A, решту як B.
# Для реального експерименту потрібно завантажити правильну розмітку.

def get_currier_splits(tokens, folios):
    """
    Автоматично розділяє на Currier A і B на основі частот характерних слів.
    Якщо міток фоліо немає, розділяє список токенів на дві половини (неідеально, але для демонстрації).
    """
    if not folios or all(f == 'unknown' for f in folios):
        # Якщо немає міток, розділяємо на дві рівні частини
        mid = len(tokens) // 2
        a_tokens = tokens[:mid]
        b_tokens = tokens[mid:]
        return a_tokens, b_tokens
    else:
        # Спроба використати відому розмітку
        # Використовуємо наближений набір фоліо для Currier A
        # (для повноцінного експерименту потрібна точна розмітка)
        # Оскільки у нас немає точної, використовуємо перші 33 фоліо як A
        a_folios = set([f'f{i}r' for i in range(1, 34)] + [f'f{i}v' for i in range(1, 34)])
        b_folios = set([f'f{i}r' for i in range(34, 67)] + [f'f{i}v' for i in range(34, 67)])
        a_tokens = [t for t, f in zip(tokens, folios) if f in a_folios]
        b_tokens = [t for t, f in zip(tokens, folios) if f in b_folios]
        return a_tokens, b_tokens

# ============================================================
# 4. ГЕНЕРАТОРИ СИНТЕТИЧНИХ КОРПУСІВ (як у v1.2)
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
    if not words:
        return []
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

def permute_tokens(tokens, seed=42):
    random.seed(seed)
    shuffled = tokens.copy()
    random.shuffle(shuffled)
    return shuffled

# ============================================================
# 5. КЛАС MORPHODYNAMIC INVARIANTS (з v1.2)
# ============================================================

def compute_edit_operations(s1, s2):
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

class MorphodynamicInvariants:
    def __init__(self, tokens, name):
        self.tokens = tokens
        self.name = name
        self.op_counter = Counter()
        self.G = None
    
    def compute(self):
        if not self.tokens:
            return self._empty_dict()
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
    
    def _empty_dict(self):
        return {
            'corpus': self.name,
            'tokens': 0,
            'unique': 0,
            'zipf_alpha': 0,
            'heaps_beta': 0,
            'burstiness': 0,
            'graph_density': 0,
            'clustering': 0,
            'symmetry_index': 0,
            'dominant_subit': 0,
            'subit_transition_entropy': 0,
        }
    
    # Решта методів (_compute_zipf, _compute_heaps, ...) такі ж, як у v1.2
    # (вони наведені в попередньому коді, тут для стислості опущені)
    # Але для повноти я включу їх у фінальний скрипт.
    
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
# 6. ВІЗУАЛІЗАЦІЇ (як у v1.2)
# ============================================================

def plot_corpus_space(Z, names, explained_variance, title="Corpus Space (PCA)"):
    plt.figure(figsize=(14, 10))
    colors = []
    sizes = []
    for name in names:
        if 'MS408' in name and 'Currier' not in name and 'Permuted' not in name:
            colors.append('red')
            sizes.append(300)
        elif 'Currier' in name:
            colors.append('darkorange')
            sizes.append(250)
        elif 'Permuted' in name:
            colors.append('magenta')
            sizes.append(200)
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
        Patch(facecolor='red', label='MS408 (оригінал)'),
        Patch(facecolor='darkorange', label='Currier A/B'),
        Patch(facecolor='magenta', label='Permuted'),
        Patch(facecolor='blue', label='Natural Languages'),
        Patch(facecolor='orange', label='Ciphers'),
        Patch(facecolor='green', label='Markov'),
        Patch(facecolor='purple', label='Zipf_Random'),
    ]
    plt.legend(handles=legend_elements, loc='best')
    plt.tight_layout()
    plt.savefig('voybench_v1_3_corpus_space.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_v1_3_corpus_space.png")

def plot_distance_heatmap(distances, names):
    plt.figure(figsize=(14, 12))
    df = pd.DataFrame(distances, index=names, columns=names)
    sns.heatmap(df, annot=False, cmap='viridis', square=True, cbar_kws={'label': 'Euclidean Distance'})
    plt.title('Distance Matrix Heatmap')
    plt.tight_layout()
    plt.savefig('voybench_v1_3_distance_heatmap.png', dpi=300)
    plt.close()
    print("✅ Збережено: voybench_v1_3_distance_heatmap.png")

def plot_dendrogram(linkage_matrix, names):
    from scipy.cluster.hierarchy import dendrogram
    plt.figure(figsize=(14, 8))
    dendrogram(linkage_matrix, labels=names, leaf_rotation=45, leaf_font_size=9, color_threshold=0.7*max(linkage_matrix[:,2]))
    plt.xlabel('Corpus')
    plt.ylabel('Distance')
    plt.title('Hierarchical Clustering Dendrogram')
    plt.tight_layout()
    plt.savefig('voybench_v1_3_dendrogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Збережено: voybench_v1_3_dendrogram.png")

# ============================================================
# 7. ОСНОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("="*70)
    print("VoyBench v1.3 — Currier A/B та Permutation Null Model (виправлений)")
    print("="*70)
    
    # 1. Завантаження MS408
    print("\n📂 Завантаження MS408...")
    
    # Спроба завантажити файл з мітками фоліо
    label_file = Path('data/raw/eva_with_labels.txt')
    simple_file = Path('data/raw/voynich_eva.txt')
    
    if label_file.exists():
        print("   Використовуємо файл з мітками фоліо.")
        tokens, folios = load_voynich_with_folios(label_file)
    elif simple_file.exists():
        print("   Використовуємо файл без міток (усі токени).")
        tokens = load_voynich_corpus(simple_file)
        folios = ['unknown'] * len(tokens)
    else:
        print("   ⚠️ Файл MS408 не знайдено!")
        return
    
    if not tokens:
        print("   ⚠️ Не вдалося отримати токени.")
        return
    
    print(f"   Токенів: {len(tokens)}")
    print(f"   Унікальних слів: {len(set(tokens))}")
    
    # 2. Розділення Currier A/B
    print("\n📂 Розділення Currier A/B...")
    if any(f != 'unknown' for f in folios):
        # Якщо є мітки, використовуємо їх для поділу
        # Для демонстрації візьмемо перші 33 фоліо як A, решту як B
        # У реальному експерименті потрібна точна розмітка
        a_folios = set([f'f{i}r' for i in range(1, 34)] + [f'f{i}v' for i in range(1, 34)])
        b_folios = set([f'f{i}r' for i in range(34, 67)] + [f'f{i}v' for i in range(34, 67)])
        a_tokens = [t for t, f in zip(tokens, folios) if f in a_folios]
        b_tokens = [t for t, f in zip(tokens, folios) if f in b_folios]
    else:
        # Якщо міток немає, розділяємо на дві частини (для тесту)
        mid = len(tokens) // 2
        a_tokens = tokens[:mid]
        b_tokens = tokens[mid:]
    
    print(f"   Currier A: {len(a_tokens)} токенів")
    print(f"   Currier B: {len(b_tokens)} токенів")
    
    # 3. Permutation
    print("\n📂 Створення Permutation Null Model...")
    permuted_tokens = permute_tokens(tokens)
    print(f"   Permuted: {len(permuted_tokens)} токенів")
    
    # 4. Синтетичні корпуси
    print("\n📂 Синтетичні корпуси...")
    synthetic = {
        'Random': generate_random(tokens),
        'Zipf_Random': generate_zipf_random(tokens),
        'Markov-1': generate_markov(tokens, 1),
        'Markov-2': generate_markov(tokens, 2),
        'Substitution_Cipher': apply_substitution(tokens),
    }
    for name, tkns in synthetic.items():
        print(f"   {name}: {len(tkns)} токенів")
    
    # 5. Природні мови (якщо є)
    print("\n📂 Природні мови...")
    natural = {}
    lang_files = {
        'Latin_Vulgate': ('data/control/latin_vulgate.txt', tokenize_latin),
        'Middle_English': ('data/control/chaucer.txt', tokenize_english),
        'Italian_Dante': ('data/control/dante.txt', tokenize_italian),
        'German_Luther': ('data/control/luther.txt', tokenize_german),
    }
    for name, (fpath, tokenizer) in lang_files.items():
        if Path(fpath).exists():
            with open(fpath, 'r', encoding='utf-8') as f:
                text = f.read()
            tkns = tokenizer(text)
            natural[name] = tkns
            print(f"   {name}: {len(tkns)} токенів")
        else:
            print(f"   ⚠️ {name} не знайдено (пропускаємо)")
    
    # 6. Трансформовані природні мови
    print("\n📂 Трансформовані корпуси...")
    transformed = {}
    for name, tkns in natural.items():
        cipher = apply_substitution(tkns)
        transformed[f'{name}_Cipher'] = cipher
        print(f"   {name}_Cipher: {len(cipher)} токенів")
    
    # 7. Об'єднання
    all_corpora = {}
    all_corpora['MS408_Herbal'] = tokens
    all_corpora['MS408_CurrierA'] = a_tokens
    all_corpora['MS408_CurrierB'] = b_tokens
    all_corpora['MS408_Permuted'] = permuted_tokens
    all_corpora.update(synthetic)
    all_corpora.update(natural)
    all_corpora.update(transformed)
    
    print(f"\n📊 Загалом корпусів: {len(all_corpora)}")
    
    # 8. Обчислення інваріантів
    print("\n🔬 Обчислення інваріантів...")
    results = {}
    for name, tkns in all_corpora.items():
        print(f"   {name}...")
        inv = MorphodynamicInvariants(tkns, name)
        results[name] = inv.compute()
    
    # Збереження
    with open('voybench_v1_3_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("✅ Збережено: voybench_v1_3_results.json")
    
    # 9. Матриця ознак
    names = list(results.keys())
    features = ['zipf_alpha', 'heaps_beta', 'burstiness', 'graph_density', 
                'clustering', 'symmetry_index', 'dominant_subit', 
                'subit_transition_entropy']
    
    X = []
    for name in names:
        X.append([results[name].get(f, 0) for f in features])
    X = np.array(X)
    
    # 10. PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    Z = pca.fit_transform(X_scaled)
    
    print(f"\n📊 PCA:")
    print(f"   PC1: {pca.explained_variance_ratio_[0]*100:.1f}%")
    print(f"   PC2: {pca.explained_variance_ratio_[1]*100:.1f}%")
    
    # 11. Відстані
    from scipy.spatial.distance import pdist, squareform
    distances = squareform(pdist(X_scaled, metric='euclidean'))
    
    ms408_idx = names.index('MS408_Herbal')
    nearest = []
    for i, name in enumerate(names):
        if i != ms408_idx:
            nearest.append((name, distances[ms408_idx][i]))
    nearest.sort(key=lambda x: x[1])
    
    print("\n📏 НАЙБЛИЖЧІ ДО MS408_Herbal:")
    print("-"*50)
    for name, d in nearest[:15]:
        print(f"   {name:35} {d:.4f}")
    
    # Додатково: Currier A та B
    if 'MS408_CurrierA' in names:
        a_idx = names.index('MS408_CurrierA')
        nearest_a = []
        for i, name in enumerate(names):
            if i != a_idx:
                nearest_a.append((name, distances[a_idx][i]))
        nearest_a.sort(key=lambda x: x[1])
        print("\n📏 НАЙБЛИЖЧІ ДО Currier A:")
        print("-"*50)
        for name, d in nearest_a[:10]:
            print(f"   {name:35} {d:.4f}")
    
    if 'MS408_CurrierB' in names:
        b_idx = names.index('MS408_CurrierB')
        nearest_b = []
        for i, name in enumerate(names):
            if i != b_idx:
                nearest_b.append((name, distances[b_idx][i]))
        nearest_b.sort(key=lambda x: x[1])
        print("\n📏 НАЙБЛИЖЧІ ДО Currier B:")
        print("-"*50)
        for name, d in nearest_b[:10]:
            print(f"   {name:35} {d:.4f}")
    
    # Permutation vs Original
    perm_idx = names.index('MS408_Permuted')
    perm_dist = distances[ms408_idx][perm_idx]
    print(f"\n📏 ВІДСТАНЬ MS408 ↔ Permuted: {perm_dist:.4f}")
    
    # 12. Кластеризація
    from scipy.cluster.hierarchy import linkage
    linkage_matrix = linkage(X_scaled, method='ward')
    
    # 13. Візуалізації
    print("\n📊 Генерація візуалізацій...")
    plot_corpus_space(Z, names, pca.explained_variance_ratio_)
    plot_distance_heatmap(distances, names)
    plot_dendrogram(linkage_matrix, names)
    
    # 14. Збереження повних даних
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
    with open('voybench_v1_3_full_data.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("✅ Збережено: voybench_v1_3_full_data.json")
    
    print("\n" + "="*70)
    print("✅ VOYBENCH v1.3 ЗАВЕРШЕНО!")
    print("="*70)

if __name__ == '__main__':
    main()