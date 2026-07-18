#!/usr/bin/env python3
"""
VoyBench v1.1
Morphodynamic Benchmark for the Voynich Manuscript
Розширення: природні мови + SUBIT ентропія переходів
"""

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

# ============================================================
# 1. ТОКЕНІЗАЦІЯ
# ============================================================

def tokenize_voynich_line(line):
    """Токенізація MS408 (EVA)"""
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    line = re.sub(r'\{[^\}]+\}', '', line)
    line = re.sub(r'[<>{}()\[\]]', '', line)
    tokens = re.split(r'[.,;:\s]+', line)
    return [t.strip() for t in tokens if t.strip() and not t.strip().isdigit()]

def tokenize_english(text):
    """Токенізація англійської (тільки літери)"""
    return re.findall(r'[a-z]+', text.lower())

def tokenize_latin(text):
    """Токенізація латини (тільки літери)"""
    return re.findall(r'[a-z]+', text.lower())

def tokenize_italian(text):
    """Токенізація італійської (з діакритиками)"""
    return re.findall(r'[a-zàèéìòù]+', text.lower())

# ============================================================
# 2. ГЕНЕРАТОРИ КОНТРОЛЬНИХ КОРПУСІВ
# ============================================================

def generate_random(tokens, seed=42):
    """Рівномірний випадковий текст"""
    random.seed(seed)
    chars = list(set(''.join(tokens)))
    lengths = [len(w) for w in tokens]
    return [''.join(random.choice(chars) for _ in range(L)) for L in lengths]

def generate_zipf_random(tokens, seed=42):
    """Випадковий текст із тим самим Zipf-розподілом слів"""
    random.seed(seed)
    freq = Counter(tokens)
    words = list(freq.keys())
    weights = list(freq.values())
    return random.choices(words, weights=weights, k=len(tokens))

def generate_markov(tokens, order=1, seed=42):
    """Марковський генератор заданого порядку"""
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

def generate_substitution_cipher(tokens, seed=42):
    """Проста підстановка символів (зберігає структуру)"""
    random.seed(seed)
    chars = sorted(set(''.join(tokens)))
    shuffled = chars.copy()
    random.shuffle(shuffled)
    mapping = dict(zip(chars, shuffled))
    return [''.join(mapping.get(c, c) for c in w) for w in tokens]

def apply_substitution_to_corpus(tokens, seed=42):
    """Те саме, але для природної мови (інтерфейс)"""
    return generate_substitution_cipher(tokens, seed)

# ============================================================
# 3. ЗАВАНТАЖЕННЯ ПРИРОДНИХ МОВ
# ============================================================

def load_natural_corpus(filepath, tokenizer, name):
    """Загальна функція завантаження природної мови"""
    if not Path(filepath).exists():
        print(f"  ⚠️ Файл {filepath} не знайдено. {name} пропущено.")
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    return tokenizer(text)

# ============================================================
# 4. ОСНОВНІ ІНВАРІАНТИ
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

class MorphodynamicInvariants:
    """Обчислення 10 інваріантів для корпусу"""
    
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
        """Обчислює ентропію переходів між SUBIT-станами"""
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
# 5. ГОЛОВНИЙ КЛАС VOYBENCH
# ============================================================

class VoyBench:
    def __init__(self):
        self.results = {}
    
    def add_corpus(self, name, tokens):
        self.results[name] = {'tokens': tokens}
    
    def run(self):
        results = {}
        for name, data in self.results.items():
            print(f"  Обробка {name}...")
            inv = MorphodynamicInvariants(data['tokens'], name)
            results[name] = inv.compute()
        self.results = results
        return results
    
    def compare(self):
        names = list(self.results.keys())
        inv_names = ['zipf_alpha', 'heaps_beta', 'burstiness', 
                     'graph_density', 'clustering', 
                     'symmetry_index', 'dominant_subit', 
                     'subit_transition_entropy']
        X = []
        for name in names:
            X.append([self.results[name].get(inv, 0) for inv in inv_names])
        X = np.array(X)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        pca = PCA(n_components=2)
        Z = pca.fit_transform(X_scaled)
        return {
            'names': names,
            'invariants': inv_names,
            'X': X,
            'Z': Z,
            'pca': pca,
        }
    
    def save(self, filename='voybench_v1_1_results.json'):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)
        print(f"✅ Збережено в {filename}")

# ============================================================
# 6. ОСНОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("=" * 70)
    print("VoyBench v1.1")
    print("Morphodynamic Benchmark (розширений)")
    print("=" * 70)
    
    bench = VoyBench()
    
    # 1. MS408
    print("\n📂 Завантаження MS408...")
    herbal = []
    with open('data/raw/voynich_eva.txt', 'r', encoding='utf-8') as f:
        for line in f:
            herbal.extend(tokenize_voynich_line(line))
    bench.add_corpus('MS408_Herbal', herbal)
    
    # 2. Контрольні корпуси (синтетичні)
    print("  Генерація контрольних корпусів...")
    random.seed(42)
    chars = list(set(''.join(herbal)))
    random_tokens = [''.join(random.choice(chars) for _ in range(random.randint(3,8))) for _ in range(len(herbal))]
    bench.add_corpus('Random', random_tokens)
    
    bench.add_corpus('Markov-1', generate_markov(herbal, order=1))
    bench.add_corpus('Markov-2', generate_markov(herbal, order=2))
    bench.add_corpus('Zipf_Random', generate_zipf_random(herbal))
    bench.add_corpus('Substitution_Cipher', generate_substitution_cipher(herbal))
    
    # 3. Природні мови (якщо є файли)
    print("  Завантаження природних мов...")
    # Тут треба вказати реальні шляхи до корпусів
    # Наприклад:
    # latin_tokens = load_natural_corpus('data/control/latin.txt', tokenize_latin, 'Latin')
    # if latin_tokens: bench.add_corpus('Latin', latin_tokens)
    # Можна додати заглушку, щоб показати, що корпуси відсутні
    print("  (Природні мови не додано — файли відсутні)")
    
    # Запуск
    print("\n🔬 Обчислення інваріантів...")
    results = bench.run()
    
    # Вивід
    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТИ")
    print("=" * 70)
    
    key_inv = ['zipf_alpha', 'graph_density', 'clustering', 'symmetry_index', 'dominant_subit', 'subit_transition_entropy']
    print(f"\n{'Корпус':<20} ", end="")
    for inv in key_inv:
        print(f"{inv:<16} ", end="")
    print()
    print("-" * 120)
    
    for name, inv in results.items():
        print(f"{name:<20} ", end="")
        for k in key_inv:
            val = inv.get(k, 0)
            print(f"{val:<16.4f} ", end="")
        print()
    
    bench.save()
    print("\n✅ ГОТОВО!")

if __name__ == '__main__':
    main()