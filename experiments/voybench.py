#!/usr/bin/env python3
"""
VoyBench v1.0
Morphodynamic Benchmark for the Voynich Manuscript
"""

import json
import re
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
    """Токенізація для MS408"""
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    line = re.sub(r'\{[^\}]+\}', '', line)
    line = re.sub(r'[<>{}()\[\]]', '', line)
    tokens = re.split(r'[.,;:\s]+', line)
    return [t.strip() for t in tokens if t.strip() and not t.strip().isdigit()]

def tokenize_latin(line):
    """Токенізація для латини (по пробілах)"""
    return [w.strip().lower() for w in line.split() if w.strip()]

def tokenize_english(line):
    """Токенізація для англійської"""
    words = re.findall(r'[a-z]+', line.lower())
    return words

# ============================================================
# 2. EDIT OPERATIONS
# ============================================================

def compute_edit_operations(s1, s2):
    """Обчислює edit-операції між двома словами."""
    m, n = len(s1), len(s2)
    
    # DP матриця
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    ops = [[[] for _ in range(n + 1)] for _ in range(m + 1)]
    
    # Базові випадки
    for i in range(1, m + 1):
        dp[i][0] = i
        ops[i][0] = [('D', s1[i-1])]
    for j in range(1, n + 1):
        dp[0][j] = j
        ops[0][j] = [('I', s2[j-1])]
    
    # Заповнення
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
                ops[i][j] = ops[i-1][j-1].copy()
            else:
                # Replace
                rep_cost = dp[i-1][j-1] + 1
                ins_cost = dp[i][j-1] + 1
                del_cost = dp[i-1][j] + 1
                
                if rep_cost <= ins_cost and rep_cost <= del_cost:
                    dp[i][j] = rep_cost
                    ops[i][j] = ops[i-1][j-1].copy()
                    ops[i][j].append(('R', s1[i-1], s2[j-1]))
                elif ins_cost <= rep_cost and ins_cost <= del_cost:
                    dp[i][j] = ins_cost
                    ops[i][j] = ops[i][j-1].copy()
                    ops[i][j].append(('I', s2[j-1]))
                else:
                    dp[i][j] = del_cost
                    ops[i][j] = ops[i-1][j].copy()
                    ops[i][j].append(('D', s1[i-1]))
    
    return ops[m][n]

# ============================================================
# 3. ІНВАРІАНТИ
# ============================================================

class MorphodynamicInvariants:
    """Обчислює 10-вимірний вектор інваріантів для корпусу."""
    
    def __init__(self, tokens, name):
        self.tokens = tokens
        self.name = name
        self.op_counter = Counter()
        self.G = None
        
    def compute(self):
        """Обчислює всі інваріанти."""
        # 1. Zipf α
        self.zipf_alpha = self._compute_zipf()
        
        # 2. Heaps β
        self.heaps_beta = self._compute_heaps()
        
        # 3. Burstiness
        self.burstiness = self._compute_burstiness()
        
        # 4-5. Graph density & clustering
        self._build_operation_graph()
        self.graph_density = nx.density(self.G) if self.G else 0
        self.clustering = nx.average_clustering(self.G) if self.G else 0
        
        # 6. Mean edit distance
        self.mean_edit_distance = self._compute_mean_edit()
        
        # 7. Operation communities
        self.operation_communities = self._compute_communities()
        
        # 8. Operation entropy
        self.operation_entropy = self._compute_entropy()
        
        # 9. Symmetry index
        self.symmetry_index = self._compute_symmetry()
        
        # 10. Dominant SUBIT
        self.dominant_subit = self._compute_subit()
        
        return self.to_dict()
    
    def _compute_zipf(self):
        freq = Counter(self.tokens)
        sorted_freq = sorted(freq.values(), reverse=True)
        ranks = np.arange(1, len(sorted_freq) + 1)
        if len(ranks) < 2:
            return 0
        log_ranks = np.log(ranks)
        log_freqs = np.log(sorted_freq)
        slope, _, _, _, _ = stats.linregress(log_ranks, log_freqs)
        return -slope
    
    def _compute_heaps(self):
        vocab = set()
        vocab_sizes = []
        for i, token in enumerate(self.tokens):
            vocab.add(token)
            if i % 100 == 0 and i > 0:
                vocab_sizes.append((i, len(vocab)))
        if len(vocab_sizes) < 2:
            return 0
        log_tokens = np.log([v[0] for v in vocab_sizes])
        log_vocab = np.log([v[1] for v in vocab_sizes])
        slope, _, _, _, _ = stats.linregress(log_tokens, log_vocab)
        return slope
    
    def _compute_burstiness(self):
        freq = Counter(self.tokens)
        burst_values = []
        for word, count in freq.most_common(20):
            positions = [i for i, w in enumerate(self.tokens) if w == word]
            if len(positions) < 2:
                continue
            intervals = np.diff(positions)
            mu = np.mean(intervals)
            sigma = np.std(intervals)
            if mu + sigma > 0:
                B = (sigma - mu) / (sigma + mu)
                burst_values.append(B)
        return np.mean(burst_values) if burst_values else 0
    
    def _build_operation_graph(self):
        """Будує граф операцій."""
        unique = list(set(self.tokens))
        if len(unique) > 500:
            import random
            unique = random.sample(unique, 500)
        
        self.G = nx.DiGraph()
        
        for i in range(min(len(unique), 200)):
            for j in range(i+1, min(i+50, len(unique))):
                w1, w2 = unique[i], unique[j]
                if abs(len(w1) - len(w2)) > 3:
                    continue
                ops = compute_edit_operations(w1, w2)
                prev_op = None
                for op in ops:
                    op_key = str(op)
                    self.op_counter[op_key] += 1
                    if prev_op:
                        self.G.add_edge(prev_op, op_key, weight=1)
                    prev_op = op_key
    
    def _compute_mean_edit(self):
        if len(self.tokens) < 10:
            return 0
        sample = self.tokens[:100]
        total = 0
        count = 0
        for i in range(min(50, len(sample))):
            for j in range(i+1, min(i+20, len(sample))):
                total += len(compute_edit_operations(sample[i], sample[j]))
                count += 1
        return total / count if count > 0 else 0
    
    def _compute_communities(self):
        if self.G and self.G.number_of_nodes() > 1:
            try:
                G_und = self.G.to_undirected()
                comms = nx.community.greedy_modularity_communities(G_und)
                return len(comms)
            except:
                pass
        return 0
    
    def _compute_entropy(self):
        if not self.op_counter:
            return 0
        total = sum(self.op_counter.values())
        probs = np.array([c / total for c in self.op_counter.values()])
        return -np.sum(probs * np.log2(probs + 1e-12))
    
    def _compute_symmetry(self):
        """Обчислює індекс симетрії."""
        if not self.op_counter:
            return 0
        
        # Шукаємо пари Insert/Delete
        symmetry_count = 0
        total_count = 0
        
        for op, count in self.op_counter.items():
            # Спрощена версія
            if op.startswith("('I'"):
                inv = "('D'" + op[4:]
                if inv in self.op_counter:
                    symmetry_count += min(count, self.op_counter[inv])
            elif op.startswith("('R'"):
                # Replace(a→b) ↔ Replace(b→a)
                parts = op.split(',')
                if len(parts) >= 3:
                    a = parts[1].strip()
                    b = parts[2].strip().rstrip(')')
                    inv = f"('R', {b}, {a})"
                    if inv in self.op_counter:
                        symmetry_count += min(count, self.op_counter[inv])
            total_count += count
        
        return symmetry_count / total_count if total_count > 0 else 0
    
    def _compute_subit(self):
        """Обчислює частку домінуючого SUBIT-стану."""
        # Спрощена версія: використовуємо PCA на матриці операцій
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
            
            # Квантуємо в 4 біни
            states = []
            for row in Z:
                q = [int((row[d] - Z[:,d].min()) / (Z[:,d].max() - Z[:,d].min() + 1e-10) * 3.99) for d in range(3)]
                state = ''.join(str(qi) for qi in q)
                states.append(state)
            
            counter = Counter(states)
            if counter:
                return counter.most_common(1)[0][1] / len(states)
        except:
            pass
        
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
            'mean_edit_distance': self.mean_edit_distance,
            'operation_communities': self.operation_communities,
            'operation_entropy': self.operation_entropy,
            'symmetry_index': self.symmetry_index,
            'dominant_subit': self.dominant_subit,
        }

# ============================================================
# 4. VOYBENCH
# ============================================================

class VoyBench:
    """Головний клас бенчмарку."""
    
    def __init__(self):
        self.results = {}
    
    def add_corpus(self, name, tokens):
        """Додає корпус до бенчмарку."""
        self.results[name] = {'tokens': tokens}
    
    def run(self):
        """Запускає обчислення всіх інваріантів."""
        results = {}
        for name, data in self.results.items():
            print(f"  Обробка {name}...")
            inv = MorphodynamicInvariants(data['tokens'], name)
            results[name] = inv.compute()
        self.results = results
        return results
    
    def compare(self):
        """Порівнює всі корпуси в просторі інваріантів."""
        # Збираємо всі інваріанти в матрицю
        names = list(self.results.keys())
        inv_names = ['zipf_alpha', 'heaps_beta', 'burstiness', 
                     'graph_density', 'clustering', 'mean_edit_distance',
                     'operation_communities', 'operation_entropy', 
                     'symmetry_index', 'dominant_subit']
        
        X = []
        for name in names:
            X.append([self.results[name].get(inv, 0) for inv in inv_names])
        
        X = np.array(X)
        
        # PCA для візуалізації корпус-простору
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
    
    def save(self, filename='voybench_results.json'):
        """Зберігає результати."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)
        print(f"✅ Збережено в {filename}")

# ============================================================
# 5. ГОЛОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("=" * 70)
    print("VoyBench v1.0")
    print("Morphodynamic Benchmark for the Voynich Manuscript")
    print("=" * 70)
    
    # Створюємо бенчмарк
    bench = VoyBench()
    
    print("\n📂 Додавання корпусів...")
    
    # 1. MS408 Herbal
    herbal = load_voynich_corpus('data/raw/voynich_eva.txt')
    bench.add_corpus('MS408_Herbal', herbal)
    
    # 2. Random
    import random
    random.seed(42)
    chars = list(set(''.join(herbal)))
    random_tokens = [''.join(random.choice(chars) for _ in range(random.randint(3, 8))) 
                     for _ in range(len(herbal))]
    bench.add_corpus('Random', random_tokens)
    
    # 3. Markov-1
    markov1_tokens = generate_markov(herbal, order=1)
    bench.add_corpus('Markov-1', markov1_tokens)
    
    # 4. Markov-2
    print("  Генерація Markov-2...")
    markov2_tokens = generate_markov_2(herbal)
    bench.add_corpus('Markov-2', markov2_tokens)
    
    # 5. Zipf Random
    print("  Генерація Zipf Random...")
    zipf_tokens = generate_zipf_random(herbal)
    bench.add_corpus('Zipf_Random', zipf_tokens)
    
    # 6. Substitution Cipher
    print("  Генерація Substitution Cipher...")
    cipher_tokens = generate_substitution_cipher(herbal)
    bench.add_corpus('Substitution_Cipher', cipher_tokens)
    
    # Запуск
    print("\n🔬 Обчислення інваріантів...")
    results = bench.run()
    
    # Порівняння
    print("\n📊 Порівняння корпусів...")
    comparison = bench.compare()
    
    # Вивід результатів
    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТИ")
    print("=" * 70)
    
    for name, inv in results.items():
        print(f"\n📁 {name}")
        print(f"  Токенів: {inv['tokens']}")
        print(f"  Zipf α: {inv['zipf_alpha']:.4f}")
        print(f"  Heaps β: {inv['heaps_beta']:.4f}")
        print(f"  Burstiness: {inv['burstiness']:.4f}")
        print(f"  Graph density: {inv['graph_density']:.4f}")
        print(f"  Clustering: {inv['clustering']:.4f}")
        print(f"  Symmetry Index: {inv['symmetry_index']:.4f}")
        print(f"  Dominant SUBIT: {inv['dominant_subit']:.2%}")
    
    # Збереження
    bench.save()
    
    # Порівняльна таблиця
    print("\n" + "=" * 70)
    print("ПОРІВНЯЛЬНА ТАБЛИЦЯ")
    print("=" * 70)
    
    # Знаходимо ключові інваріанти для порівняння
    key_invariants = ['zipf_alpha', 'graph_density', 'clustering', 'symmetry_index', 'dominant_subit']
    
    print(f"\n{'Корпус':<20} ", end="")
    for inv in key_invariants:
        print(f"{inv:<16} ", end="")
    print()
    print("-" * 100)
    
    for name in results.keys():
        print(f"{name:<20} ", end="")
        for inv in key_invariants:
            val = results[name].get(inv, 0)
            print(f"{val:<16.4f} ", end="")
        print()
    
    print("\n✅ ГОТОВО!")

def load_voynich_corpus(filepath):
    """Завантажує корпус MS408."""
    tokens = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            tokens.extend(tokenize_voynich_line(line))
    return tokens

def generate_markov(tokens, order=1):
    """Генерує марковський корпус."""
    model = defaultdict(list)
    for i in range(len(tokens) - order):
        context = tuple(tokens[i:i+order])
        next_word = tokens[i+order]
        model[context].append(next_word)
    
    if not model:
        return tokens
    
    import random
    start = random.choice(list(model.keys()))
    result = list(start)
    
    for _ in range(len(tokens) - order):
        context = tuple(result[-order:])
        if context not in model:
            break
        result.append(random.choice(model[context]))
    
    return result

# ============================================================
# ДОДАТКОВІ ГЕНЕРАТОРИ
# ============================================================

def generate_markov_2(tokens, seed=42):
    """Генерує марковський корпус 2-го порядку."""
    import random
    random.seed(seed)
    
    model = defaultdict(list)
    for i in range(len(tokens) - 2):
        context = (tokens[i], tokens[i+1])
        next_word = tokens[i+2]
        model[context].append(next_word)
    
    if not model:
        return tokens
    
    start = random.choice(list(model.keys()))
    result = list(start)
    
    for _ in range(len(tokens) - 2):
        context = (result[-2], result[-1])
        if context not in model:
            break
        result.append(random.choice(model[context]))
    
    return result

def generate_zipf_random(tokens, seed=42):
    """Генерує випадковий текст із тим самим Zipf-розподілом."""
    import random
    random.seed(seed)
    
    # Обчислюємо частоти
    freq = Counter(tokens)
    words = list(freq.keys())
    weights = list(freq.values())
    
    # Генеруємо новий текст із тими ж частотами
    return random.choices(words, weights=weights, k=len(tokens))

def generate_substitution_cipher(tokens, seed=42):
    """Генерує текст, зашифрований простою підстановкою."""
    import random
    random.seed(seed)
    
    # Беремо алфавіт MS408
    all_chars = set(''.join(tokens))
    chars = sorted(list(all_chars))
    
    # Створюємо випадкову підстановку
    shuffled = chars.copy()
    random.shuffle(shuffled)
    mapping = dict(zip(chars, shuffled))
    
    # Шифруємо кожне слово
    cipher_tokens = []
    for word in tokens:
        cipher_word = ''.join(mapping.get(c, c) for c in word)
        cipher_tokens.append(cipher_word)
    
    return cipher_tokens

if __name__ == '__main__':
    main()