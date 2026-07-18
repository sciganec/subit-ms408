# VOYNICH-TOPOS

## Morphodynamic Analysis of the Voynich Manuscript

**A computational research platform for analyzing the structural dynamics of MS408 using SUBIT-TOPOS**

---

## 1. Project Overview

**VOYNICH-TOPOS** is a computational research platform that applies the formal dynamical system **SUBIT-TOPOS** to the Voynich Manuscript (MS408, Beinecke Library).

Instead of asking *"What does the text mean?"*, we ask:

> **What is the minimal dynamical system capable of generating all observed properties of MS408?**

The project introduces a **new class of invariants** — morphodynamic ones — that describe not static vocabulary but the **dynamics of word-form generation**.

---

## 2. Theoretical Foundation: SUBIT-TOPOS

**SUBIT** (State-Unfolding Binary Invariant Topos) is a formal dynamical system modeling state evolution through three coordinates:

```
SUBIT = WHO × WHERE × WHEN

WHO   ∈ {ME, WE, YOU, THEY}
WHERE ∈ {EAST, SOUTH, WEST, NORTH}
WHEN  ∈ {SPRING, SUMMER, AUTUMN, WINTER}
```

Each state is encoded as a 6-bit word (64 archetypes), forming the **SUBIT-64** space.

In this project, SUBIT is applied not to semantics but to the **operational space** — the graph of minimal edit transformations between words.

---

## 3. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     VOYNICH-TOPOS PIPELINE                  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  MS408 Corpus → Tokenization → Word Graph → Operation Graph │
│                                                             │
│  Operation Graph → 8 Invariants → PCA → Distance Matrix    │
│                                                             │
│  Distance Matrix → Hierarchical Clustering → Corpus Space  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 3.1. Analysis Levels

| Level | Description |
|-------|-------------|
| **H1** | Word Graph (lexical structure) |
| **H1.1** | Lexical Ecology (Zipf, Heaps, Burstiness, Hapax) |
| **H2** | Morphological Dynamics (operation graph) |
| **H2.0.5** | Projection Stability (SUBIT projection) |
| **VoyBench** | Systematic comparison with control corpora |

### 3.2. Eight Morphodynamic Invariants

| # | Invariant | Description |
|---|-----------|-------------|
| 1 | **Zipf α** | Power law exponent |
| 2 | **Heaps β** | Vocabulary growth exponent |
| 3 | **Burstiness** | Word clustering |
| 4 | **Graph Density** | Operation graph density |
| 5 | **Clustering** | Clustering coefficient |
| 6 | **Symmetry Index** | Operation symmetry index |
| 7 | **Dominant SUBIT** | Dominant SUBIT state fraction |
| 8 | **SUBIT Transition Entropy** | Entropy of SUBIT state transitions |

---

## 4. Experiments and Results

### 4.1. Experiment H1 — Word Graph

**Goal:** Verify whether the Herbal Section has non-trivial word connectivity structure.

**Result:**

| Metric | Herbal | Random | Difference |
|--------|--------|--------|------------|
| Graph Density | 0.0549 | 0.0002 | **+0.0547** |
| Clustering | 0.3271 | 0.0000 | **+0.3271** |
| Mean Degree | 5.05 | 0.02 | **+5.03** |

**Conclusion:** Herbal has a dense connectivity structure that is not random.

---

### 4.2. Experiment H1.1 — Lexical Ecology

**Goal:** Analyze the lexical ecology of the Herbal Section.

**Result (after tokenization fix):**

| Metric | Value |
|--------|-------|
| Tokens | 33,754 |
| Unique Words | 7,268 |
| Type/Token Ratio | 0.2153 |
| Zipf α | 0.9014 |
| Heaps β | 0.7049 |
| Burstiness | 0.2567 |
| Hapax% | 70.0% |

**Conclusion:** MS408 exhibits a classic Zipf distribution (α ≈ 0.90) and a rich vocabulary, but does not behave like a typical natural language.

---

### 4.3. Experiment H2 — Morphological Dynamics

**Goal:** Build and analyze the operation graph (edit operations) between words.

**Result:**

| Metric | Value |
|--------|-------|
| Graph Vertices | 422 |
| Graph Edges | 9,057 |
| Density | 0.0510 |
| Average Degree | 42.92 |
| Communities | 4 |

**Top 5 Operations:**

| Operation | Frequency |
|-----------|-----------|
| Delete(o) | 987 |
| Insert(o) | 914 |
| Delete(c) | 646 |
| Insert(e) | 627 |
| Replace(o→e) | 610 |

**Conclusion:** MS408's operational space has a symmetric Insert/Delete structure, indicating systematic morphogenesis.

---

### 4.4. Experiment H2.0.5 — Projection Stability

**Goal:** Test SUBIT projection stability across different methods, dimensions, and bin counts.

**Result (PCA, 3 dims, 4 bins):**

| Method | Dominant State | Unique States |
|--------|----------------|---------------|
| PCA | 52.37% | 24 |
| UMAP | 14.69% | 19 |
| t-SNE | 30.00% | 18 |

**Conclusion:** PCA consistently shows one dominant SUBIT state (~50–80%), confirming a clear global structure in the operational space.

---

### 4.5. VoyBench v1.1 — First Comparison

**Goal:** Compare MS408 against synthetic control corpora.

**Result (8 invariants):**

| Corpus | Distance to MS408 |
|--------|-------------------|
| Zipf_Random | 1.4471 |
| Markov-1 | 1.7646 |
| Substitution_Cipher | 2.3651 |
| Markov-2 | 3.4468 |
| Random | 6.0191 |

**Conclusion:** MS408 is closest to Zipf_Random — a system with preserved Zipf distribution.

---

### 4.6. VoyBench v1.2 — Natural Language Challenge

**Goal:** Add natural languages and their encrypted versions.

**Result (with natural languages):**

| Corpus | Distance to MS408 |
|--------|-------------------|
| Substitution_Cipher | **1.1186** |
| German_Luther | 2.5143 |
| Middle_English_Cipher | 2.6947 |
| Markov-2 | 2.7287 |
| Middle_English | 3.1908 |
| Latin_Vulgate | 3.1963 |

**Conclusion:** MS408 is closest to **Substitution_Cipher** (1.1186) — twice as close as to any natural language.

---

### 4.7. VoyBench v1.3 — Currier A/B & Permutation Null Model

**Goal:** Test internal homogeneity of MS408 and rule out frequency artifacts.

**Result:**

| Corpus | Distance to MS408_Herbal |
|--------|--------------------------|
| MS408_CurrierB | **1.6489** |
| Substitution_Cipher | **1.8356** |
| MS408_CurrierA | 2.3985 |
| Middle_English | 2.9660 |
| Markov-2 | 3.1352 |
| **MS408_Permuted** | **3.6121** |

**Key Findings:**

1. **Currier B** — closest to Herbal (1.6489), even closer than the cipher.
2. **Substitution_Cipher** — second closest (1.8356).
3. **Permutation** — far away (3.6121), confirming that cipher-likeness is due to **word order**, not frequencies.
4. **Currier A** — has a different profile, closer to natural languages (Middle_English, 2.9712) than to cipher.

---

## 5. Main Scientific Conclusions

### 5.1. MS408 is NOT random text

- Distance to Random: **4.93–6.02**
- Presence of Zipf distribution (α = 0.9014)
- Graph structure

### 5.2. MS408 is NOT a simple natural language

- Distance to natural languages: **2.5–4.6**
- Excess hapax legomena (70%)
- Unique SUBIT profile

### 5.3. MS408 exhibits "cipher-like" morphodynamics

- Closest to **Substitution_Cipher** (1.1186–1.8356)
- Especially **Currier B** (1.6489 to Herbal, 2.0205 to cipher)

### 5.4. MS408 contains multiple morphodynamic regimes

| Regime | Characteristics |
|--------|-----------------|
| **Currier B / Herbal** | Cipher-like, close to monoalphabetic substitution |
| **Currier A** | Language-like, closer to natural languages |

### 5.5. Structural signal is NOT a frequency artifact

Distance Herbal ↔ Permuted = **3.6121** — significantly larger than to cipher (1.8356) or Currier B (1.6489).

---

## 6. Repository Structure

```
voynich-topos/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── voynich_eva.txt          # EVA transcription of MS408
│   └── control/
│       ├── latin_vulgate.txt        # Latin Vulgate
│       ├── chaucer.txt              # Middle English
│       ├── dante.txt                # Italian (Dante)
│       └── luther.txt               # German (Luther)
├── results/
│   ├── voybench_v1_3_results.json   # Invariant results
│   ├── voybench_v1_3_corpus_space.png
│   ├── voybench_v1_3_dendrogram.png
│   └── voybench_v1_3_full_data.json
├── src/
│   ├── corpus/
│   ├── features/
│   ├── subit/
│   ├── dynamics/
│   └── viz/
└── experiments/
    ├── h1_word_graph.py
    ├── h1_1_lexical_ecology.py
    ├── h2_morphological_dynamics.py
    ├── h2_0_5_projection_stability.py
    ├── voybench_v1_1.py
    ├── voybench_v1_2.py
    └── voybench_v1_3.py
```

---

## 7. How to Run

### 7.1. Install Dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
numpy>=1.21
pandas>=1.3
networkx>=2.6
scipy>=1.7
scikit-learn>=1.0
matplotlib>=3.4
seaborn>=0.11
tqdm>=4.62
```

### 7.2. Download Data

```bash
# MS408 EVA transcription
curl -o data/raw/voynich_eva.txt https://huggingface.co/datasets/Ched-ai/voynich-eva/resolve/main/data/train-00000-of-00001.parquet

# Natural language corpora (optional)
curl -o data/control/latin_vulgate.txt https://www.gutenberg.org/cache/epub/1582/pg1582.txt
curl -o data/control/chaucer.txt https://www.gutenberg.org/cache/epub/2383/pg2383.txt
curl -o data/control/dante.txt https://www.gutenberg.org/cache/epub/1001/pg1001.txt
curl -o data/control/luther.txt https://www.gutenberg.org/cache/epub/31/pg31.txt
```

### 7.3. Run Experiments

```bash
# Basic experiments
python experiments/h1_word_graph.py
python experiments/h1_1_lexical_ecology.py
python experiments/h2_morphological_dynamics.py
python experiments/h2_0_5_projection_stability.py

# VoyBench
python experiments/voybench_v1_1.py
python experiments/voybench_v1_2.py
python experiments/voybench_v1_3.py
```

---

## 8. Interpreting Results

### 8.1. Distance Matrix (v1.3, standardized)

| Corpus | Distance to Herbal |
|--------|-------------------:|
| **CurrierB** | **1.6489** |
| **Substitution_Cipher** | **1.8356** |
| CurrierA | 2.3985 |
| Middle_English | 2.9660 |
| Markov-2 | 3.1352 |
| Italian_Dante | 3.2672 |
| Middle_English_Cipher | 3.3343 |
| Zipf_Random | 3.3859 |
| Markov-1 | 3.4277 |
| Italian_Dante_Cipher | 3.5099 |
| **Permuted** | **3.6121** |
| German_Luther_Cipher | 3.6557 |
| Latin_Vulgate_Cipher | 3.8003 |
| German_Luther | 4.3855 |
| Latin_Vulgate | 4.6086 |

### 8.2. PCA: Explained Variance

| Component | Variance |
|-----------|----------|
| PC1 | 56.4% |
| PC2 | 18.9% |
| **Total** | **75.3%** |

---

## 9. Conclusions and Future Directions

### 9.1. What We Have Demonstrated

1. **MS408 has structure** — it is not random text.
2. **MS408 is not a natural language** — distance to languages is significant.
3. **MS408 has cipher-like morphodynamics** — closest to monoalphabetic substitution.
4. **Currier B — most cipher-like** part.
5. **Currier A — different regime**, closer to natural languages.
6. **Signal is not a frequency artifact** — Permutation is far away.

### 9.2. What Remains Unknown

1. Are Currier A and B two different sources?
2. Do morphodynamic regimes correlate with thematic sections?
3. Which specific cipher (if any) was used?

### 9.3. Next Steps

1. **Analyze other sections** (Astronomical, Biological, Pharmaceutical)
2. **Compare with Vigenère, transposition, homophonic ciphers**
3. **Semantic correlation** — do morphodynamic regimes correlate with illustrations?
4. **Deeper analysis of the Currier A→B transition**

---

## 10. License

MIT License

---

**Key References:**
- Zandbergen, R. & Landini, G. (2023). *The Voynich Manuscript: A Comprehensive Overview*.
- Currier, P. H. (1976). *Some Observations on the Voynich Manuscript*.

---

*"The Voynich Manuscript is not waiting for a key. It is waiting for a model that explains its structure."*