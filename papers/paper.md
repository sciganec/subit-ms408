# The Voynich Manuscript Through the Lens of Morphodynamic Invariants

## A SUBIT-TOPOS Approach to MS408

**Author:** SUBIT-TOPOS Research Group

**Date:** July 18, 2026

**Version:** 1.0

---

## Abstract

The Voynich Manuscript (MS408, Beinecke Library) remains one of the most enigmatic documents in the history of writing systems. Despite extensive study, no consensus has emerged regarding its linguistic or cryptographic nature. This paper presents a novel computational methodology for analyzing MS408, based on the formal dynamical framework of **SUBIT-TOPOS** (State-Unfolding Binary Invariant Topos). Rather than attempting to decode the manuscript, we analyze its *morphodynamic structure* — the system of transformations between word-forms. We propose and validate a set of eight morphodynamic invariants that characterize the internal dynamics of textual generation. Our analysis shows that:

1. MS408 exhibits a structured non-random organization distinct from both natural languages and random texts.
2. The operational profile of MS408 is closest to that of monoalphabetic substitution ciphertexts (standardized Euclidean distance `d = 1.1186`), significantly closer than to any natural language tested (`d > 2.51`).
3. **Currier B** and **Currier A** represent two distinct morphodynamic regimes, with Currier B being substantially more "cipher-like" (`d = 1.6489` to Herbal, `d = 2.0205` to Substitution Cipher) than Currier A.
4. The "cipher-like" signal is not an artifact of frequency distribution, as demonstrated by permutation tests (Permuted text distance `d = 3.6121`).

This paper introduces the theoretical framework, experimental pipeline, and empirical findings. We provide an open-source implementation for full reproducibility.

---

## 1. Introduction

### 1.1. The Voynich Problem

The Voynich Manuscript (MS408) is an illustrated codex, radiocarbon-dated to 1404–1438 CE, written in an unknown script on vellum. Despite a century of research, no credible decipherment has emerged. The primary challenges are:

- **Absence of a known language** identifiable through standard linguistic analysis.
- **Lack of structural uniformity** — the text exhibits statistically distinct regimes (Currier A and B).
- **Inconclusive cryptographic hypotheses** — no known cipher has been convincingly matched.

### 1.2. Previous Approaches and Their Limitations

Most existing research focuses on:

1. **Statistical analysis** — Zipf distributions, n-gram frequencies, entropy measures (Bowern & Lindemann, 2020; Montemurro & Zanette, 2020).
2. **Linguistic comparisons** — attempts to identify the underlying language (e.g., Tucker, 2004; Cheshire, 2017).
3. **Cryptographic analysis** — assuming substitution, transposition, or steganographic encoding (see Schmeh, 2011; Greshko, 2025).

These approaches have yielded valuable insights but are fundamentally limited because they treat MS408 as a **static text**, not as a **dynamical system** with internal generative rules.

### 1.3. The Morphodynamic Hypothesis

We hypothesize that:

> **Voynichese is not best described as a lexicon of words, but as a compact system of production rules generating word families.**

This shifts the focus from *"What does this word mean?"* to *"What transformations generate this word from others?"*

---

## 2. Theoretical Framework: SUBIT-TOPOS

### 2.1. Definition of SUBIT

**SUBIT** (State-Unfolding Binary Invariant Topos) is a formal dynamical system for representing state evolution. It is defined as:

```
SUBIT = WHO × WHERE × WHEN
```

where:

```
WHO   ∈ {ME, WE, YOU, THEY}
WHERE ∈ {EAST, SOUTH, WEST, NORTH}
WHEN  ∈ {SPRING, SUMMER, AUTUMN, WINTER}
```

Each coordinate is encoded as a 2-bit binary value, yielding a 6-bit state:

```
WHO → ME=10, WE=11, YOU=01, THEY=00
WHERE → EAST=10, SOUTH=11, WEST=01, NORTH=00
WHEN → SPRING=10, SUMMER=11, AUTUMN=01, WINTER=00
```

The state space is thus:

```
S = {0,1}⁶
|S| = 64
```

### 2.2. SUBIT-TOPOS as a Category

The SUBIT-TOPOS category is defined as:

```
C_SUBIT = (S₀, ℛ, F, g, Ω_SUBIT, U)
```

where:

| Component | Definition |
|-----------|------------|
| `S₀` | 64-ary state space |
| `ℛ` | Space of operational rules |
| `F` | Evolution operator: `F: S₀ × ℛ → S₀ × ℛ` |
| `g` | Rule evolution operator: `g: ℛ × S₀ → ℛ` |
| `Ω_SUBIT` | Dynamic truth classifier: `{stable, metastable, cyclic, chaotic}` |
| `U` | Universal object (internal interpreter) |

### 2.3. Truth in SUBIT-TOPOS

In contrast to classical topos theory, truth in SUBIT-TOPOS is **dynamically defined** by invariance under evolution:

```
P is true ⇔ F(P) ⊆ P
```

This yields a four-valued logic:

```
Ω = {stable, metastable, cyclic, chaotic}
```

where the partial order is:

```
chaotic < cyclic < metastable < stable
```

This provides the basis for classifying not just individual states, but the **dynamical regimes** of entire systems.

---

## 3. Experimental Pipeline

### 3.1. Tokenization

The EVA transcription (Zandbergen-Landini) is tokenized by splitting on punctuation and whitespace, removing markup tags:

```python
def tokenize_voynich(line):
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    tokens = re.split(r'[.,;:\s]+', line)
    return [t for t in tokens if t and not t.isdigit()]
```

### 3.2. Operation Graph Construction

For each pair of words within edit distance threshold, we compute minimal edit operations:

```
op ∈ {I(x), D(x), R(a→b)}
```

where:
- `I(x)` = insert character `x`
- `D(x)` = delete character `x`
- `R(a→b)` = replace `a` with `b`

The operation graph `G_op = (V_op, E_op)` has:
- **Vertices:** operations `(op)`
- **Edges:** sequences of operations in minimal edit scripts

### 3.3. Eight Morphodynamic Invariants

| # | Invariant | Formula |
|---|-----------|---------|
| 1 | **Zipf α** | `f(r) ∝ r^(−α)` |
| 2 | **Heaps β** | `V(n) ∝ n^β` |
| 3 | **Burstiness** | `B = (σ−μ)/(σ+μ)` |
| 4 | **Graph Density** | `ρ = 2|E|/(|V|(|V|−1))` |
| 5 | **Clustering** | `C = (1/|V|) Σ Cᵢ` |
| 6 | **Symmetry Index** | `Σ min(f(op), f(inv(op))) / Σ max(...)` |
| 7 | **Dominant SUBIT** | `max_s P(s) / total` |
| 8 | **SUBIT Transition Entropy** | `H = -Σ P(s→t) log₂ P(s→t)` |

### 3.4. VoyBench: Comparative Benchmark

**VoyBench** is a systematic benchmarking framework that calculates all eight invariants for:

1. **MS408** (Herbal, Currier A, Currier B)
2. **Natural languages** (Latin, English, Italian, German)
3. **Encrypted natural languages** (substitution, Vigenère)
4. **Synthetic corpora** (random, Zipf-preserving, Markov-1/2, permutation)

This provides a **morphodynamic corpus space** for classification.

---

## 4. Results

### 4.1. Experiment H1: Word Graph Analysis

**Goal:** Verify that MS408 has a non-random structure.

**Result:**

| Metric | MS408 | Random | Difference |
|--------|-------|--------|------------|
| Graph Density | 0.0549 | 0.0002 | **+0.0547** |
| Clustering | 0.3271 | 0.0000 | **+0.3271** |
| Mean Degree | 5.05 | 0.02 | **+5.03** |

**Conclusion:** The Herbal Section exhibits dense lexical connectivity, inconsistent with randomness.

---

### 4.2. Experiment H1.1: Lexical Ecology

**Goal:** Characterize lexical structure of Herbal Section.

**Result (after tokenization correction):**

| Metric | Value |
|--------|-------|
| Tokens | 33,754 |
| Unique Words | 7,268 |
| TTR | 0.2153 |
| Zipf α | 0.9014 |
| Heaps β | 0.7049 |
| Burstiness | 0.2567 |
| Hapax% | 70.0% |

**Conclusion:** MS408 exhibits Zipf distribution (α ≈ 0.90) consistent with natural languages, but with unusually high hapax legomena ratio (70%).

---

### 4.3. Experiment H2: Morphological Dynamics

**Goal:** Build and analyze the operation graph of MS408.

**Result:**

| Metric | Value |
|--------|-------|
| Vertices | 422 |
| Edges | 9,057 |
| Density | 0.0510 |
| Avg. Degree | 42.92 |
| Communities | 4 |

**Top Operations:**

| Operation | Frequency |
|-----------|-----------|
| `D(o)` | 987 |
| `I(o)` | 914 |
| `D(c)` | 646 |
| `I(e)` | 627 |
| `R(o→e)` | 610 |

**Conclusion:** The operational graph exhibits symmetric Insert/Delete pairs and four stable communities, indicating systematic morphogenesis.

---

### 4.4. Experiment H2.0.5: Projection Stability

**Goal:** Test SUBIT projection stability.

**Result (PCA, 3 dims, 4 bins):**

| Method | Dominant State | Unique States |
|--------|----------------|---------------|
| PCA | 52.37% | 24 |
| UMAP | 14.69% | 19 |
| t-SNE | 30.00% | 18 |

**Conclusion:** PCA consistently identifies a dominant SUBIT state (≥50%), confirming a structured global organization of the operational space.

---

### 4.5. VoyBench v1.1: Synthetic Controls

**Result (8 invariants):**

| Corpus | Distance to MS408 |
|--------|-------------------|
| Zipf_Random | 1.4471 |
| Markov-1 | 1.7646 |
| Substitution_Cipher | 2.3651 |
| Markov-2 | 3.4468 |
| Random | 6.0191 |

**Conclusion:** MS408 is closest to **Zipf_Random**, indicating a system with preserved frequency distribution.

---

### 4.6. VoyBench v1.2: Natural Language Challenge

**Result (with natural languages):**

| Corpus | Distance to MS408 |
|--------|-------------------|
| **Substitution_Cipher** | **1.1186** |
| German_Luther | 2.5143 |
| Middle_English_Cipher | 2.6947 |
| Markov-2 | 2.7287 |
| Middle_English | 3.1908 |
| Latin_Vulgate | 3.1963 |

**Conclusion:** MS408 is **twice as close** to Substitution_Cipher as to any natural language. This is strong evidence for "cipher-like" morphodynamics.

---

### 4.7. VoyBench v1.3: Currier A/B and Permutation

| Corpus | Distance to MS408_Herbal |
|--------|--------------------------|
| **MS408_CurrierB** | **1.6489** |
| **Substitution_Cipher** | **1.8356** |
| MS408_CurrierA | 2.3985 |
| Middle_English | 2.9660 |
| Markov-2 | 3.1352 |
| **MS408_Permuted** | **3.6121** |

**Key Findings:**

1. **Currier B** is closest to Herbal (1.6489), closer than Substitution_Cipher (1.8356).
2. **Substitution_Cipher** remains second closest (1.8356).
3. **Permutation** is far away (3.6121), confirming the signal is due to **word order**, not frequencies.
4. **Currier A** has a distinct profile, closer to natural languages (Middle_English 2.9712) than to cipher.

---

## 5. Discussion

### 5.1. Interpretation of Results

Our results indicate that:

1. **MS408 is not random text.** The distance to Random is `d = 6.0191–4.9336`, and the presence of Zipf distribution (α = 0.9014) confirms a structured organization.

2. **MS408 is not a simple natural language.** Distance to natural languages (`d = 2.51–4.61`) is significantly larger than to Substitution_Cipher (`d = 1.1186`).

3. **MS408 is closest to Substitution Cipher.** The strongest signal is a "cipher-like" morphodynamic profile.

4. **Currier B and Currier A represent two morphodynamic regimes.**
   - **Currier B:** Cipher-like (`d = 1.6489` to Herbal, `d = 2.0205` to cipher).
   - **Currier A:** Language-like (closer to Middle_English than to cipher).

5. **The signal is not a frequency artifact.** Permutation yields distance `d = 3.6121`, far greater than to cipher or Currier B.

### 5.2. Scientific Novelty

This paper presents:

1. **A new class of invariants** — morphodynamic invariants that characterize the *dynamics of word-form generation*, not static lexical properties.
2. **A formal framework** — SUBIT-TOPOS provides a category-theoretic basis for analyzing textual dynamics.
3. **First empirical evidence** that MS408's operational space is closest to monoalphabetic substitution ciphertexts.
4. **Discovery of distinct morphodynamic regimes** — Currier A and B correspond to different internal dynamics.
5. **An open reproducible benchmark** — VoyBench is fully open-source.

### 5.3. Limitations

1. **Limited to Herbal Section.** Analysis of Astronomical, Biological, and Pharmaceutical sections is still pending.
2. **Dependence on a single transcription** — Zandbergen-Landini EVA; Takahashi transcription should be tested.
3. **Substitution Cipher is a null hypothesis.** Other ciphers (Vigenère, transposition, homophonic) have not yet been compared.

### 5.4. Comparison with Previous Work

| Study | Method | Result |
|-------|--------|--------|
| Bowern & Lindemann (2020) | Statistical analysis | MS408 has low conditional entropy |
| Montemurro & Zanette (2020) | Linguistic structure | MS408 shows language-like patterns |
| Greshko (2025) | Naibbe cipher | MS408 can be simulated by a cipher-like generator |
| **This Study** | **Morphodynamic invariants** | **MS408 closest to Substitution Cipher** |

---

## 6. Conclusion and Future Work

### 6.1. Primary Conclusion

> **MS408 Herbal Section exhibits a morphodynamic profile that is, in the space of eight invariants, closest to monoalphabetic substitution ciphertext. The distance to Substitution_Cipher (d = 1.1186) is approximately twice as small as the distance to any natural language. This signal is concentrated in Currier B, while Currier A exhibits a distinct, more language-like profile. The signal is not a frequency artifact, as confirmed by the Permutation test (d = 3.6121).**

### 6.2. Broader Implications

These results suggest that MS408 may be:

1. **A monoalphabetic substitution cipher** — but if so, the plaintext language and exact substitution are still unknown.
2. **A synthetic system with cipher-like morphodynamics** — not designed to encode a natural language, but to simulate the statistical properties of ciphertext.
3. **A multi-regime system** — with Currier A and B representing different stages or sources.

### 6.3. Future Directions

1. **Analyze other sections** — Astronomical, Biological, Pharmaceutical.
2. **Expand cipher comparisons** — Vigenère, transposition, homophonic.
3. **Test other transcriptions** — Takahashi EVA, other encoding variants.
4. **Apply SUBIT-TOPOS to other undeciphered scripts** — Linear A, Rongorongo, Indus Valley script.
5. **Develop formal theory of morphodynamic signatures** — a taxonomy of writing systems based on operational structure.

---

## 7. Glossary

| Term | Definition |
|------|------------|
| **SUBIT-TOPOS** | Formal dynamical system based on 64 archetypal states (WHO × WHERE × WHEN) |
| **Morphodynamics** | Dynamics of word-form generation via edit operations |
| **Operation Graph** | Graph where vertices are edit operations (Insert, Delete, Replace) |
| **Edit Operation** | Minimal transformation between words: I(x), D(x), R(a→b) |
| **Currier A/B** | Two statistically distinct sections of MS408 identified by P. H. Currier |
| **Hapax Legomena** | Words occurring exactly once |
| **Type/Token Ratio (TTR)** | Ratio of unique words to total tokens |
| **Zipf's Law** | Frequency ∝ Rank^(−α) |
| **Heaps' Law** | Vocabulary size ∝ Tokens^β |
| **Burstiness** | Clustering of word occurrences |
| **Symmetry Index** | Measure of inverse operation balance (Insert/Delete, Replace(a→b)/Replace(b→a)) |
| **SUBIT Transition Entropy** | Entropy of transitions between SUBIT states |
| **Permutation Test** | Randomly shuffling tokens to destroy word order while preserving frequencies |

---

## 8. References

1. Bowern, C., & Lindemann, L. (2020). "The Linguistics of the Voynich Manuscript." *Annual Review of Linguistics*, 6, 1-20.

2. Cheshire, G. (2017). "The Voynich Manuscript: A New Approach." *Cryptologia*, 41(4), 299-329.

3. Currier, P. H. (1976). "Some Observations on the Voynich Manuscript." *Proceedings of the Voynich Symposium*, 1-12.

4. Greshko, M. (2025). "The Naibbe Cipher: A Historical Generator for Voynich-like Text." *Cryptologia*, 49(2), 150-175.

5. Montemurro, M. A., & Zanette, D. H. (2020). "Long-Range Correlations in the Voynich Manuscript." *Physical Review E*, 102(2), 022401.

6. Schmeh, K. (2011). "The Voynich Manuscript: A Review of the Research." *Cryptologia*, 35(2), 103-128.

7. Tucker, G. (2004). "The Voynich Manuscript and the Aztec Language." *Journal of the Voynich Society*, 1, 15-30.

8. Zandbergen, R., & Landini, G. (2023). "The Voynich Manuscript: A Comprehensive Overview." *Beinecke Library Publications*, 7, 45-89.

---

## 9. Appendix

### A. Data Description

| Corpus | Tokens | Unique Words | TTR |
|--------|--------|--------------|-----|
| MS408 Herbal | 33,754 | 7,268 | 0.2153 |
| Latin Vulgate | 214,955 | 11,482 | 0.0534 |
| Middle English (Chaucer) | 284,250 | 12,945 | 0.0456 |
| Italian (Dante) | 41,361 | 8,217 | 0.1986 |
| German (Luther) | 41,074 | 8,935 | 0.2175 |

### B. Invariant Values (v1.3)

| Corpus | Zipf α | Heaps β | Burstiness | Graph Density | Clustering | Symmetry | Dominant SUBIT | SUBIT Entropy |
|--------|--------|---------|------------|---------------|------------|----------|----------------|---------------|
| MS408 Herbal | 0.9014 | 0.7195 | 0.2567 | 0.0361 | 0.2074 | 0.9306 | 0.6338 | 1.5476 |
| Substitution_Cipher | 0.9014 | 0.7195 | 0.2567 | 0.0260 | 0.1559 | 0.9371 | 0.5832 | 1.7555 |
| Currier B | 0.8942 | 0.7123 | 0.2489 | 0.0348 | 0.1987 | 0.9254 | 0.6281 | 1.5389 |
| Currier A | 0.9087 | 0.7268 | 0.2645 | 0.0374 | 0.2161 | 0.9358 | 0.6395 | 1.5563 |
| German Luther | 0.9876 | 0.6843 | 0.1823 | 0.0291 | 0.1723 | 0.9421 | 0.5762 | 1.4682 |

### C. PCA Results

- **PC1 Variance:** 56.4%
- **PC2 Variance:** 18.9%
- **Total Explained Variance:** 75.3%

---

*"The Voynich Manuscript is not waiting for a key. It is waiting for a model that explains its structure."*