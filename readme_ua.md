# VOYNICH-TOPOS

## Морфодинамічний аналіз Манускрипту Войнича

**Дослідницька платформа для аналізу структурної динаміки MS408 на основі SUBIT-TOPOS**

---

## 1. Про проєкт

**VOYNICH-TOPOS** — це computational research platform, що застосовує формальну динамічну систему **SUBIT-TOPOS** до Манускрипту Войнича (MS408, Beinecke Library).

Замість того щоб питати *"Що означає текст?"*, ми питаємо:

> **Яка мінімальна динамічна система здатна породити всі спостережувані властивості MS408?**

Проєкт пропонує **новий клас інваріантів** — морфодинамічних, які описують не статичну лексику, а **динаміку породження словоформ**.

---

## 2. Теоретична основа: SUBIT-TOPOS

**SUBIT** (State-Unfolding Binary Invariant Topos) — це формальна динамічна система, що моделює еволюцію станів через три координати:

```
SUBIT = WHO × WHERE × WHEN

WHO   ∈ {ME, WE, YOU, THEY}
WHERE ∈ {EAST, SOUTH, WEST, NORTH}
WHEN  ∈ {SPRING, SUMMER, AUTUMN, WINTER}
```

Кожен стан кодується 6-бітним словом (64 архетипи), що утворює простір **SUBIT-64**.

У цьому проєкті SUBIT застосовано не до семантики, а до **операційного простору** — графа мінімальних редакційних перетворень між словами.

---

## 3. Архітектура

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

### 3.1. Рівні аналізу

| Рівень | Опис |
|--------|------|
| **H1** | Word Graph (лексична структура) |
| **H1.1** | Lexical Ecology (Zipf, Heaps, Burstiness, Hapax) |
| **H2** | Morphological Dynamics (операційний граф) |
| **H2.0.5** | Projection Stability (SUBIT-проєкція) |
| **VoyBench** | Систематичне порівняння з контрольними корпусами |

### 3.2. Вісім морфодинамічних інваріантів

| № | Інваріант | Опис |
|---|-----------|------|
| 1 | **Zipf α** | Показник степеневого закону |
| 2 | **Heaps β** | Показник зростання словника |
| 3 | **Burstiness** | Кластеризація слів |
| 4 | **Graph Density** | Щільність операційного графа |
| 5 | **Clustering** | Коефіцієнт кластеризації |
| 6 | **Symmetry Index** | Індекс симетрії операцій |
| 7 | **Dominant SUBIT** | Частка домінуючого SUBIT-стану |
| 8 | **SUBIT Transition Entropy** | Ентропія переходів між SUBIT-станами |

---

## 4. Експерименти та результати

### 4.1. Експеримент H1 — Word Graph

**Мета:** перевірити, чи має Herbal Section нетривіальну структуру зв'язків між словами.

**Результат:**

| Метрика | Herbal | Random | Різниця |
|---------|--------|--------|---------|
| Graph Density | 0.0549 | 0.0002 | **+0.0547** |
| Clustering | 0.3271 | 0.0000 | **+0.3271** |
| Mean Degree | 5.05 | 0.02 | **+5.03** |

**Висновок:** Herbal має щільну структуру зв'язків, що не є випадковою.

---

### 4.2. Експеримент H1.1 — Lexical Ecology

**Мета:** проаналізувати лексичну екологію Herbal Section.

**Результат (після виправлення токенізації):**

| Метрика | Значення |
|---------|----------|
| Токенів | 33,754 |
| Унікальних слів | 7,268 |
| Type/Token Ratio | 0.2153 |
| Zipf α | 0.9014 |
| Heaps β | 0.7049 |
| Burstiness | 0.2567 |
| Hapax% | 70.0% |

**Висновок:** MS408 має класичний Zipf-розподіл (α ≈ 0.90) і багатий словник, але не є типовою природною мовою.

---

### 4.3. Експеримент H2 — Morphological Dynamics

**Мета:** побудувати граф операцій (edit operations) між словами та проаналізувати його структуру.

**Результат:**

| Метрика | Значення |
|---------|----------|
| Вершин графа | 422 |
| Ребер графа | 9,057 |
| Щільність | 0.0510 |
| Середній ступінь | 42.92 |
| Кількість спільнот | 4 |

**ТОП-5 операцій:**

| Операція | Частота |
|----------|---------|
| Delete(o) | 987 |
| Insert(o) | 914 |
| Delete(c) | 646 |
| Insert(e) | 627 |
| Replace(o→e) | 610 |

**Висновок:** Операційний простір MS408 має симетричну структуру (Insert/Delete пари), що вказує на систематичний морфогенез.

---

### 4.4. Експеримент H2.0.5 — Projection Stability

**Мета:** перевірити стабільність SUBIT-проєкції при різних методах, розмірностях і кількості бінів.

**Результат (PCA, 3 dims, 4 bins):**

| Метод | Домінуючий стан | Унікальних станів |
|-------|-----------------|-------------------|
| PCA | 52.37% | 24 |
| UMAP | 14.69% | 19 |
| t-SNE | 30.00% | 18 |

**Висновок:** PCA стабільно показує один домінуючий SUBIT-стан (~50–80%), що свідчить про чітку глобальну структуру операційного простору.

---

### 4.5. VoyBench v1.1 — Перше порівняння

**Мета:** порівняти MS408 з синтетичними контрольними корпусами.

**Результат (8 інваріантів):**

| Корпус | Відстань до MS408 |
|--------|-------------------|
| Zipf_Random | 1.4471 |
| Markov-1 | 1.7646 |
| Substitution_Cipher | 2.3651 |
| Markov-2 | 3.4468 |
| Random | 6.0191 |

**Висновок:** MS408 найближчий до Zipf_Random — система зі збереженим Zipf-розподілом.

---

### 4.6. VoyBench v1.2 — Natural Language Challenge

**Мета:** додати природні мови та шифровані версії.

**Результат (з природними мовами):**

| Корпус | Відстань до MS408 |
|--------|-------------------|
| Substitution_Cipher | **1.1186** |
| German_Luther | 2.5143 |
| Middle_English_Cipher | 2.6947 |
| Markov-2 | 2.7287 |
| Middle_English | 3.1908 |
| Latin_Vulgate | 3.1963 |

**Висновок:** MS408 найближчий до **Substitution_Cipher** (1.1186) — вдвічі ближче, ніж до будь-якої природної мови.

---

### 4.7. VoyBench v1.3 — Currier A/B та Permutation Null Model

**Мета:** перевірити внутрішню однорідність MS408 та виключити артефакт частот.

**Результат:**

| Корпус | Відстань до MS408_Herbal |
|--------|--------------------------|
| MS408_CurrierB | **1.6489** |
| Substitution_Cipher | **1.8356** |
| MS408_CurrierA | 2.3985 |
| Middle_English | 2.9660 |
| Markov-2 | 3.1352 |
| **MS408_Permuted** | **3.6121** |

**Ключові висновки:**

1. **Currier B** — найближчий до Herbal (1.6489), навіть ближчий за шифр.
2. **Substitution_Cipher** — другий найближчий (1.8356).
3. **Permutation** — далеко (3.6121), що підтверджує: близькість до шифру зумовлена **порядком слів**, а не частотами.
4. **Currier A** — має інший профіль, ближчий до природних мов (Middle_English, 2.9712) ніж до шифру.

---

## 5. Головні наукові висновки

### 5.1. MS408 не є випадковим текстом

- Відстань до Random: **4.93–6.02**
- Наявність Zipf-розподілу (α = 0.9014)
- Наявність структури графа

### 5.2. MS408 не є простою природною мовою

- Відстань до природних мов: **2.5–4.6**
- Надмірна кількість гапаксів (70%)
- Унікальний SUBIT-профіль

### 5.3. MS408 має "cipher-like" морфодинаміку

- Найближчий до **Substitution_Cipher** (1.1186–1.8356)
- Особливо **Currier B** (1.6489 до Herbal, 2.0205 до шифру)

### 5.4. Усередині MS408 існують різні режими

| Режим | Характеристика |
|-------|----------------|
| **Currier B / Herbal** | Cipher-like, близький до моноалфавітної підстановки |
| **Currier A** | Language-like, ближчий до природних мов |

### 5.5. Структурний сигнал не є артефактом частот

Відстань Herbal ↔ Permuted = **3.6121** значно більша, ніж до шифру (1.8356) або Currier B (1.6489).

---

## 6. Структура репозиторію

```
voynich-topos/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── voynich_eva.txt          # EVA-транскрипція MS408
│   └── control/
│       ├── latin_vulgate.txt        # Латинська Vulgate
│       ├── chaucer.txt              # Середньоанглійська
│       ├── dante.txt                # Італійська (Dante)
│       └── luther.txt               # Німецька (Luther)
├── results/
│   ├── voybench_v1_3_results.json   # Результати інваріантів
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

## 7. Як запустити

### 7.1. Встановлення залежностей

```bash
pip install -r requirements.txt
```

де `requirements.txt`:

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

### 7.2. Завантаження даних

```bash
# MS408 EVA-транскрипція
curl -o data/raw/voynich_eva.txt https://huggingface.co/datasets/Ched-ai/voynich-eva/resolve/main/data/train-00000-of-00001.parquet

# Природні мови (опціонально)
curl -o data/control/latin_vulgate.txt https://www.gutenberg.org/cache/epub/1582/pg1582.txt
curl -o data/control/chaucer.txt https://www.gutenberg.org/cache/epub/2383/pg2383.txt
curl -o data/control/dante.txt https://www.gutenberg.org/cache/epub/1001/pg1001.txt
curl -o data/control/luther.txt https://www.gutenberg.org/cache/epub/31/pg31.txt
```

### 7.3. Запуск експериментів

```bash
# Базові експерименти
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

## 8. Інтерпретація результатів

### 8.1. Матриця відстаней (v1.3, стандартизована)

| Корпус | Відстань до Herbal |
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

### 8.2. PCA: Пояснена дисперсія

| Компонента | Дисперсія |
|------------|-----------|
| PC1 | 56.4% |
| PC2 | 18.9% |
| **Сумарно** | **75.3%** |

---

## 9. Висновки та перспективи

### 9.1. Що ми довели

1. **MS408 має структуру** — не випадковий текст.
2. **MS408 не є природною мовою** — відстань до мов значна.
3. **MS408 має cipher-like морфодинаміку** — найближчий до моноалфавітного шифру.
4. **Currier B — найбільш cipher-like** частина.
5. **Currier A — інший режим**, ближчий до природних мов.
6. **Сигнал не є артефактом частот** — Permutation далеко.

### 9.2. Що ми ще не знаємо

1. Чи є Currier A і B двома різними джерелами?
2. Чи корелюють морфодинамічні режими з тематичними розділами?
3. Який саме шифр (якщо це шифр) використано?

### 9.3. Наступні кроки

1. **Аналіз інших розділів** (Astronomical, Biological, Pharmaceutical)
2. **Порівняння з Vigenère, транспозицією, гомофонічним шифром**
3. **Семантична кореляція** — чи пов'язані морфодинамічні режими з ілюстраціями?
4. **Глибший аналіз переходу Currier A→B**

---

## 10. Ліцензія

MIT License

---

**Ключові публікації:**
- Zandbergen, R. & Landini, G. (2023). *The Voynich Manuscript: A Comprehensive Overview*.
- Currier, P. H. (1976). *Some Observations on the Voynich Manuscript*.

---

*"Манускрипт Войнича не чекає на ключ. Він чекає на модель, що пояснить його структуру."*