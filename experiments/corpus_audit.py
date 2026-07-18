#!/usr/bin/env python3
"""
VOYNICH-TOPOS · Corpus Audit
Повна перевірка токенізації та нормалізації корпусу MS408
"""

import re
from collections import Counter
from pathlib import Path

# ============================================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ============================================================

def load_raw_tokens(filepath):
    """Завантажує токени без жодної обробки, тільки розбиття по пробілах"""
    tokens = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Тільки розбиття по пробілах - НІЯКОЇ ОЧИСТКИ
            words = line.split()
            tokens.extend(words)
    return tokens

def load_cleaned_tokens(filepath):
    """Завантажує токени з очисткою від спеціальних символів"""
    tokens = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Очищення від спеціальних символів
            line = re.sub(r'<[^>]+>', '', line)
            line = re.sub(r'\[[^\]]+\]', '', line)
            line = re.sub(r'\{[^\}]+\}', '', line)
            line = re.sub(r'[{}<>()\[\];:,.!?@#\$%]', '', line)
            words = line.split()
            tokens.extend(words)
    return tokens

# ============================================================
# 2. ОСНОВНІ ПЕРЕВІРКИ
# ============================================================

def check_basic_stats(tokens, name="Корпус"):
    """Базова статистика токенів"""
    counter = Counter(tokens)
    print(f"\n📊 {name}")
    print("=" * 60)
    print(f"  Загальна кількість токенів:  {len(tokens):,}")
    print(f"  Унікальних токенів:          {len(counter):,}")
    print(f"  Type/Token Ratio (TTR):      {len(counter)/len(tokens):.4f}")
    
    # Розподіл частот
    freq_dist = Counter(counter.values())
    hapax = freq_dist.get(1, 0)
    dis = freq_dist.get(2, 0)
    tris = freq_dist.get(3, 0)
    
    print(f"\n  📈 Розподіл частот:")
    print(f"    Hapax legomena (1 раз):    {hapax:>6} ({hapax/len(counter)*100:>5.1f}% словника)")
    print(f"    Dis legomena (2 рази):     {dis:>6} ({dis/len(counter)*100:>5.1f}% словника)")
    print(f"    Tris legomena (3 рази):    {tris:>6} ({tris/len(counter)*100:>5.1f}% словника)")
    print(f"    >3 рази:                   {len(counter)-hapax-dis-tris:>6}")
    
    # ТОП-30
    print(f"\n  🏆 ТОП-30 найчастіших токенів:")
    print("    " + "-" * 40)
    for i, (word, count) in enumerate(counter.most_common(30), 1):
        print(f"    {i:2}. {word:25} {count:>5}")
    
    return counter

def check_special_characters(tokens):
    """Перевіряє наявність спеціальних символів у токенах"""
    special_chars = set('<>[]{}();:,.!?@#$%^&*()')
    
    tokens_with_special = []
    special_counts = Counter()
    
    for t in tokens:
        found = [c for c in t if c in special_chars]
        if found:
            tokens_with_special.append(t)
            for c in set(found):
                special_counts[c] += 1
    
    print(f"\n🔍 ТОКЕНИ ЗІ СПЕЦІАЛЬНИМИ СИМВОЛАМИ")
    print("=" * 60)
    print(f"  Токенів зі спецсимволами: {len(tokens_with_special)}")
    print(f"  Відсоток від усіх токенів: {len(tokens_with_special)/len(tokens)*100:.2f}%")
    
    if tokens_with_special:
        print(f"\n  Спеціальні символи (топ-10):")
        for char, count in special_counts.most_common(10):
            print(f"    '{char}': {count} разів")
        
        print(f"\n  Приклади токенів зі спецсимволами (перші 20):")
        for t in tokens_with_special[:20]:
            print(f"    {repr(t)}")
    
    return tokens_with_special

def check_known_frequent_words(counter):
    """Перевіряє частоти відомих слів MS408"""
    known_frequent = [
        'daiin', 'ol', 'chedy', 'qokedy', 'qokeedy', 
        'shy', 'shedy', 'okaiin', 'otaiin', 'kar',
        'qokain', 'chey', 'cthar', 'sor', 'or',
        'y', 'k', 's', 'ar', 'al'
    ]
    
    print(f"\n📖 ЧАСТОТИ ВІДОМИХ СЛІВ")
    print("=" * 60)
    
    found = 0
    for word in known_frequent:
        count = counter.get(word, 0)
        if count > 0:
            found += 1
            print(f"  {word:15} {count:>5}")
    
    if found == 0:
        print("  ⚠️ ЖОДНЕ З ВІДОМИХ СЛІВ НЕ ЗНАЙДЕНО!")
        print("  Це означає, що токенізація, ймовірно, неправильна.")
    elif found < 5:
        print(f"\n  ⚠️ ЗНАЙДЕНО ТІЛЬКИ {found} З {len(known_frequent)} ВІДОМИХ СЛІВ")
    
    return found

def check_variants_of_word(counter, word='daiin'):
    """Перевіряє всі варіанти заданого слова"""
    print(f"\n🔎 ВАРІАНТИ СЛОВА '{word}'")
    print("=" * 60)
    
    variants = []
    for token, count in counter.most_common(200):
        if word in token:
            variants.append((token, count))
    
    if variants:
        for token, count in variants[:20]:
            print(f"  {repr(token):30} {count:>5}")
        if len(variants) > 20:
            print(f"  ... та ще {len(variants)-20} варіантів")
    else:
        print(f"  Слово '{word}' не знайдено в жодному вигляді")
    
    return variants

def check_token_lengths(tokens):
    """Аналізує довжини токенів"""
    lengths = [len(t) for t in tokens]
    
    print(f"\n📏 РОЗПОДІЛ ДОВЖИНИ ТОКЕНІВ")
    print("=" * 60)
    print(f"  Мінімальна довжина:  {min(lengths)}")
    print(f"  Максимальна довжина: {max(lengths)}")
    print(f"  Середня довжина:     {sum(lengths)/len(lengths):.2f}")
    print(f"  Медіана довжини:    {sorted(lengths)[len(lengths)//2]}")
    
    # Розподіл довжин
    length_dist = Counter(lengths)
    print(f"\n  Розподіл довжин (топ-10):")
    for length, count in sorted(length_dist.items())[:10]:
        print(f"    Довжина {length:2}: {count:>5} токенів ({count/len(tokens)*100:>5.1f}%)")
    
    # Дуже довгі токени (>20)
    long_tokens = [(i, t) for i, t in enumerate(tokens) if len(t) > 20]
    if long_tokens:
        print(f"\n  ⚠️ ЗНАЙДЕНО {len(long_tokens)} ТОКЕНІВ ДОВШИХ ЗА 20 СИМВОЛІВ:")
        for i, t in long_tokens[:10]:
            print(f"    [{i:4}] {repr(t)} (довжина {len(t)})")
    
    return lengths, long_tokens

def check_metadata_patterns(tokens):
    """Перевіряє наявність метаданих у токенах"""
    folio_pattern = re.compile(r'^f\d+[rv]\.\d+$')
    number_pattern = re.compile(r'^\d+$')
    
    metadata_tokens = []
    number_tokens = []
    
    for t in tokens:
        if folio_pattern.match(t):
            metadata_tokens.append(t)
        elif number_pattern.match(t):
            number_tokens.append(t)
    
    print(f"\n📋 МЕТАДАНІ В ТОКЕНАХ")
    print("=" * 60)
    print(f"  Токенів, що виглядають як фоліо (f1r.1): {len(metadata_tokens)}")
    print(f"  Токенів, що виглядають як числа:          {len(number_tokens)}")
    
    if metadata_tokens:
        print(f"\n  Приклади токенів-фоліо (перші 10):")
        for t in metadata_tokens[:10]:
            print(f"    {repr(t)}")
    
    return metadata_tokens, number_tokens

def check_cleaned_vs_raw(raw_tokens, cleaned_tokens):
    """Порівнює сирі та очищені токени"""
    raw_counter = Counter(raw_tokens)
    clean_counter = Counter(cleaned_tokens)
    
    print(f"\n🧹 ПОРІВНЯННЯ: RAW vs CLEANED")
    print("=" * 60)
    print(f"  Сирі токени:        {len(raw_tokens):,} токенів, {len(raw_counter):,} унікальних")
    print(f"  Очищені токени:     {len(cleaned_tokens):,} токенів, {len(clean_counter):,} унікальних")
    print(f"  Різниця:            {len(raw_tokens)-len(cleaned_tokens):,} токенів видалено")
    
    # Порівнюємо ТОП-10
    print(f"\n  ТОП-10 СИРИХ ТОКЕНІВ:")
    for word, count in raw_counter.most_common(10):
        print(f"    {word:30} {count:>5}")
    
    print(f"\n  ТОП-10 ОЧИЩЕНИХ ТОКЕНІВ:")
    for word, count in clean_counter.most_common(10):
        print(f"    {word:30} {count:>5}")

def check_for_concatenation(tokens):
    """Перевіряє, чи не є токени конкатенацією кількох слів"""
    # Шукаємо слова, які містять крапки (можливе розділення)
    dotted = [t for t in tokens if '.' in t and not t.startswith('f')]
    
    print(f"\n🔗 МОЖЛИВА КОНКАТЕНАЦІЯ")
    print("=" * 60)
    print(f"  Токенів з крапками (не фоліо): {len(dotted)}")
    
    if dotted:
        print(f"\n  Приклади (перші 20):")
        for t in dotted[:20]:
            print(f"    {repr(t)}")
        print(f"\n  ⚠️ Це може означати, що слова були об'єднані крапками")
        print(f"     Наприклад: 'qokedy.daiin' замість 'qokedy' 'daiin'")

# ============================================================
# 3. ГОЛОВНА ФУНКЦІЯ
# ============================================================

def main():
    print("=" * 70)
    print("VOYNICH-TOPOS · CORPUS AUDIT")
    print("Перевірка токенізації корпусу MS408")
    print("=" * 70)
    
    # Завантаження
    filepath = 'data/raw/voynich_eva.txt'
    
    if not Path(filepath).exists():
        print(f"\n❌ ПОМИЛКА: Файл {filepath} не знайдено!")
        return
    
    print(f"\n📂 Завантаження файлу: {filepath}")
    
    raw_tokens = load_raw_tokens(filepath)
    cleaned_tokens = load_cleaned_tokens(filepath)
    
    print(f"   Сирих токенів:     {len(raw_tokens)}")
    print(f"   Очищених токенів:  {len(cleaned_tokens)}")
    
    # ============================================================
    # АУДИТ СИРИХ ТОКЕНІВ
    # ============================================================
    
    print("\n" + "=" * 70)
    print("АУДИТ СИРИХ ТОКЕНІВ (RAW)")
    print("=" * 70)
    
    raw_counter = check_basic_stats(raw_tokens, "Сирі токени")
    check_special_characters(raw_tokens)
    check_known_frequent_words(raw_counter)
    check_variants_of_word(raw_counter, 'daiin')
    check_token_lengths(raw_tokens)
    check_metadata_patterns(raw_tokens)
    check_for_concatenation(raw_tokens)
    
    # ============================================================
    # АУДИТ ОЧИЩЕНИХ ТОКЕНІВ
    # ============================================================
    
    print("\n" + "=" * 70)
    print("АУДИТ ОЧИЩЕНИХ ТОКЕНІВ (CLEANED)")
    print("=" * 70)
    
    clean_counter = check_basic_stats(cleaned_tokens, "Очищені токени")
    check_known_frequent_words(clean_counter)
    check_variants_of_word(clean_counter, 'daiin')
    
    # ============================================================
    # ПОРІВНЯННЯ
    # ============================================================
    
    check_cleaned_vs_raw(raw_tokens, cleaned_tokens)
    
    # ============================================================
    # ВИСНОВКИ
    # ============================================================
    
    print("\n" + "=" * 70)
    print("ВИСНОВКИ АУДИТУ")
    print("=" * 70)
    
    # Перевіряємо ключові індикатори
    issues = []
    
    # Перевірка TTR
    ttr_raw = len(raw_counter) / len(raw_tokens)
    if ttr_raw > 0.9:
        issues.append(f"❌ Надзвичайно високий TTR: {ttr_raw:.4f} (очікується < 0.5)")
    
    # Перевірка наявності відомих слів
    known_count = 0
    for word in ['daiin', 'qokedy', 'chedy', 'ol']:
        if raw_counter.get(word, 0) > 0:
            known_count += 1
    
    if known_count < 3:
        issues.append(f"❌ Знайдено лише {known_count} з 4 відомих слів (daiin, qokedy, chedy, ol)")
    
    # Перевірка спеціальних символів
    special_tokens = [t for t in raw_tokens if any(c in '<>[]{}();:,.!?@#$%' for c in t)]
    if len(special_tokens) > len(raw_tokens) * 0.5:
        issues.append(f"❌ {len(special_tokens)/len(raw_tokens)*100:.1f}% токенів містять спеціальні символи")
    
    # Перевірка метаданих
    metadata = [t for t in raw_tokens if re.match(r'^f\d+[rv]\.\d+$', t)]
    if metadata:
        issues.append(f"⚠️ Знайдено {len(metadata)} токенів, що виглядають як метадані (f1r.1)")
    
    # Вивід висновків
    if issues:
        print("\n🔴 ВИЯВЛЕНО ПРОБЛЕМИ:")
        for issue in issues:
            print(f"  {issue}")
    else:
        print("\n✅ АУДИТ ПРОЙДЕНО УСПІШНО")
        print("   Токенізація виглядає коректною.")
        print("   Можна продовжувати з експериментами.")
    
    print("\n" + "=" * 70)
    print("АУДИТ ЗАВЕРШЕНО")
    print("=" * 70)

if __name__ == '__main__':
    main()