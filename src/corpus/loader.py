#!/usr/bin/env python3
"""
Завантаження корпусів з файлів.
"""

from pathlib import Path
from .tokenizer import tokenize_voynich

def load_voynich_corpus(filepath):
    """Завантажує MS408 з EVA-файлу."""
    tokens = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            tokens.extend(tokenize_voynich(line))
    return tokens

def load_voynich_with_folios(filepath):
    """
    Завантажує MS408 з мітками фоліо.
    Повертає (tokens, folios).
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
            if re.match(r'^f\d+[rv]\.\d+$', label):
                folio_id = label.split('.')[0]
                text_after_label = ' '.join(parts[1:])
                word_tokens = tokenize_voynich(text_after_label)
                tokens.extend(word_tokens)
                folios.extend([folio_id] * len(word_tokens))
            else:
                word_tokens = tokenize_voynich(line)
                tokens.extend(word_tokens)
                folios.extend(['unknown'] * len(word_tokens))
    return tokens, folios

def load_gutenberg_corpus(filepath, tokenizer):
    """Завантажує корпус з Project Gutenberg."""
    if not Path(filepath).exists():
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    return tokenizer(text)