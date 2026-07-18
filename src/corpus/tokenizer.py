#!/usr/bin/env python3
"""
Токенізація для різних типів корпусів.
"""

import re
from collections import Counter

def tokenize_voynich(line):
    """
    Токенізація рядка MS408 (EVA-транскрипція).
    Видаляє маркери <...>, [...], {...}, розбиває по розділових знаках.
    """
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'\[[^\]]+\]', '', line)
    line = re.sub(r'\{[^\}]+\}', '', line)
    line = re.sub(r'[<>{}()\[\]]', '', line)
    tokens = re.split(r'[.,;:\s]+', line)
    return [t.strip() for t in tokens if t.strip() and not t.strip().isdigit()]

def tokenize_latin(text):
    """Токенізація латини (тільки літери)."""
    return re.findall(r'[a-z]+', text.lower())

def tokenize_english(text):
    """Токенізація англійської."""
    return re.findall(r'[a-z]+', text.lower())

def tokenize_italian(text):
    """Токенізація італійської (з діакритиками)."""
    return re.findall(r'[a-zàèéìòù]+', text.lower())

def tokenize_german(text):
    """Токенізація німецької."""
    return re.findall(r'[a-zäöüß]+', text.lower())