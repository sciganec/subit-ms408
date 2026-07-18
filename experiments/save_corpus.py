from datasets import load_dataset

print("Завантаження датасету...")
ds = load_dataset("Ched-ai/voynich-eva")

# Створіть папку, якщо її немає
import os
os.makedirs('data/raw', exist_ok=True)

# Збереження у файл
with open('data/raw/voynich_eva.txt', 'w', encoding='utf-8') as f:
    for row in ds['train']:
        f.write(row['text'] + '\n')

print(f"Збережено {len(ds['train'])} рядків у data/raw/voynich_eva.txt")

# Покажемо перші 5 рядків для перевірки
print("\nПерші 5 рядків збереженого файлу:")
with open('data/raw/voynich_eva.txt', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i < 5:
            print(line.strip())