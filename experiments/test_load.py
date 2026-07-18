from datasets import load_dataset

# Завантаження EVA-транскрипції
print("Завантаження датасету...")
ds = load_dataset("Ched-ai/voynich-eva")
print(f"Рядків: {len(ds['train'])}")

# Перші 5 рядків
print("\nПерші 5 рядків:")
for row in ds['train'].select(range(5)):
    print(row['text'])