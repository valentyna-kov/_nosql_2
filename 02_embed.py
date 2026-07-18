# scripts/02_embed.py
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Скрипт лежить у scripts/, дані та результати — на рівень вище
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PARQUET = BASE_DIR / "data" / "arxiv_subset.parquet"
OUTPUT_EMBEDDINGS = BASE_DIR / "embeddings" / "embeddings.npy"

MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

df = pd.read_parquet(INPUT_PARQUET)

# Формат входу, на якому навчали SPECTER2: заголовок + [SEP] + анотація
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

model = SentenceTransformer(MODEL_NAME)

# Нормалізуємо вектори, щоб cosine і dot product давали однаковий скор
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
)

print(f"Оброблено текстів: {embeddings.shape[0]}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")

# Створюємо директорію для результату, якщо її ще немає
OUTPUT_EMBEDDINGS.parent.mkdir(exist_ok=True)
np.save(OUTPUT_EMBEDDINGS, embeddings)
print(f"Збережено в {OUTPUT_EMBEDDINGS}")
