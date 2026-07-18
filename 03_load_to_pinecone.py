# scripts/03_load_to_pinecone.py
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# Дані, ембеддинги і .env лежать на рівень вище від scripts/
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

INPUT_PARQUET = BASE_DIR / "data" / "arxiv_subset.parquet"
INPUT_EMBEDDINGS = BASE_DIR / "embeddings" / "embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200  # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс, якщо він ще не існує
# Метрика cosine — ембеддинги нормалізовані (див. README, розділ 1.2)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    # Чекаємо, поки індекс стане готовим приймати запити
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)

index = pc.Index(INDEX_NAME)

df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
assert len(df) == len(embeddings), "Кількість записів і векторів не збігається"

# Формуємо об'єкти і заливаємо батчами
for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Завантаження в Pinecone"):
    batch = df.iloc[start:start + BATCH_SIZE]
    vectors = []
    for i, row in batch.iterrows():
        vectors.append({
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": row["id"],
                "title": row["title"],
                # Метадані одного вектора обмежені 40 KB, тому довгі поля обрізаємо;
                # повний abstract залишається в parquet і дістається за id
                "abstract": row["abstract"][:500],
                "authors": row["authors"][:200],
                "year": int(row["year"]),
                "category": row["category"],
            },
        })
    index.upsert(vectors=vectors)

# Лічильник в describe_index_stats оновлюється з затримкою в кілька секунд
time.sleep(5)
stats = index.describe_index_stats()
print(f"Векторів в індексі: {stats['total_vector_count']}")
