# scripts/04_search.py
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# Дані, ембеддинги і .env лежать на рівень вище від scripts/
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet(BASE_DIR / "data" / "arxiv_subset.parquet")  # повні тексти anotацій


def encode_query(text: str) -> np.ndarray:
    """Кодує пошуковий запит в ембеддинг.

    Нормалізація ввімкнена, щоб запит кодувався так само, як документи.

    :param text: текст запиту природною мовою
    :return: нормалізований вектор розмірності 768
    """
    return model.encode(text, normalize_embeddings=True)


def print_matches(matches) -> None:
    """Друкує результати пошуку у читабельному вигляді.

    :param matches: список збігів із відповіді Pinecone
                    (кожен містить score і metadata)
    """
    if not matches:
        print("  Нічого не знайдено.")
        return
    for rank, m in enumerate(matches, 1):
        md = m["metadata"]
        print(f"  {rank}. Назва:     {md['title']}")
        print(f"     Категорія: {md['category']}")
        print(f"     Рік:       {int(md['year'])}")
        print(f"     Score:     {m['score']:.4f}")
        print(f"     Абстракт:  {md['abstract'][:180]}...")
        print()


def search(query: str, flt: dict | None = None) -> list:
    """Виконує семантичний пошук за індексом Pinecone.

    :param query: текст запиту природною мовою
    :param flt: фільтр за метаданими у синтаксисі Pinecone
                (наприклад {"year": {"$lt": 2015}}), None — без фільтра
    :return: список збігів (топ-TOP_K) з метаданими
    """
    res = index.query(
        vector=encode_query(query).tolist(),
        top_k=TOP_K,
        include_metadata=True,
        filter=flt,
    )
    return res["matches"]


# --- 1. Чистий семантичний пошук ---------------------------------------
query = "teaching machines to recognize objects in pictures"
print(f"\n=== Семантичний пошук: \"{query}\" ===")
print_matches(search(query))

# --- 2. Пошук з фільтрами -----------------------------------------------
rl_query = "reinforcement learning"

# Приклад A: останні 5 років і категорія cs.LG
year_from = datetime.now().year - 5
print(f"\n=== Фільтр A: \"{rl_query}\", category=cs.LG, year >= {year_from} ===")
print_matches(search(rl_query, {"category": {"$eq": "cs.LG"}, "year": {"$gte": year_from}}))

# Приклад B: статті до 2015 року, будь-яка категорія
print(f"\n=== Фільтр B: \"{rl_query}\", year < 2015 ===")
print_matches(search(rl_query, {"year": {"$lt": 2015}}))

# --- 3. Порівняння метрик на локальних ембеддингах ----------------------
embeddings = np.load(BASE_DIR / "embeddings" / "embeddings.npy")
q = encode_query(query)

# Косинусна схожість: скалярний добуток, поділений на норми векторів
cosine = (embeddings @ q) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q))
# Скалярний добуток без нормування
dot = embeddings @ q
# Евклідова відстань (менше = ближче, тому сортування у зворотному напрямку)
l2 = np.linalg.norm(embeddings - q, axis=1)

metrics = {
    "cosine similarity": np.argsort(-cosine),
    "dot product": np.argsort(-dot),
    "L2 distance": np.argsort(l2),
}

values = {"cosine similarity": cosine, "dot product": dot, "L2 distance": l2}

print(f"\n=== Локальні метрики для запиту: \"{query}\" ===")
for name, order in metrics.items():
    print(f"\n  Топ-{TOP_K} за {name}:")
    for rank, i in enumerate(order[:TOP_K], 1):
        row = df.iloc[i]
        print(f"  {rank}. Назва:     {row['title']}")
        print(f"     Категорія: {row['category']}")
        print(f"     Рік:       {row['year']}")
        print(f"     Score:     {values[name][i]:.4f}")
        print(f"     Абстракт:  {row['abstract'][:180]}...")
        print()
