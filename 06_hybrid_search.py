# scripts/06_hybrid_search.py
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# Дані і .env лежать на рівень вище від scripts/
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10     # беремо ширше, щоб RRF мав що переранжовувати
RRF_K = 60     # константа згладжування у формулі RRF
SHOW_K = 5     # скільки результатів друкуємо

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet(BASE_DIR / "data" / "arxiv_subset.parquet").reset_index(drop=True)


def tokenize(text: str) -> list[str]:
    """Проста токенізація для BM25: нижній регістр і слова з букв/цифр.

    :param text: вихідний текст
    :return: список токенів
    """
    return re.findall(r"\w+", text.lower())


# --- 1. Локальний BM25-індекс по заголовках і анотаціях -----------------
corpus = (df["title"] + " " + df["abstract"]).tolist()
bm25 = BM25Okapi([tokenize(doc) for doc in corpus])
print(f"BM25-індекс побудовано: {len(corpus)} документів")


def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Пошук за BM25.

    :param query: текст запиту
    :param top_k: скільки результатів повернути
    :return: список пар (індекс документа в df, BM25-скор)
    """
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in order]


def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Векторний пошук через Pinecone.

    :param query: текст запиту
    :param top_k: скільки результатів повернути
    :return: список пар (індекс документа в df, cosine-скор)
    """
    emb = model.encode(query, normalize_embeddings=True)
    res = index.query(vector=emb.tolist(), top_k=top_k, include_metadata=False)
    # id вигляду "paper_<номер>" перетворюємо назад в індекс датафрейму
    return [(int(m["id"].split("_")[1]), float(m["score"])) for m in res["matches"]]


def rrf_fusion(rankings: list[list[int]], k: int = RRF_K, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Об'єднує ранжовані списки через Reciprocal Rank Fusion.

    Кожен документ отримує скор sum(1 / (k + rank)) за всіма списками,
    де rank — позиція документа в списку (з 1). Документ, відсутній
    у списку, внеску від цього списку не отримує.

    :param rankings: списки індексів документів, упорядковані за релевантністю
    :param k: константа згладжування (типове значення 60)
    :param top_k: скільки результатів повернути
    :return: список пар (індекс документа, RRF-скор), за спаданням скору
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return fused[:top_k]


def hybrid_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Гібридний пошук: BM25 + векторний, об'єднані через RRF.

    :param query: текст запиту
    :param top_k: скільки результатів повернути
    :return: список пар (індекс документа, RRF-скор)
    """
    bm25_ids = [i for i, _ in bm25_search(query)]
    vector_ids = [i for i, _ in vector_search(query)]
    return rrf_fusion([bm25_ids, vector_ids], top_k=top_k)


def print_results(results: list[tuple[int, float]], score_name: str):
    """Друкує результати пошуку з полями статті.

    :param results: список пар (індекс документа, скор)
    :param score_name: підпис скору (BM25 / cosine / RRF)
    """
    for rank, (i, score) in enumerate(results[:SHOW_K], 1):
        row = df.iloc[i]
        print(f"  {rank}. Назва:     {row['title']}")
        print(f"     Категорія: {row['category']}, рік: {row['year']}")
        print(f"     {score_name}: {score:.4f}")
        print()


# --- Демонстрація: три типи запитів --------------------------------------
QUERIES = [
    ("точний термін", "BERT fine-tuning"),
    ("ім'я автора", "Yann LeCun convolutional networks"),
    ("перефразування", "making computers understand human emotions from text"),
]

for kind, query in QUERIES:
    print(f"\n{'=' * 70}")
    print(f"=== Запит ({kind}): \"{query}\" ===")

    print(f"\n--- Топ-{SHOW_K} BM25 ---")
    print_results(bm25_search(query), "BM25")

    print(f"--- Топ-{SHOW_K} векторний (Pinecone) ---")
    print_results(vector_search(query), "cosine")

    print(f"--- Топ-{SHOW_K} гібридний (RRF, k={RRF_K}) ---")
    print_results(hybrid_search(query), "RRF")
