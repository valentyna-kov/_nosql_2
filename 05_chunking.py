# scripts/05_chunking.py
import os
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

# Дані і .env лежать на рівень вище від scripts/
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
N_PAPERS = 30          # скільки найдовших анотацій беремо
CHUNK_WORDS = 60       # розмір fixed-чанка у словах
OVERLAP_WORDS = 10     # перекриття між сусідніми fixed-чанками
MAX_CHUNK_WORDS = 60   # ліміт слів для semantic-чанка
BATCH_SIZE = 100
TOP_K = 5

INDEXES = {
    "fixed": "arxiv-chunks-fixed",
    "semantic": "arxiv-chunks-semantic",
}

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet(BASE_DIR / "data" / "arxiv_subset.parquet")


def chunk_fixed(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Розбиває текст на чанки фіксованої довжини з перекриттям.

    Вікно з size слів зсувається на (size - overlap) слів, тому кінець
    кожного чанка повторюється на початку наступного. Речення при цьому
    можуть розрізатися посередині.

    :param text: вихідний текст
    :param size: кількість слів у чанку
    :param overlap: скільки слів повторюється між сусідніми чанками
    :return: список текстів чанків
    """
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break
    return chunks


def chunk_semantic(text: str, max_words: int = MAX_CHUNK_WORDS) -> list[str]:
    """Розбиває текст на чанки по межах речень.

    Речення додаються в поточний чанк, поки сумарна кількість слів
    не перевищить max_words, після чого починається новий чанк.
    Речення не розрізаються, тому чанки виходять різної довжини.

    :param text: вихідний текст
    :param max_words: максимальна кількість слів у чанку
    :return: список текстів чанків
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current: list[str] = []
    current_words = 0
    for sent in sentences:
        n = len(sent.split())
        if current and current_words + n > max_words:
            chunks.append(" ".join(current))
            current, current_words = [], 0
        current.append(sent)
        current_words += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def ensure_index(name: str):
    """Створює індекс Pinecone, якщо його ще немає, і повертає підключення.

    :param name: ім'я індексу
    :return: об'єкт індексу Pinecone
    """
    if name not in pc.list_indexes().names():
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(name)


def upload_chunks(index, papers: pd.DataFrame, chunker, kind: str) -> int:
    """Ріже анотації на чанки, кодує і заливає в індекс батчами.

    :param index: індекс Pinecone
    :param papers: датафрейм з відібраними статтями
    :param chunker: функція розбиття тексту на чанки
    :param kind: мітка стратегії ("fixed" або "semantic") для id чанків
    :return: загальна кількість завантажених чанків
    """
    vectors = []
    for _, row in papers.iterrows():
        for n, chunk in enumerate(chunker(row["abstract"])):
            emb = model.encode(chunk, normalize_embeddings=True)
            vectors.append({
                "id": f"{row['id']}_{kind}_{n}",
                "values": emb.tolist(),
                "metadata": {
                    "arxiv_id": row["id"],
                    "title": row["title"],
                    "chunk_text": chunk,
                    "chunk_num": n,
                    "year": int(row["year"]),
                    "category": row["category"],
                },
            })
    for start in tqdm(range(0, len(vectors), BATCH_SIZE), desc=f"Завантаження {kind}"):
        index.upsert(vectors=vectors[start:start + BATCH_SIZE])
    return len(vectors)


def search_chunks(index, query: str) -> list:
    """Шукає чанки, найближчі до запиту.

    :param query: текст запиту природною мовою
    :param index: індекс Pinecone з чанками
    :return: список збігів (топ-TOP_K) з метаданими
    """
    emb = model.encode(query, normalize_embeddings=True)
    res = index.query(vector=emb.tolist(), top_k=TOP_K, include_metadata=True)
    return res["matches"]


# --- 1. Відбираємо 30 статей із найдовшими анотаціями -------------------
df["abstract_words"] = df["abstract"].str.split().str.len()
papers = df.nlargest(N_PAPERS, "abstract_words")
print(f"Відібрано статей: {len(papers)}, "
      f"довжина анотацій: {papers['abstract_words'].min()}-{papers['abstract_words'].max()} слів")

# Демонстрація перекриття: стик перших двох fixed-чанків однієї статті
demo_chunks = chunk_fixed(papers.iloc[0]["abstract"])
print(f"\nПерекриття fixed-чанків ({OVERLAP_WORDS} слів) на прикладі статті "
      f"\"{papers.iloc[0]['title'][:60]}...\":")
print(f"  кінець чанка #0:   ...{' '.join(demo_chunks[0].split()[-OVERLAP_WORDS:])}")
print(f"  початок чанка #1:  {' '.join(demo_chunks[1].split()[:OVERLAP_WORDS])}...")

# --- 2-5. Чанкуємо, кодуємо, заливаємо в окремі індекси ------------------
indexes = {kind: ensure_index(name) for kind, name in INDEXES.items()}
chunkers = {"fixed": chunk_fixed, "semantic": chunk_semantic}

for kind in INDEXES:
    total = upload_chunks(indexes[kind], papers, chunkers[kind], kind)
    print(f"Стратегія {kind}: {total} чанків")

# --- 6. Пошук по чанках ---------------------------------------------------
# Перші два запити влучають у теми відібраних статей (астрофізика),
# третій свідомо поза корпусом — показує поведінку top-k без релевантних документів
TEST_QUERIES = [
    "dark matter distribution in galaxy clusters",
    "gamma-ray burst afterglow emission",
    "neural networks for prediction",
]

for query in TEST_QUERIES:
    print(f"\n=== Запит: \"{query}\" ===")
    for kind in INDEXES:
        print(f"\n  --- Топ-{TOP_K} ({kind} chunks) ---")
        for rank, m in enumerate(search_chunks(indexes[kind], query), 1):
            md = m["metadata"]
            print(f"  {rank}. Стаття:    {md['title']}")
            print(f"     Чанк #{int(md['chunk_num'])}, score={m['score']:.4f}")
            print(f"     Текст:     {md['chunk_text']}")
            print()
