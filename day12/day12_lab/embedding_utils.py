import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-embedding-001"

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)

CACHE_FILE = CACHE_DIR / "embeddings_cache.json"


def embed(texts, batch_size=100):
    if not texts:
        return []

    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            cache = json.load(file)
    else:
        cache = {}

    results = [None] * len(texts)
    missing = []

    for index, text in enumerate(texts):
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        if text_hash in cache:
            results[index] = cache[text_hash]
        else:
            missing.append((index, text, text_hash))

    print("Cache hits:", len(texts) - len(missing))
    print("New embeddings required:", len(missing))

    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]

        response = client.models.embed_content(
            model=MODEL,
            contents=[item[1] for item in batch],
        )

        for item, embedding in zip(batch, response.embeddings):
            index, text, text_hash = item
            vector = embedding.values

            cache[text_hash] = vector
            results[index] = vector

        with open(CACHE_FILE, "w", encoding="utf-8") as file:
            json.dump(cache, file)

    print("Vector dimension:", len(results[0]))

    return results