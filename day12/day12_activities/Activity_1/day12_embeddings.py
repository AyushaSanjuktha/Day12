import os
import numpy as np
from google import genai
from dotenv import load_dotenv
import hashlib
import json
from pathlib import Path
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)

CACHE_FILE = CACHE_DIR / "embeddings_cache.json"
def get_text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
def embed(texts, batch_size=100):
    # Load existing cache
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            cache = json.load(file)
    else:
        cache = {}

    results = [None] * len(texts)
    missing_texts = []
    missing_indices = []

    # Check which texts are already cached
    for index, text in enumerate(texts):
        text_hash = get_text_hash(text)

        if text_hash in cache:
            results[index] = cache[text_hash]
        else:
            missing_texts.append(text)
            missing_indices.append(index)

    print("Cache hits:", len(texts) - len(missing_texts))
    print("New embeddings required:", len(missing_texts))

    # Generate embeddings in batches
    for start in range(0, len(missing_texts), batch_size):
        batch = missing_texts[start:start + batch_size]

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch
        )

        for text, embedding in zip(batch, response.embeddings):
            vector = embedding.values
            text_hash = get_text_hash(text)

            cache[text_hash] = vector

            original_index = missing_indices[
                missing_texts.index(text)
            ]

            results[original_index] = vector

    # Save updated cache
    with open(CACHE_FILE, "w", encoding="utf-8") as file:
        json.dump(cache, file)

    print("Vector dimension:", len(results[0]))

    return results
sentences = [
    "I love learning Python programming.",
    "Python is a popular programming language.",
    "Machine learning helps computers learn from data.",
    "Artificial intelligence makes machines intelligent.",
    "Deep learning is a part of machine learning.",
    "I enjoy developing software applications.",
    "The weather is sunny today.",
    "It is raining heavily outside.",
    "I like playing cricket with my friends.",
    "Football is an exciting outdoor sport.",
    "I am studying computer science engineering.",
    "Programming helps solve real-world problems.",
    "Natural language processing helps computers understand text.",
    "AI can generate human-like responses.",
    "I enjoy reading technology articles.",
    "The restaurant serves delicious food.",
    "I am learning about vector embeddings.",
    "Embeddings convert text into numerical vectors.",
    "My laptop is running slowly.",
    "Computers use processors to execute instructions."
]

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=sentences
)

embeddings = np.array(
    [item.values for item in response.embeddings]
)

print("Total sentences embedded:", len(embeddings))
print("Embedding dimensions:", embeddings.shape[1])


# Calculate cosine similarity

normalized_embeddings = embeddings / np.linalg.norm(
    embeddings, axis=1, keepdims=True
)

similarity_matrix = np.dot(
    normalized_embeddings,
    normalized_embeddings.T
)

print("\n========== SIMILARITY MATRIX ==========")
print(np.round(similarity_matrix, 2))

# Find the closest pair of sentences

search_matrix = similarity_matrix.copy()
np.fill_diagonal(search_matrix, -1)

i, j = np.unravel_index(
    np.argmax(search_matrix),
    search_matrix.shape
)
print("\n========== CLOSEST PAIR ==========")

print("Sentence 1:", sentences[i])
print("Sentence 2:", sentences[j])
print("Similarity:", round(similarity_matrix[i][j], 4))

# Find top 3 nearest neighbours for each sentence

print("\n========== NEAREST NEIGHBOURS ==========")

for i in range(len(sentences)):
    nearest_indices = np.argsort(search_matrix[i])[::-1][:3]

    print(f"\nSentence {i + 1}: {sentences[i]}")

    for rank, index in enumerate(nearest_indices, start=1):
        print(
            f"{rank}. {sentences[index]} "
            f"(Similarity: {similarity_matrix[i][index]:.4f})"
        )

# Activity 2: Compare word embeddings

words = ["refund", "reimbursement"]

word_response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=words
)

word_embeddings = np.array(
    [item.values for item in word_response.embeddings]
)

word_embeddings = word_embeddings / np.linalg.norm(
    word_embeddings, axis=1, keepdims=True
)

word_similarity = np.dot(
    word_embeddings[0], word_embeddings[1]
)
#Activity 2: Compare word embeddings
print("\n========== WORD SIMILARITY ==========")
print("Word 1:", words[0])
print("Word 2:", words[1])
print("Similarity:", round(float(word_similarity), 4))

# Activity 3: Generate embeddings using cached API

test_texts = [
    "I love learning Python programming.",
    "Machine learning helps computers learn from data.",
    "Artificial intelligence makes machines intelligent.",
    "Embeddings convert text into numerical vectors.",
    "I enjoy developing software applications."
]

if __name__ == "__main__":
    test_texts = sentences

    embeddings_result = embed(test_texts)

    print("\n========== ACTIVITY 3 RESULTS ==========")
    print("Total embeddings:", len(embeddings_result))
    print("Vector dimension:", len(embeddings_result[0]))
