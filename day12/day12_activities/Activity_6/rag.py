from pathlib import Path
import chromadb
from google import genai
from dotenv import load_dotenv
import os

from ai_project_skeleton.embedding_utils import embed

# Load environment variables
load_dotenv()

# Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ChromaDB persistent client
chroma_client = chromadb.PersistentClient(
    path=".chroma"
)

# Separate collection for RAG
collection = chroma_client.get_or_create_collection(
    name="rag_chunks",
    metadata={"hnsw:space": "cosine"}
)

# Data directory
DATA_DIR = Path("data/markdown")

def chunk_text(text, chunk_size=100, overlap=20):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

def ingest():
    all_chunks = []
    all_ids = []
    all_metadata = []

    # Read Markdown files
    for file_path in sorted(DATA_DIR.glob("*.md")):
        text = file_path.read_text(encoding="utf-8")

        # Extract section heading
        headings = [
            line.lstrip("#").strip()
            for line in text.splitlines()
            if line.startswith("#")
        ]

        section = headings[1] if len(headings) > 1 else headings[0]

        # Split document into chunks
        chunks = chunk_text(text)

        for index, chunk in enumerate(chunks):
            chunk_id = f"{file_path.stem}_chunk_{index}"

            all_chunks.append(chunk)
            all_ids.append(chunk_id)

            all_metadata.append({
                "source": file_path.name,
                "section": section,
                "chunk_id": chunk_id
            })

    print("Total chunks created:", len(all_chunks))

    # Generate embeddings
    embeddings = embed(all_chunks)

    # Store chunks in ChromaDB
    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        metadatas=all_metadata,
        embeddings=embeddings
    )

    print("Chunks stored successfully!")
    print("Total chunks in RAG collection:", collection.count())


def retrieve(query, k=3):
    # Generate embedding for the user query
    query_embedding = embed([query])[0]

    # Search for similar chunks in ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):
        retrieved_chunks.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return retrieved_chunks

def answer(query):
    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query, k=3)

    # Check whether relevant information was found
    if not retrieved_chunks:
        return "Not found in the available documents."

    # Cosine distance: lower means more similar
    best_distance = retrieved_chunks[0]["distance"]

    if best_distance > 0.65:
        return "Not found in the available documents."

    # Prepare context with chunk IDs
    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\nChunk ID: {chunk['chunk_id']}\n"
            f"Source: {chunk['metadata']['source']}\n"
            f"Content: {chunk['text']}\n"
        )

    prompt = f"""
You are a helpful assistant. Answer the question using ONLY
the provided context.

Rules:
1. Do not use outside knowledge.
2. If the answer is not available in the context, say
   "Not found in the available documents."
3. Cite the chunk IDs used in your answer.
4. Use citations in this format: [chunk_id].

Context:
{context}

Question: {query}

Answer:
"""

    # Generate answer using Gemini
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt
    )

    return response.text

if __name__ == "__main__":

    test_questions = [
        "Who won the FIFA World Cup in 2022?",
        "What is the capital of Japan?"
    ]

    print("\n========== RELEVANCE TEST ==========")

    for question in test_questions:
        print("\nQuestion:", question)

        # Retrieve relevant chunks
        results = retrieve(question, k=3)

        if results:
            best_distance = results[0]["distance"]
            best_score = 1 - best_distance

            print("Best similarity score:", round(best_score, 4))
        else:
            print("No results retrieved.")

        print("Bot answer:")
        print(answer(question))
        print("-" * 50)