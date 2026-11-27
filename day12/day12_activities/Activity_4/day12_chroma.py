from pathlib import Path
import chromadb

from ai_project_skeleton.embedding_utils import embed
# Create a persistent ChromaDB client
client = chromadb.PersistentClient(path=".chroma")

# Create or access a collection
collection = client.get_or_create_collection(
    name="day12_documents",
    metadata={"hnsw:space": "cosine"}
)

print("ChromaDB collection created successfully!")

# Read all Markdown files
DATA_DIR = Path("data/markdown")

documents = []
metadatas = []
ids = []

for file_path in sorted(DATA_DIR.glob("*.md")):
    content = file_path.read_text(encoding="utf-8")

    # Extract the first heading as the section
    headings = [
        line.lstrip("#").strip()
        for line in content.splitlines()
        if line.startswith("#")
    ]

    section = headings[1] if len(headings) > 1 else headings[0]

    documents.append(content)
    metadatas.append({
        "source": file_path.name,
        "section": section
    })
    ids.append(file_path.stem)

print("Markdown files loaded:", len(documents))

# Generate embeddings for all documents
document_embeddings = embed(documents)

# Store documents, embeddings, and metadata in ChromaDB
collection.upsert(
    ids=ids,
    documents=documents,
    metadatas=metadatas,
    embeddings=document_embeddings
)

print("\nDocuments stored successfully!")
print("Total documents in collection:", collection.count())

# Three similarity searches with metadata filters

queries = [
    {
        "query": "How is deep learning used in image and speech recognition?",
        "filter": {"section": "Applications"}
    },
    {
        "query": "How can vector databases find similar text?",
        "filter": {"source": "vector_database.md"}
    },
    {
        "query": "What technologies are used to build websites?",
        "filter": {"section": "Technologies"}
    }
]

# Generate embeddings for all three queries together
query_embeddings = embed([item["query"] for item in queries])

for i, item in enumerate(queries):
    results = collection.query(
        query_embeddings=[query_embeddings[i]],
        n_results=3,
        where=item["filter"]
    )

    print(f"\nQuery {i + 1}: {item['query']}")
    print("Metadata filter:", item["filter"])

    for j in range(len(results["ids"][0])):
        print(
            f"Result {j + 1}:",
            "Source:", results["metadatas"][0][j]["source"],
            "| Section:", results["metadatas"][0][j]["section"],
            "| Distance:", round(results["distances"][0][j], 4)
        )