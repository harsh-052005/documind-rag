
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
DB_DIR = "./chroma_db"

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text, chunk_size=500, overlap=80):
    text = " ".join(text.split())
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return chunks


client = chromadb.PersistentClient(path=DB_DIR)

# Create a fresh collection for this first experiment
try:
    client.delete_collection("documents")
except Exception:
    pass

collection = client.create_collection("documents")

all_chunks = []
all_ids = []
all_metadata = []

for file_path in DOCS_DIR.glob("*.txt"):
    text = file_path.read_text(encoding="utf-8")
    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        all_ids.append(f"{file_path.stem}_{i}")
        all_metadata.append({
            "source": file_path.name,
            "chunk": i
        })

if not all_chunks:
    raise ValueError("No text files found in the docs folder.")

embeddings = model.encode(
    all_chunks,
    normalize_embeddings=True
).tolist()

collection.add(
    ids=all_ids,
    documents=all_chunks,
    embeddings=embeddings,
    metadatas=all_metadata
)

print(f"Successfully indexed {len(all_chunks)} chunks!")
print("Your RAG knowledge base is ready.")
