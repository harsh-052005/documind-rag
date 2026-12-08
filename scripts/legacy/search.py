import chromadb
from sentence_transformers import SentenceTransformer

# Load the same embedding model used during ingestion
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to the existing database
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("documents")

# Ask a question
question = input("Ask a question about your documents: ")

# Convert the question into an embedding
query_vector = model.encode(
    question,
    normalize_embeddings=True
).tolist()

# Retrieve the two most relevant chunks
results = collection.query(
    query_embeddings=[query_vector],
    n_results=min(2, collection.count())
)

print("\n--- Retrieved Results ---")

for i, document in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][i]

    print(f"\nResult {i + 1}")
    print(f"Source: {metadata['source']}")
    print(document)
