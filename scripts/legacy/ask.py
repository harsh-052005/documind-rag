
import os

import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. Add it to your .env file."
    )

# Load the existing embedding model and vector database
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("documents")

llm = genai.Client(api_key=api_key)

question = input("Ask a question about your documents: ")

# 1. Embed the question
query_vector = model.encode(
    question,
    normalize_embeddings=True
).tolist()

# 2. Retrieve relevant text
results = collection.query(
    query_embeddings=[query_vector],
    n_results=min(2, collection.count())
)

documents = results["documents"][0]
metadata = results["metadatas"][0]

context = "\n\n".join(
    f"Source: {item['source']}\n{document}"
    for document, item in zip(documents, metadata)
)

# 3. Generate an answer using the retrieved context
prompt = f"""
Answer the question using only the supplied context.
If the answer is missing, say you could not find it.
Do not invent facts.

CONTEXT:
{context}

QUESTION:
{question}
"""

response = llm.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

print("\n--- RAG ANSWER ---")
print(response.text or "No answer returned.")

print("\n--- SOURCES ---")
for item in metadata:
    print(f"{item['source']} | chunk {item['chunk']}")
