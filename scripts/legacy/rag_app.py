import os

import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Add GEMINI_API_KEY to your .env file.")

# Load the embedding model and existing database
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("documents")

llm = genai.Client(api_key=api_key)

question = input("Ask your question: ")

# STEP 1: Embed the question
query_vector = model.encode(
    question,
    normalize_embeddings=True
).tolist()

# STEP 2: Retrieve relevant passages
results = collection.query(
    query_embeddings=[query_vector],
    n_results=min(2, collection.count())
)

documents = results["documents"][0]
metadata = results["metadatas"][0]

context = "\n\n".join(
    f"Source: {meta['source']}\n{doc}"
    for doc, meta in zip(documents, metadata)
)

# STEP 3: Generate an answer grounded in retrieved text
prompt = f"""
You are a helpful document assistant.

Answer using only the context below.
If the answer is not in the context, say you could
not find it in the documents.
Do not invent facts. Mention the source filename.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

response = llm.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)

print("\n--- RAG ANSWER ---")
print(response.text or "No answer returned.")

print("\n--- SOURCES RETRIEVED ---")
for meta in metadata:
    print(meta["source"], "| chunk", meta["chunk"])
