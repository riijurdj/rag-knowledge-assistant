import os
from pathlib import Path

import chromadb
import numpy as np
from dotenv import load_dotenv
from google import genai

# ==========================================
# 1. Initialize Gemini client
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

# ==========================================
# 2. Document collection (same 10 docs as basic_rag_pipeline.py)
# ==========================================
# Note: this is a deliberately *duplicated* copy of the documents list
# from basic_rag_pipeline.py, not an import - keeping this file
# self-contained (no cross-file side effects) was chosen over DRY here.
# A few documents also carry a "category" field, added specifically to
# practice Chroma's metadata filtering (`where=...`) further down.

documents = [
    {
        "id": 1,
        "text": "The API response is slow because database queries take too long to execute.",
        "category": "performance"
    },
    {
        "id": 2,
        "text": "Users cannot log in because authentication requests are failing.",
        "category": "authentication"
    },
    {
        "id": 3,
        "text": "The application crashes when many users access it simultaneously."
    },
    {
        "id": 4,
        "text": "Users struggle to find the submit button on the registration page."
    },
    {
        "id": 5,
        "text": "Database query caching can reduce repeated database operations and improve response times.",
        "category": "performance"
    },
    {
        "id": 6,
        "text": "The deployment failed because the server configuration contains an incorrect environment variable.",
        "category": "deployment"
    },
    {
        "id": 7,
        "text": "Network timeouts occur when the server does not respond within the configured time limit."
    },
    {
        "id": 8,
        "text": "Some users cannot access administrative features because their accounts lack the required permissions.",
        "category": "authentication"
    },
    {
        "id": 9,
        "text": "Background jobs process uploaded files asynchronously without blocking the main application."
    },
    {
        "id": 10,
        "text": "The application performs slowly when multiple database queries run for the same information.",
        "category": "performance"
    }
]

# ==========================================
# 3. Generate embeddings for all documents
# ==========================================

document_texts = [document["text"] for document in documents]

embedding_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=document_texts
)

for document, embedding in zip(documents, embedding_response.embeddings):
    document["embedding"] = np.array(embedding.values)

# ==========================================
# 4. Initialize Chroma and the collection
# ==========================================
# chromadb.PersistentClient writes to disk at DB_PATH, so the collection
# survives across script runs (unlike an in-memory client, which would
# lose everything each time the script exits).
# get_or_create_collection is idempotent: it won't error if the
# "technical_documents" collection already exists from a previous run.

DB_PATH = Path(__file__).parent / "chroma_data"

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_or_create_collection(
    name="technical_documents"
)

print("Collection:", collection.name)
print("Existing document count:", collection.count())

# ==========================================
# 5. Insert the documents + embeddings into Chroma
# ==========================================
# Chroma's API is parallel-lists based: ids[i], documents[i],
# embeddings[i], and metadatas[i] must all describe the SAME document i -
# the four lists are aligned purely by index/position.

document_ids = [str(document["id"]) for document in documents]
document_embeddings = [document["embedding"].tolist() for document in documents]
# Chroma needs a metadata entry per document, aligned with ids. Chroma
# rejects an empty dict ({}) as invalid metadata, so documents with no
# "category" (ids 3, 4, 7, 9) get None instead, meaning "no metadata".
document_metadatas = [
    {"category": document["category"]} if "category" in document else None
    for document in documents
]

# upsert (not add) so re-running this script doesn't error on duplicate IDs.
# add() would raise if an id already exists; upsert() overwrites it.
collection.upsert(
    ids=document_ids,
    documents=document_texts,
    embeddings=document_embeddings,
    metadatas=document_metadatas,
)

# 6. Generate embedding for the user query

query = "Why does my API respond slowly?"

query_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=query
)

query_embedding = query_response.embeddings[0].values

print("Query embedding dimensions:", len(query_embedding))
print("Document embedding dimensions:", len(document_embeddings[0]))

# 7. Retrieve the top 3 relevant documents

# collection.query() does what our manual cosine_similarity loop did in
# basic_rag_pipeline.py / llm_client.py, but using Chroma's own indexed
# nearest-neighbor search instead of a Python for-loop - this is the part
# that scales to large document sets where brute-force comparison
# wouldn't.
# `where` restricts the search to only documents whose metadata matches
# the condition, BEFORE ranking by similarity - here, only documents
# tagged "category": "performance" are even considered, regardless of how
# semantically close other documents might be.
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"category": "performance"}
)

print("\nRetrieved distances:", results["distances"][0])

print("\nRetrieved document IDs:", results["ids"][0])

print("\nRetrieved documents:")
for document in results["documents"][0]:
    print(document)

# ==========================================
# 8. Explore metadata filtering with `where`
# ==========================================
# Goal: see concretely how `where` restricts the candidate pool, by
# comparing the same query under different filters. The query itself
# ("Why does my API respond slowly?") is naturally a performance question,
# so forcing a different category filter should visibly change the
# results rather than just reshuffle an already-similar set.

# Baseline: no filter at all, for comparison.
unfiltered = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
)
print("\n[unfiltered] ids:", unfiltered["ids"][0])

# Same query, but restricted to a different category than what the
# semantic match would naturally favor - this forces the filter's effect
# to be visible rather than coincidentally agreeing with the ranking.
filtered_authentication = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"category": "authentication"},
)
print("[where category=authentication] ids:", filtered_authentication["ids"][0])

# $in - match any of several categories.
filtered_in = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"category": {"$in": ["performance", "deployment"]}},
)
print("[where category $in [performance, deployment]] ids:", filtered_in["ids"][0])

# $ne - exclude one category. Docs with no "category" field at all
# (ids 3, 4, 7, 9) still won't match, since the field doesn't exist on them.
# This is a common gotcha: $ne means "field exists AND is not equal to
# this value" - it does NOT mean "field is missing OR different".
filtered_ne = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"category": {"$ne": "authentication"}},
)
print("[where category $ne authentication] ids:", filtered_ne["ids"][0])
