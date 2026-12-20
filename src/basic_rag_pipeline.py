import logging
import os

import numpy as np
from dotenv import load_dotenv
from google import genai

# ==========================================
# 0. Set up interaction logging
# ==========================================
# Goal: keep a basic audit trail of every (query, retrieved docs, answer)
# triple, so we can later inspect what the system was asked and why it
# answered the way it did - without needing a database or dashboard yet.

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "rag_pipeline.log")

# A dedicated, non-propagating logger - not logging.basicConfig() - so only
# our own query/retrieval/answer records land in this file, instead of every
# library's internal logs (httpx request lines, SDK warnings, etc).
# `propagate = False` stops records from also bubbling up to the root
# logger (which would otherwise dump them to the console too).
logger = logging.getLogger("rag_pipeline")
logger.setLevel(logging.INFO)
logger.propagate = False
_file_handler = logging.FileHandler(LOG_FILE)
_file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(_file_handler)

# ==========================================
# 1. Initialize Gemini client
# ==========================================
# Fail fast: if the key is missing, crash immediately with a clear message
# instead of letting a confusing error surface later from inside the SDK.

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

# ==========================================
# 2. Create the document collection
# ==========================================
# This is our tiny "knowledge base" - the set of documents the RAG
# pipeline can retrieve from and ground its answers in. In a production
# system this would come from a database or document store instead of
# being hardcoded.

documents = [
    {
        "id": 1,
        "text": "The API response is slow because database queries take too long to execute."
    },
    {
        "id": 2,
        "text": "Users cannot log in because authentication requests are failing."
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
        "text": "Database query caching can reduce repeated database operations and improve response times."
    },
    {
        "id": 6,
        "text": "The deployment failed because the server configuration contains an incorrect environment variable."
    },
    {
        "id": 7,
        "text": "Network timeouts occur when the server does not respond within the configured time limit."
    },
    {
        "id": 8,
        "text": "Some users cannot access administrative features because their accounts lack the required permissions."
    },
    {
        "id": 9,
        "text": "Background jobs process uploaded files asynchronously without blocking the main application."
    },
    {
        "id": 10,
        "text": "The application performs slowly when multiple database queries run for the same information."
    }
]

# ==========================================
# 3. Generate embeddings for all documents
# ==========================================
# Embeddings turn text into vectors so we can compare *meaning*
# numerically, rather than matching keywords.

document_texts = [document["text"] for document in documents]

# One batched API call for all 10 documents, instead of 10 separate calls.
embedding_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=document_texts
)

for document, embedding in zip(
    documents,
    embedding_response.embeddings
):
    document["embedding"] = np.array(embedding.values)

# print("Documents embedded:", len(documents))
# print(
#     "Embedding dimensions:",
#     len(documents[0]["embedding"])
# )

# ==========================================
# 4. Get the user's query and embed it
# ==========================================
# The query must be embedded with the SAME model used for the documents -
# vectors from two different embedding models don't live in a comparable
# space, so similarity scores between them would be meaningless.

query = "Why does the API respond slowly?"

query_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=query
)

query_embedding = np.array(
    query_response.embeddings[0].values
)

# print("\nQuery:", query)
# print("Query embedding dimensions:", len(query_embedding))

# ==========================================
# 5. Define cosine similarity
# ==========================================
# Cosine similarity = how closely two vectors point in the same direction,
# independent of their length. 1.0 = identical direction (very similar
# meaning), 0 = unrelated, negative = opposite. This is the standard way
# to score "how relevant is this document to this query" in embedding-based
# retrieval.

def cosine_similarity(A, B):
    result_dot = np.dot(A, B)

    magnitudeA = np.linalg.norm(A)
    magnitudeB = np.linalg.norm(B)

    product = magnitudeA * magnitudeB

    if product == 0:
        return 0.0

    return result_dot / product

# ==========================================
# 6. Calculate similarity for every document
# ==========================================
# Brute-force linear scan: compare the query vector against every document
# vector one by one. This is fine at 10 documents; it's exactly the
# bottleneck a vector database like Chroma solves at scale via indexing.

print("\n===== ALL DOCUMENT SIMILARITY SCORES =====")

for document in documents:
    similarity = cosine_similarity(
        query_embedding,
        document["embedding"]
    )

    document["similarity"] = similarity

    # print(f"\nDocument ID: {document['id']}")
    # print(f"Similarity: {similarity:.4f}")
    # print(f"Text: {document['text']}")

# ==========================================
# 7. Rank documents and retrieve top 3
# ==========================================
# This is the "R" (Retrieval) in RAG: pick only the most relevant
# documents to hand to the model as context, instead of dumping the whole
# knowledge base into the prompt (which wouldn't scale and would dilute
# relevance).

ranked_documents = sorted(
    documents,
    key=lambda document: document["similarity"],
    reverse=True  # highest similarity first
)

top_k = 3
retrieved_documents = ranked_documents[:top_k]

print("\n===== TOP 3 RETRIEVED DOCUMENTS =====")

# Build a single text block from the retrieved documents - this becomes
# the grounding "context" the model is instructed to answer from.
context = "\n".join(
    f"Document {document['id']}: {document['text']}"
    for document in retrieved_documents
)

# The system instruction is what makes this RAG instead of plain
# generation: it explicitly tells the model to answer ONLY from the
# provided context, and to admit when the context is insufficient, rather
# than inventing an answer from its own general knowledge.
system_instruction = """
You are a technical assistant.
Answer the user's question using the provided context.
Do not invent facts that are not supported by the context.
If the context does not contain enough information to answer,
clearly state that the available information is insufficient.
"""

prompt = f"""
Context:
{context}

User Question:
{query}
"""

response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents=prompt,
    config={
        "system_instruction": system_instruction,
        "temperature": 0.2  # low temperature = more deterministic, less creative/random output
    }
)

print("\n===== GENERATED ANSWER =====")
print(response.text)

# ==========================================
# 8. Log the interaction
# ==========================================
# Acceptance criterion for this logging task: someone should be able to
# open the log file and answer "what was asked, what was retrieved, and
# what did the model say" without re-running the code.

retrieved_ids = [document["id"] for document in retrieved_documents]

logger.info("User query: %s", query)
logger.info("Retrieved document IDs: %s", retrieved_ids)
logger.info("Generated answer: %s", response.text)
