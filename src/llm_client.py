import logging
import os
import random
import time
import warnings
from typing import Literal, Optional, Type
import numpy as np

# Silence two kinds of noise that clutter stdout and hide real output:
# 1. warnings.filterwarnings - standard Python `warnings` (e.g. the
#    Python-3.9-EOL FutureWarning, urllib3's NotOpenSSLWarning on macOS).
# 2. logging.getLogger(...).setLevel - the google-genai SDK logs some
#    things (like "non-text parts in response") via `logging`, not
#    `warnings`, so a warnings filter alone can't catch it.
# Both must be set BEFORE `from google import genai`, since the
# FutureWarning fires at import time.
warnings.filterwarnings("ignore")
logging.getLogger("google_genai.types").setLevel(logging.ERROR)

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

load_dotenv()

# --- Scenario 1: Missing API key -----------------------------------------
# Fail fast at startup instead of waiting for the first API call to
# discover a misconfiguration. Never print/log the key itself.
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Check that .env exists next to this "
        "file and defines GEMINI_API_KEY=<your key>."
    )

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.8-flash"
MAX_RETRIES = 3
BASE_DELAY_SECONDS = 1.0

# ==========================================================================
# Embeddings: turning text into vectors
# ==========================================================================
# An embedding is a fixed-length list of floats that represents the
# *meaning* of a piece of text in vector space. Texts with similar meaning
# end up with vectors that point in similar directions, even if they don't
# share any words. This is the foundation of semantic search / RAG
# retrieval: instead of keyword matching, we compare vectors.

# Generate embeddings for five sentences

# sentences = [
#     "The API takes five seconds to respond.",
#     "The server is experiencing high latency.",
#     "The application crashes when multiple users log in.",
#     "The submit button is difficult to find.",
#     "The database query is taking too long."
# ]

# embedding_response = client.models.embed_content(
#     model="gemini-embedding-2",
#     contents=sentences
# )

# embeddings = [
#     np.array(embedding.values)
#     for embedding in embedding_response.embeddings
# ]

# print("Number of embeddings:", len(embeddings))

# for sentence, embedding in zip(sentences, embeddings):
#     print(f"{sentence}")
#     print("Dimensions:", len(embedding))


# Compare the first two sentence embeddings

# Cosine similarity measures the angle between two vectors, ignoring their
# magnitude - it answers "how similar is the direction these two vectors
# point in", which maps to "how similar is the meaning of these two texts".
# Range: -1 (opposite) to 1 (identical direction). For embeddings, values
# are typically between 0 and 1, with values closer to 1 meaning "more
# semantically similar".
def cosine_similarity(A, B):
    result_dot = np.dot(A, B)  # how much the two vectors overlap

    magnitudeA = np.linalg.norm(A)  # length ("size") of vector A
    magnitudeB = np.linalg.norm(B)  # length ("size") of vector B

    product = magnitudeA * magnitudeB

    if product == 0:
        return 0.0  # avoid division by zero for a zero-vector edge case

    return result_dot / product


pairs = [
    (0, 1),
    (0, 4),
    (0, 3)
]

# for indexA, indexB in pairs:
#     A = embeddings[indexA]
#     B = embeddings[indexB]

#     similarity = cosine_similarity(A, B)

#     print(f"\nSentence A: {sentences[indexA]}")
#     print(f"Sentence B: {sentences[indexB]}")
#     print(f"Cosine similarity: {similarity:.4f}")

# A small "knowledge base" of support-ticket-style documents. In a real RAG
# system this would be loaded from files/a database rather than hardcoded.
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

# Generate embeddings for all documents

document_texts = [document["text"] for document in documents]

# One API call embeds the whole batch at once (more efficient than one
# call per document).
embedding_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=document_texts
)

for document, embedding in zip(documents, embedding_response.embeddings):
    # np.array(...) converts the plain Python list of floats the SDK
    # returns into a numpy array, which is what cosine_similarity's
    # np.dot/np.linalg.norm calls expect.
    document["embedding"] = np.array(embedding.values)

# Get a query from the user
query = "Why is my API responding slowly?"

# Generate an embedding for the query
# The query must be embedded with the SAME model as the documents - you
# can't meaningfully compare vectors produced by two different embedding
# models (they don't share a coordinate space).
query_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=query
)

query_embedding = np.array(query_response.embeddings[0].values)

# Calculate query similarity against every document
# This is a brute-force (linear scan) similarity search: compare the query
# vector against every single document vector. Fine for 10 documents; for
# a real dataset of thousands+, this is exactly what a vector database
# (e.g. Chroma) exists to make fast via indexing.

for document in documents:
    similarity = cosine_similarity(
        query_embedding,
        document["embedding"]
    )

    document["similarity"] = similarity

    print(f"\nDocument ID: {document['id']}")
    print(f"Similarity: {similarity:.4f}")
    print(f"Text: {document['text']}")
