from pathlib import Path
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

# ==========================================
# 1. Configure the text splitter
# ==========================================
# Why chunk at all: embedding models and LLM context windows work best on
# bounded-size pieces of text. A single long document embedded as one
# vector loses granularity (you can't tell WHICH part of it matched a
# query); splitting into smaller chunks lets retrieval point at the
# specific passage that's actually relevant.
#
# RecursiveCharacterTextSplitter tries to split on the FIRST separator in
# the list that successfully breaks the text into pieces <= chunk_size,
# falling back to the next separator (and eventually individual
# characters) if needed. The order "\n\n", "\n", ". ", " " means: prefer
# splitting on paragraph breaks first, then line breaks, then sentence
# ends, then words - this keeps chunks as semantically coherent as
# possible instead of cutting mid-sentence.
#
# chunk_overlap=50 means consecutive chunks share 50 characters at the
# boundary, so a sentence/idea that straddles a chunk boundary isn't
# totally lost from either chunk's context.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " "]
)

# ==========================================
# 2. Load the source document from disk
# ==========================================
# Reading from a real file (instead of a hardcoded triple-quoted string)
# mirrors how a real RAG pipeline ingests documents, and keeps the
# "source" metadata field (below) meaningfully tied to an actual file.
DOCUMENT_PATH = Path(__file__).parent.parent / "data" / "api_troubleshooting.txt"
document = DOCUMENT_PATH.read_text()

# ==========================================
# 3. Split the document into chunks
# ==========================================
chunks = splitter.split_text(document)

# ==========================================
# 4. Attach metadata to every chunk
# ==========================================
# Each chunk becomes its own record: the chunk text, plus metadata that
# lets us trace it back to its source and position later (e.g. for
# citing "this answer came from chunk 3 of api_troubleshooting.txt").
# - source: which file this chunk came from.
# - chunk_index: this chunk's zero-based position in the document.
# - total_chunks: how many chunks the whole document produced - read from
#   len(chunks) dynamically, so it's always correct even if chunk_size
#   or the source document changes.
chunk_records = [
    {
        "text": chunk,
        "metadata": {
            "source": "api_troubleshooting.txt",
            "chunk_index": index,
            "total_chunks": len(chunks),
        },
    }
    for index, chunk in enumerate(chunks)
]

# for i, chunk in enumerate(chunks):
#     print(f"\n--- Chunk {i + 1} ---")
#     print(f"Length: {len(chunk)} characters")
#     print(chunk)
# print(f"Total chunks: {len(chunks)}")

# print("Total chunks:", len(chunk_records))
# print("First chunk record:")
# print(chunk_records[0])

# ==========================================
# 5. Flatten chunk_records into parallel lists
# ==========================================
# Chroma's API (see step 9's collection.upsert) expects separate
# same-length lists - ids[i], documents[i], embeddings[i], metadatas[i] -
# that all describe the same chunk i, rather than a list of dicts. These
# three lists are derived from chunk_records so they can never drift out
# of sync with each other (same source, same order, same length).
chunk_texts = [record["text"] for record in chunk_records]
# IDs are generated dynamically from each record's own metadata, not
# typed by hand - "<source>_chunk_<index>" is guaranteed unique because
# chunk_index is unique per chunk (from enumerate), and prefixing with
# source means chunks from a second document later wouldn't collide.
chunk_ids = [f"{record['metadata']['source']}_chunk_{record['metadata']['chunk_index']}" for record in chunk_records]
chunk_metadatas = [record["metadata"] for record in chunk_records]

# print("chunk_texts length:", len(chunk_texts))
# print("chunk_ids length:", len(chunk_ids))
# print("chunk_metadatas length:", len(chunk_metadatas))

# print("\nFirst chunk text:", chunk_texts[0])
# print("First chunk ID:", chunk_ids[0])
# print("First chunk metadata:", chunk_metadatas[0])

# ==========================================
# 6. Initialize the Gemini client
# ==========================================
# Fail fast: if the key is missing, crash immediately with a clear message
# instead of a confusing failure deep inside the SDK later.
load_dotenv(Path(__file__).parent.parent / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

# ==========================================
# 7. Build embedding inputs and embed every chunk
# ==========================================
# types.Content/types.Part is the SDK's structured way of representing an
# input - here wrapping each plain chunk string so it can be passed as a
# batch to embed_content. role="user" mirrors the structure used for
# normal generation calls, even though embeddings don't involve a
# conversational exchange.
embedding_inputs = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text=chunk)]
    )
    for chunk in chunk_texts
]

# One batched call embeds every chunk at once, instead of one API call
# per chunk - far fewer round trips for the same result.
response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=embedding_inputs,
)

chunk_embeddings = [
    embedding.values
    for embedding in response.embeddings
]

# print("\n--- Embedding Verification ---")
# print("Number of chunks:", len(chunk_texts))
# print("Number of embeddings:", len(chunk_embeddings))

# if chunk_embeddings:
#     print("Dimensions per embedding:", len(chunk_embeddings[0]))

# assert len(chunk_texts) == len(chunk_embeddings)
# assert all(
#     len(embedding) == len(chunk_embeddings[0])
#     for embedding in chunk_embeddings
# )

# print("Embedding verification passed.")

# ==========================================
# 8. Initialize Chroma and the collection
# ==========================================
# PersistentClient writes to disk under CHROMA_PATH, so this data survives
# across script runs instead of disappearing when the script exits.
CHROMA_PATH = Path(__file__).parent / "chroma_data"

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_or_create_collection(
    name="api_troubleshooting_chunks"
)

# ==========================================
# 9. Store every chunk (text + embedding + metadata) in Chroma
# ==========================================
# upsert (not add): re-running this script with the same ids overwrites
# the existing records instead of erroring on duplicates - makes the
# script safely re-runnable.
collection.upsert(
    ids=chunk_ids,
    documents=chunk_texts,
    embeddings=chunk_embeddings,
    metadatas=chunk_metadatas
)

# print("\n--- Chroma Storage Verification ---")
# print("Collection name:", collection.name)
# print("Total stored records:", collection.count())

# assert collection.count() == len(chunk_ids)

# print("Chroma storage verification passed.")

# ==========================================
# 10. Semantic retrieval test queries
# ==========================================
# The real test of a RAG pipeline's retrieval step: given a natural-
# language question (not a keyword match), does Chroma surface the chunks
# that actually address it?
test_queries = [
    "Why is my API responding slowly?",
    "How can I investigate database connection failures?",
    "How should an application handle temporary service failures?"
]

query_inputs = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text=query)]
    )
    for query in test_queries
]

# Queries must be embedded with the SAME model used for the chunks
# (gemini-embedding-2) - vectors from different embedding models aren't
# comparable.
query_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=query_inputs
)

query_embeddings = [
    embedding.values
    for embedding in query_response.embeddings
]

print("\n--- Semantic Retrieval Tests ---")

for query, query_embedding in zip(test_queries, query_embeddings):

    # collection.query() runs Chroma's indexed nearest-neighbor search -
    # the same idea as the manual cosine_similarity loop in
    # basic_rag_pipeline.py/llm_client.py, but done by Chroma instead of a
    # Python for-loop, which is what lets this scale beyond a handful of
    # documents.
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )

    print(f"\nQuery: {query}")

    for i in range(len(results["ids"][0])):
        print(f"\nResult {i + 1}")
        print("ID:", results["ids"][0][i])
        print("Source:", results["metadatas"][0][i]["source"])
        # distance = how far apart the two vectors are; LOWER distance
        # means MORE similar (this is the inverse relationship of cosine
        # similarity, where higher means more similar - don't confuse the
        # two when reading results).
        print("Distance:", results["distances"][0][i])
        print("Text:", results["documents"][0][i])
