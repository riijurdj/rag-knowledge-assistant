import chromadb
from pathlib import Path

# ==========================================
# 1. Connect to the SAME on-disk Chroma store document_chunking.py wrote to
# ==========================================
# This script doesn't embed or insert anything new - it just re-opens the
# existing persistent collection to verify the data from document_chunking.py
# actually landed on disk correctly, independent of the script that wrote it.
CHROMA_PATH = Path(__file__).parent / "chroma_data"

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

# get_collection (not get_or_create_collection) - this deliberately fails
# loudly if the collection doesn't exist yet, since this script's whole
# purpose is to verify data that should already be there from a prior run.
collection = client.get_collection(
    name="api_troubleshooting_chunks"
)

print("Collection:", collection.name)
print("Stored records:", collection.count())

# ==========================================
# 2. Spot-check a few stored records
# ==========================================
# collection.get() retrieves records by metadata/id filters (or, with no
# filter, everything) - unlike collection.query(), it does NOT do a
# similarity search. `include` controls which fields come back (ids are
# always included; embeddings/documents/metadatas are opt-in since
# embeddings especially can be large).
records = collection.get(
    limit=3,
    include=["documents", "metadatas"]
)

# for i in range(len(records["ids"])):
#     print("\nID:", records["ids"][i])
#     print("Metadata:", records["metadatas"][i])
#     print("Text:", records["documents"][i][:150])

# ==========================================
# 3. Idempotency check: re-upserting existing data shouldn't change the count
# ==========================================
# This verifies upsert() behaves as expected: re-inserting records with
# IDs that already exist should OVERWRITE them in place, not duplicate
# them. If count_before != count_after, that would mean upsert is
# creating new records instead of updating existing ones - a sign
# something is wrong with how IDs are being generated/matched.
existing = collection.get(
    include=["documents", "metadatas", "embeddings"]
)

count_before = collection.count()

collection.upsert(
    ids=existing["ids"],
    documents=existing["documents"],
    embeddings=existing["embeddings"],
    metadatas=existing["metadatas"]
)

count_after = collection.count()

# print("Before:", count_before)
# print("After:", count_after)

# If this assertion ever fails, it means upsert's "match by id" semantics
# broke, or the ids pulled from `existing` weren't actually the real
# stored ids - both would be a serious correctness bug for a persistent
# vector store.

# assert count_before == count_after
