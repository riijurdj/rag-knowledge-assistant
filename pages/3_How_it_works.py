import streamlit as st


st.set_page_config(
    page_title="How It Works | Business Knowledge Assistant",
    page_icon="⚙️",
    layout="wide",
)


st.title("⚙️ How the assistant works")

st.write(
    "This application uses retrieval-augmented generation (RAG) "
    "to answer questions using selected documents."
)


# ============================================================
# Architecture
# ============================================================

st.header("The seven stages")

st.markdown(
    """
    **1. Document upload**

    Upload a supported PDF, TXT, or Markdown file through the Documents page.

    **2. Text extraction**

    The backend extracts readable text from the uploaded document.

    **3. Chunking and indexing**

    The text is split into smaller chunks, converted into vector
    embeddings, and stored in the document collection.

    **4. Question submission**

    Ask a question and choose which indexed documents the assistant
    is allowed to search.

    **5. Retrieval**

    The backend retrieves relevant chunks from the selected documents.

    **6. Answer generation**

    The language model receives the question and retrieved context
    to generate an answer.

    **7. Evidence display**

    The application displays the answer, retrieval evidence, source
    details, and an evidence-strength indicator.
    """
)


st.divider()


# ============================================================
# Evidence strength
# ============================================================

st.header("Understanding evidence strength")

st.write(
    "The application classifies retrieval evidence using the best "
    "retrieval similarity score and the current configured thresholds."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.success("🟢 Strong")
    st.write("Similarity ≥ 0.80")

with col2:
    st.warning("🟡 Partial")
    st.write("Similarity ≥ 0.65 and < 0.80")

with col3:
    st.error("🔴 Weak")
    st.write("Similarity < 0.65, or no retrieved distances")


st.info(
    """
    **Important limitation**

    Evidence strength is a retrieval-similarity indicator, not a
    calibrated probability that an answer is correct.

    A question may retrieve a similar-looking passage that does not
    actually answer it. Conversely, a useful passage may receive a
    lower similarity score.

    The current thresholds are provisional and should be reassessed
    against a larger, representative evaluation dataset.
    """
)


# ============================================================
# Refusals and limitations
# ============================================================

st.header("When the assistant doesn't know")

st.write(
    "The assistant may refuse when the available context does not "
    "support an answer. The application also displays an 'I don't know' "
    "card when the API identifies a refusal or classifies evidence "
    "strength as low."
)

st.write(
    "Refusal detection currently uses a list of phrases. It is a "
    "basic diagnostic check, not a semantic guarantee that the answer "
    "is correct or that every unsupported question will be refused."
)


# ============================================================
# Responsible use
# ============================================================

st.header("When to double-check with HR")

st.warning(
    """
    Always verify important decisions with the appropriate HR team
    or authoritative policy source, particularly when an answer
    involves:

    - Salary, compensation, or financial entitlements.
    - Legal obligations or potential legal consequences.
    - Termination, disciplinary action, or employment status.
    - Ambiguous policy language or exceptions.

    Use the retrieved source passages to help verify the answer.
    Do not treat the model's response or evidence badge as a substitute
    for authoritative confirmation.
    """
)


st.caption(
    "This application is a document-grounded assistant. Its answers "
    "depend on the quality, completeness, and relevance of the indexed "
    "documents and retrieved context."
)