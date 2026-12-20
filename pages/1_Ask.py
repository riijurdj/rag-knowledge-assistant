from datetime import datetime, timezone

import httpx
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"

DEPARTMENT_OPTIONS = ["HR", "IT", "Finance", "Legal"]
DOC_TYPE_OPTIONS = ["policy", "faq", "guide"]
ANY_DEPARTMENT_OPTION = "(any department)"

# Day 6 Block 3: retrieval-mode labels shown in the UI, mapped to the
# API's actual mode strings. "Dense (default)" is listed first and is
# this selectbox's default index - an evaluation-only capability,
# collapsed by default (Task: "optional ... retain dense as default").
RETRIEVAL_MODE_LABELS = {
    "Dense (default)": "dense",
    "BM25 (keyword)": "bm25",
    "Hybrid - RRF": "rrf",
    "Hybrid - alpha blend": "alpha",
}


st.set_page_config(
    page_title="Ask | Business Knowledge Assistant",
    page_icon="💬",
    layout="wide",
)


# ============================================================
# API client
# ============================================================

@st.cache_resource
def get_api_client():
    """Create one reusable HTTP client for this Streamlit process."""
    return httpx.Client(
        base_url=API_BASE_URL,
        timeout=httpx.Timeout(120.0, connect=5.0),
    )


def api_request(method: str, path: str, **kwargs):
    """Send an HTTP request and handle connection and API errors."""
    try:
        response = get_api_client().request(
            method,
            path,
            **kwargs,
        )

    except httpx.TimeoutException as error:
        raise RuntimeError(
            "The API request timed out. Please try again."
        ) from error

    except httpx.HTTPError as error:
        raise RuntimeError(
            "Could not connect to the FastAPI backend. "
            "Start it with `python -m uvicorn api:app --reload --app-dir src`."
        ) from error

    if not response.is_success:
        try:
            payload = response.json()
        except ValueError:
            payload = {}

        message = "The API request failed."

        if isinstance(payload, dict):
            error_payload = payload.get("error")

            if isinstance(error_payload, dict):
                message = error_payload.get("message", message)
            elif isinstance(payload.get("detail"), str):
                message = payload["detail"]

        raise RuntimeError(message)

    return response


def fetch_documents() -> list[str]:
    response = api_request("GET", "/documents")
    return response.json().get("documents", [])


def ask_question(
    question: str,
    sources: list[str],
    department: str | None = None,
    doc_types: list[str] | None = None,
    uploaded_after_ts: float | None = None,
    retrieval_mode: str = "dense",
    alpha: float = 0.5,
) -> dict:
    response = api_request(
        "POST",
        "/ask",
        json={
            "question": question,
            "sources": sources,
            "department": department,
            "doc_types": doc_types,
            "uploaded_after_ts": uploaded_after_ts,
            "retrieval_mode": retrieval_mode,
            "alpha": alpha,
        },
    )

    return response.json()


# ============================================================
# Session state
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# Page header
# ============================================================

st.title("💬 Ask your documents")

st.write(
    "Ask a question about your indexed documents. "
    "Review the retrieved evidence and its strength before relying "
    "on an answer."
)


# ============================================================
# Document selection
# ============================================================

try:
    available_sources = fetch_documents()

except RuntimeError as error:
    st.error(str(error))
    st.stop()


if "selected_sources" not in st.session_state:
    st.session_state.selected_sources = available_sources.copy()

else:
    # Remove files that have since been deleted from the index.
    st.session_state.selected_sources = [
        source
        for source in st.session_state.selected_sources
        if source in available_sources
    ]


selected_sources = st.multiselect(
    "Search in",
    options=available_sources,
    key="selected_sources",
    help="Choose which indexed documents the assistant may search.",
)


if not available_sources:
    st.info(
        "No indexed documents are available. Open the Documents page "
        "to upload a PDF, TXT, or Markdown file."
    )


# ============================================================
# Metadata filters (Day 6 Block 2) - additive, on top of the existing
# "Search in" source scope above. Unlike that selector, leaving these
# untouched must NOT block the query (Task 4): an empty/unset metadata
# filter here means "no restriction of this kind", not "search
# nothing". That is why department defaults to "(any department)" and
# doc_types defaults to an empty (meaning: unrestricted) multiselect,
# rather than reusing the empty-means-blocked semantics "Search in"
# uses for sources.
# ============================================================

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    department_choice = st.selectbox(
        "Department",
        [ANY_DEPARTMENT_OPTION] + DEPARTMENT_OPTIONS,
        key="department_filter",
        help="Restrict retrieval to one department's documents.",
    )
    selected_department = (
        None if department_choice == ANY_DEPARTMENT_OPTION else department_choice
    )

with filter_col2:
    selected_doc_types = st.multiselect(
        "Document type",
        DOC_TYPE_OPTIONS,
        key="doc_type_filter",
        help="Leave empty to search all document types.",
    )
    # Empty selection here means "not restricted" (None), not "restrict
    # to nothing" - the filter builder DOES support doc_types=[] for a
    # caller that wants that, but this page intentionally never sends
    # it, per Task 4's "keep the UI usable when no metadata filters are
    # selected".
    doc_types_for_request = selected_doc_types or None

with filter_col3:
    uploaded_after_date = st.date_input(
        "Uploaded on/after",
        value=None,
        key="uploaded_after_filter",
        help="Leave blank to include documents of any upload date.",
    )
    uploaded_after_ts = None
    if uploaded_after_date:
        uploaded_after_ts = datetime(
            uploaded_after_date.year,
            uploaded_after_date.month,
            uploaded_after_date.day,
            tzinfo=timezone.utc,
        ).timestamp()


# Day 6 Block 3: collapsed by default, so the page's default behavior
# for an existing user is unchanged - dense retrieval, no extra
# decision required. Experimental/evaluation-oriented, not meant to
# compete with "Search in" for visual priority.
with st.expander("⚙️ Advanced: retrieval strategy (experimental)", expanded=False):
    retrieval_mode_label = st.selectbox(
        "Retrieval mode",
        list(RETRIEVAL_MODE_LABELS.keys()),
        key="retrieval_mode_label",
        help=(
            "Dense is the default and recommended mode. BM25/Hybrid modes are "
            "from the Day 6 retrieval evaluation and have not replaced dense "
            "as the default."
        ),
    )
    selected_retrieval_mode = RETRIEVAL_MODE_LABELS[retrieval_mode_label]

    selected_alpha = 0.5
    if selected_retrieval_mode == "alpha":
        selected_alpha = st.slider(
            "Alpha (dense weight)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            key="alpha_slider",
        )


st.divider()


# ============================================================
# Evidence rendering
# ============================================================

def render_evidence_strength(strength: str):
    """Display a human-readable evidence-strength indicator."""

    indicators = {
        "high": ("🟢 Strong evidence", "success"),
        "medium": ("🟡 Partial evidence", "warning"),
        "low": ("🔴 Weak evidence", "error"),
    }

    label, style = indicators.get(
        strength,
        ("⚪ Unknown evidence strength", "info"),
    )

    if style == "success":
        st.success(label)
    elif style == "warning":
        st.warning(label)
    elif style == "error":
        st.error(label)
    else:
        st.info(label)

    st.caption(
        "Evidence strength reflects retrieval similarity, not a "
        "calibrated probability that the answer is correct."
    )


def render_sources(sources: list[dict]):
    """Show the retrieved source chunks and similarity values."""

    if not sources:
        st.info("No source chunks were returned for this answer.")
        return

    with st.expander(
        f"Sources and evidence ({len(sources)} chunks)",
        expanded=False,
    ):
        for index, source in enumerate(sources, start=1):
            st.markdown(
                f"**{index}. {source.get('source', 'Unknown source')}**"
            )

            # similarity is None for non-dense retrieval modes (Day 6
            # Block 3) - dict.get()'s default only applies when the
            # key is missing, not when its value is explicitly None,
            # so that case is handled here explicitly rather than
            # formatting None with :.3f.
            similarity = source.get("similarity")
            distance = source.get("distance", 0.0)
            score_label = (
                f"Similarity: {similarity:.3f}"
                if similarity is not None
                else f"Ranking score: {distance:.3f}"
            )
            st.caption(f"Chunk {source.get('chunk_index', '—')} · {score_label}")

            snippet = source.get("snippet", "")
            st.write(snippet)

            if index < len(sources):
                st.divider()


def render_refusal_card():
    """Explain that the selected documents did not support an answer."""

    st.info(
        """
        ### I don't know

        I couldn't find this in the selected documents. Try rephrasing,
        check that the right documents are selected in Search in,
        or contact HR.
        """
    )


# ============================================================
# Chat message rendering
# ============================================================

def render_message(message: dict):
    """Render a saved user or assistant message."""

    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            return

        st.markdown(message["content"])

        if message["role"] != "assistant":
            return

        strength = message.get("evidence_strength")

        if strength:
            render_evidence_strength(strength)

        if message.get("refused") or strength == "low":
            render_refusal_card()

        render_sources(message.get("sources", []))


# Render saved messages after every rerun.
for saved_message in st.session_state.messages:
    render_message(saved_message)


# ============================================================
# Question submission
# ============================================================

question = st.chat_input(
    "Ask a question about your selected documents...",
    disabled=not available_sources,
)

if question and question.strip():

    user_message = {
        "role": "user",
        "content": question.strip(),
    }

    st.session_state.messages.append(user_message)

    # Render the user message immediately.
    with st.chat_message("user"):
        st.markdown(user_message["content"])

    if not selected_sources:
        assistant_message = {
            "role": "assistant",
            "content": (
                "No documents are selected. Choose at least one document "
                "under 'Search in' and ask again."
            ),
            "error": True,
        }

    else:
        with st.chat_message("assistant"):
            with st.spinner(
                "Searching documents and generating an answer..."
            ):
                try:
                    result = ask_question(
                        question=question.strip(),
                        sources=selected_sources,
                        department=selected_department,
                        doc_types=doc_types_for_request,
                        uploaded_after_ts=uploaded_after_ts,
                        retrieval_mode=selected_retrieval_mode,
                        alpha=selected_alpha,
                    )

                    assistant_message = {
                        "role": "assistant",
                        "content": result["answer"],
                        "refused": result["refused"],
                        "evidence_strength": result["evidence_strength"],
                        "sources": result.get("sources", []),
                    }

                except (
                    RuntimeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as error:
                    assistant_message = {
                        "role": "assistant",
                        "content": f"Sorry, something went wrong: {error}",
                        "error": True,
                    }

            render_message(assistant_message)

    st.session_state.messages.append(assistant_message)