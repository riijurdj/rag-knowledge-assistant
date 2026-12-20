import httpx
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="Business Knowledge Assistant",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_api_client():
    """Create one reusable HTTP client for this Streamlit process."""
    return httpx.Client(
        base_url=API_BASE_URL,
        timeout=httpx.Timeout(120.0, connect=5.0),
    )


def check_api_health() -> dict:
    """Return backend health information."""
    try:
        response = get_api_client().get("/health")
        response.raise_for_status()
        return response.json()

    except httpx.HTTPError as error:
        raise RuntimeError(
            "Could not connect to the FastAPI backend. "
            "Start it with `python -m uvicorn api:app --reload --app-dir src`."
        ) from error


st.title("📚 Business Knowledge Assistant")

st.write(
    """
    Ask questions about your organization's documents and inspect the
    evidence used to generate each answer.

    Use the sidebar to ask questions, manage indexed documents, or learn
    how the system works.
    """
)

st.divider()

st.subheader("Backend status")

try:
    health = check_api_health()

    if health.get("status") == "ok":
        st.success("API connected")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Ollama",
                health.get("ollama", "Unknown").upper(),
            )

        with col2:
            st.metric(
                "Indexed chunks",
                health.get("indexed_chunks", 0),
            )

    else:
        st.warning("The API is running, but the service is degraded.")

except RuntimeError as error:
    st.error(str(error))

st.divider()

st.subheader("Getting started")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 💬 Ask")
    st.write(
        "Ask questions, inspect retrieved evidence, and review "
        "the strength of the available evidence."
    )

with col2:
    st.markdown("### 📄 Documents")
    st.write(
        "Upload supported files, review indexed documents, "
        "and remove documents you no longer need."
    )

with col3:
    st.markdown("### ⚙️ How it works")
    st.write(
        "Learn how document retrieval, answer generation, "
        "and evidence indicators work."
    )