"""
Gradio demo for the Business Knowledge Assistant.

A second UI on top of the SAME FastAPI backend that the Streamlit app
uses - no backend changes were needed to build it. That is the point of
keeping all logic behind the API (thin-client design): any UI is just
another HTTP client of POST /ask.

Run (with the API already running on port 8000):
    python gradio_app.py
"""

import os

import gradio as gr
import httpx

API_BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# Short connect timeout: a stopped API is reported almost immediately.
# Long read timeout: local generation on a 3B model can take several
# seconds per answer.
http_client = httpx.Client(
    base_url=API_BASE_URL,
    timeout=httpx.Timeout(120.0, connect=5.0),
)

EVIDENCE_LABELS = {
    "high": "🟢 Strong evidence",
    "medium": "🟡 Partial evidence",
    "low": "🔴 Weak evidence",
    "not_applicable": "⚪ Evidence label not available for this retrieval mode",
}


def format_sources(sources: list[dict]) -> str:
    """One line per retrieved chunk: file, chunk number, and similarity
    when the API provides it (dense retrieval only)."""
    if not sources:
        return "_No sources retrieved._"

    lines = []
    for item in sources:
        similarity = item.get("similarity")
        score = f" · similarity {similarity:.2f}" if similarity is not None else ""
        lines.append(f"- **{item['source']}** · chunk {item['chunk_index']}{score}")
    return "\n".join(lines)


def respond(message: str, history: list) -> str:
    """Gradio ChatInterface callback: send the question to the API and
    format the answer, its evidence label, and its sources.

    `history` is required by gr.ChatInterface's signature but unused:
    the backend answers each question independently (no conversation
    memory yet - see the Project Bible's known gaps).
    """
    question = (message or "").strip()
    if not question:
        return "Please type a question."

    try:
        response = http_client.post("/ask", json={"question": question})
    except httpx.ConnectError:
        return (
            "The API isn't running. Start it with "
            "`uvicorn api:app --app-dir src` and try again."
        )
    except httpx.TimeoutException:
        return "The API took too long to answer. Please try again."

    if response.status_code != 200:
        # The API returns {"error": {"type": ..., "message": ...}} for
        # handled errors (ADR-003); fall back to the raw text otherwise.
        try:
            detail = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            detail = response.text
        return f"⚠️ {detail} (HTTP {response.status_code})"

    data = response.json()
    label = EVIDENCE_LABELS.get(data.get("evidence_strength"), "")

    if data.get("refused") or data.get("evidence_strength") == "low":
        header = (
            "**I couldn't find a reliable answer in the indexed documents.** "
            "Try rephrasing, or check with HR.\n\n"
        )
    else:
        header = ""

    return (
        f"{header}{data['answer']}\n\n"
        f"{label}\n\n"
        f"**Sources**\n{format_sources(data.get('sources', []))}"
    )


demo = gr.ChatInterface(
    fn=respond,
    title="Business Knowledge Assistant",
    description=(
        "Ask questions about the indexed company policies. Answers come only "
        "from the documents, with sources. Same backend as the Streamlit app."
    ),
    examples=[
        "How many days of annual leave do full-time employees get?",
        "What is the CEO's annual salary?",
    ],
)


if __name__ == "__main__":
    demo.launch()
