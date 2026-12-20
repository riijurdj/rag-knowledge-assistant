import httpx
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="Documents | Business Knowledge Assistant",
    page_icon="📄",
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
    """Send an HTTP request and convert failures into readable errors."""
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


DEPARTMENT_OPTIONS = ["HR", "IT", "Finance", "Legal"]
DOC_TYPE_OPTIONS = ["policy", "faq", "guide"]
AUTO_OPTION = "(auto - use filename default / unknown)"


def fetch_documents() -> list[str]:
    response = api_request("GET", "/documents")
    return response.json().get("documents", [])


def fetch_documents_detailed() -> list[dict]:
    """Per-document department/doc_type/upload-time, if the backend
    provides it. Falls back to an empty list on an older backend that
    doesn't yet return "documents_detailed", so this page degrades
    gracefully rather than erroring."""
    response = api_request("GET", "/documents")
    return response.json().get("documents_detailed", [])


def upload_document(
    filename: str,
    file_bytes: bytes,
    department: str | None = None,
    doc_type: str | None = None,
) -> dict:
    response = api_request(
        "POST",
        "/documents",
        files={
            "file": (
                filename,
                file_bytes,
            )
        },
        data={
            # Omit rather than send empty strings for "(auto)" - an
            # empty string form field would otherwise travel to the
            # API as "", which is falsy and resolves the same as not
            # sending it at all, but sending nothing is clearer.
            **({"department": department} if department else {}),
            **({"doc_type": doc_type} if doc_type else {}),
        },
    )

    return response.json()


def delete_document(filename: str):
    # Quote the filename so spaces and other special characters
    # are safely represented in the URL path.
    from urllib.parse import quote

    encoded_filename = quote(filename, safe="")
    api_request(
        "DELETE",
        f"/documents/{encoded_filename}",
    )


# ============================================================
# Page header
# ============================================================

st.title("📄 Document management")

st.write(
    "Upload documents to the knowledge base, inspect indexed files, "
    "and remove documents that should no longer be searchable."
)


# ============================================================
# Upload section
# ============================================================

st.subheader("Upload documents")

uploaded_files = st.file_uploader(
    "Choose documents to index",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
    key="document_uploader",
)

st.caption(
    "Department and document type are optional. Left on \"(auto)\", the "
    "backend uses data/doc_metadata.json's prepared default for a "
    "recognized filename, or \"unknown\" otherwise."
)

metadata_col1, metadata_col2 = st.columns(2)

with metadata_col1:
    department_choice = st.selectbox(
        "Department",
        [AUTO_OPTION] + DEPARTMENT_OPTIONS,
        key="upload_department_choice",
    )

with metadata_col2:
    doc_type_choice = st.selectbox(
        "Document type",
        [AUTO_OPTION] + DOC_TYPE_OPTIONS,
        key="upload_doc_type_choice",
    )

selected_department = None if department_choice == AUTO_OPTION else department_choice
selected_doc_type = None if doc_type_choice == AUTO_OPTION else doc_type_choice

if uploaded_files:
    if st.button("Upload and index selected files", type="primary"):

        for uploaded_file in uploaded_files:
            filename = uploaded_file.name
            file_bytes = uploaded_file.getvalue()

            if not file_bytes:
                st.error(f"{filename}: the file is empty.")
                continue

            try:
                with st.spinner(f"Uploading and indexing {filename}..."):
                    result = upload_document(
                        filename,
                        file_bytes,
                        department=selected_department,
                        doc_type=selected_doc_type,
                    )

                status = result.get("status", "unknown")
                chunk_count = result.get("chunk_count", 0)

                if status in ("ingested", "replaced"):
                    st.success(
                        f"{filename}: {status}; "
                        f"{chunk_count} chunks indexed."
                    )

                elif status == "unchanged":
                    if result.get("metadata_updated"):
                        st.info(
                            f"{filename}: unchanged content; "
                            f"department/type metadata updated on "
                            f"{chunk_count} existing chunks (no re-embedding)."
                        )
                    else:
                        st.info(
                            f"{filename}: unchanged; "
                            f"{chunk_count} chunks already indexed."
                        )

                elif status == "duplicate":
                    duplicate_of = result.get("duplicate_of")
                    st.warning(
                        f"{filename}: duplicate content. "
                        f"Already indexed as {duplicate_of!r}."
                    )

                else:
                    st.info(f"{filename}: {status}.")

            except RuntimeError as error:
                st.error(f"{filename}: {error}")

        # Refresh the list after processing the selected files.
        st.rerun()


st.divider()


# ============================================================
# Indexed documents
# ============================================================

st.subheader("Indexed documents")

col1, col2 = st.columns([1, 5])

with col1:
    if st.button("🔄 Refresh list"):
        st.rerun()

try:
    documents = fetch_documents()
    documents_detailed = {
        entry["source"]: entry for entry in fetch_documents_detailed()
    }

except RuntimeError as error:
    st.error(str(error))
    st.stop()


if not documents:
    st.info(
        "No documents are currently indexed. Upload a file above "
        "to get started."
    )

else:
    st.caption(f"{len(documents)} indexed document(s)")

    for filename in documents:
        with st.container(border=True):
            document_col, action_col = st.columns([5, 1])

            with document_col:
                st.markdown(f"**📄 {filename}**")

                detail = documents_detailed.get(filename)
                if detail:
                    st.caption(
                        f"Department: {detail['department']} · "
                        f"Type: {detail['doc_type']} · "
                        f"Uploaded: {detail.get('uploaded_at') or 'unknown'} · "
                        f"{detail['chunk_count']} chunks"
                    )

            with action_col:
                confirm_key = f"confirm_delete_{filename}"

                if st.button(
                    "Delete",
                    key=f"delete_{filename}",
                    type="secondary",
                ):
                    st.session_state[confirm_key] = True

            if st.session_state.get(confirm_key, False):
                st.warning(
                    f"Delete **{filename}**? Its indexed chunks "
                    "will no longer be available for retrieval."
                )

                confirm_col, cancel_col = st.columns(2)

                with confirm_col:
                    if st.button(
                        "Confirm deletion",
                        key=f"confirm_{filename}",
                        type="primary",
                    ):
                        try:
                            delete_document(filename)

                            st.session_state.pop(
                                confirm_key,
                                None,
                            )

                            st.success(
                                f"{filename} was deleted from the index."
                            )

                            st.rerun()

                        except RuntimeError as error:
                            st.error(str(error))

                with cancel_col:
                    if st.button(
                        "Cancel",
                        key=f"cancel_{filename}",
                    ):
                        st.session_state.pop(
                            confirm_key,
                            None,
                        )

                        st.rerun()