import io

from pypdf import PdfReader

# ============================================================
# Text extraction
# ============================================================
# One small function per supported file type. Each takes the raw
# uploaded bytes and returns plain text, or raises if the file is
# corrupt/unreadable so the caller can report a clear error instead
# of crashing. Moved out of app.py (ADR-002) so non-UI callers, such
# as src/run_acceptance.py, can extract PDFs/MD/TXT without importing
# the Streamlit page itself.

def extract_text_from_txt(file_bytes):
    return file_bytes.decode("utf-8", errors="replace")


def extract_text_from_md(file_bytes):
    # Markdown is still just text for retrieval purposes -- we don't
    # need to strip formatting syntax for this stage of the project.
    return file_bytes.decode("utf-8", errors="replace")


def extract_text_from_pdf(file_bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    page_texts = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(page_texts)


# Maps a file extension to the function that knows how to read it.
EXTRACTORS = {
    "txt": extract_text_from_txt,
    "md": extract_text_from_md,
    "pdf": extract_text_from_pdf,
}

class UnsupportedFileTypeError(ValueError):
    pass


def get_file_extension(filename):
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[-1].lower()


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Look up the right extractor by filename extension and return the
    extracted text. Raises ValueError (not a silent empty string) for
    an unsupported extension, so callers can report it the same way
    they'd report any other invalid input."""
    extension = get_file_extension(filename)
    extractor = EXTRACTORS.get(extension)
    if extractor is None:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '.{extension or 'unknown'}' for '{filename}'."
        )
    return extractor(file_bytes)
