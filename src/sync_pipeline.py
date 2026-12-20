import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rag_pipeline_e2e import ingest_document, chroma_client  # noqa: E402

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass

# A table name is interpolated directly into SQL (sqlite3 has no
# placeholder syntax for identifiers, only values), so it's validated
# against this allow-list pattern before ever reaching a query string -
# never passed through unchecked, even though today's only caller
# supplies a fixed literal.
_VALID_SQL_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_connector_id(connector_id) -> str:
    """Shared by SqlConnector and FolderConnector: a connector_id is a
    free-form label used inside source_key/source_id strings, not a SQL
    identifier - so it only needs to be a real, non-blank string, not
    match any stricter syntax."""

    if not isinstance(connector_id, str) or not connector_id.strip():
        raise ValueError(
            f"connector_id must be a non-empty, non-whitespace string, got {connector_id!r}"
        )
    return connector_id

# ============================================================
# PURPOSE
# ============================================================
# Incremental sync, generic over the source: SqlConnector (a mock
# enterprise database) and FolderConnector (a mock SharePoint/Drive)
# both expose the same fetch_changes(cursor) -> ChangePage shape, so
# run_sync() never needs to know which system it's talking to - same
# idea as Day 3 Block 2's SourceConnector, applied to a real target
# (the existing ingest_document(), a real throwaway Chroma collection).
#
# IMPORTANT, VERIFIED LIMITATION (do not assume this is fixed):
# ingest_document()'s chunk metadata is a fixed dict - it only reads
# "department" and "doc_type" out of the metadata argument; it has no
# field for "system" or "visibility", and no separate "source_id" key
# (the existing "source" field IS the source_name, which this pipeline
# sets to the connector's source_id, so that part is covered under a
# different name). Concretely: calling ingest_document(..., metadata=
# {"department": ..., "system": ..., "source_id": ..., "visibility":
# ...}, ...) passes all four keys in, but only "department" (and
# "source", via source_name) actually end up stored in Chroma -
# "system" and "visibility" are silently dropped by the existing
# function. This was verified by inspection (rag_pipeline_e2e.py's
# chunk_metadatas dict literal, lines ~440-452) and confirmed in this
# module's own tests. Per the task's explicit instruction, this is
# reported rather than worked around by modifying ingest_document()
# or inventing a Chroma API it doesn't have.

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DB_PATH = DATA_DIR / "source_systems.db"
DEFAULT_STATE_PATH = DATA_DIR / "sync_state.json"


# ============================================================
# 1. Shared data structures
# ============================================================

@dataclass
class SourceDocument:
    source_id: str
    text: str
    department: str
    visibility: str
    system: str


@dataclass
class ChangePage:
    documents: list[SourceDocument]
    deleted_ids: list[str]
    next_cursor: str | None  # the new watermark to persist; None/"" means nothing changed


# ============================================================
# 2. SqlConnector - a mock enterprise database source
# ============================================================

def init_source_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create data/source_systems.db's policies table if it doesn't exist."""

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS policies (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                department TEXT NOT NULL,
                visibility TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_deleted INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.commit()

    finally:
        conn.close()


class SqlConnector:
    """
    Reads incrementally-changed rows from a SQLite table using a
    composite (updated_at, id) watermark - the cursor is just
    "<updated_at>|<id>" of the last row seen. Soft-deleted rows
    (is_deleted=1) are reported as deleted_ids, never as documents.

    source_key identifies this connector's own slot in the shared
    sync_state.json file, so its watermark never collides with another
    connector's (e.g. two SqlConnectors on different tables, or a
    FolderConnector).

    WATERMARK ASSUMPTION - read before relying on this connector:
    the composite comparison WHERE (updated_at, id) > (?, ?) only ever
    moves forward. A row's updated_at MUST strictly advance (to a
    value later than the current watermark) whenever that row changes,
    or the change will never be picked up again - there is no backdated-
    update support here. Updating a row with an updated_at EQUAL TO or
    EARLIER than the watermark already passed is silently invisible to
    the next sync; this connector does not detect or warn about that
    case, by design (it would require tracking every row ever seen,
    not just a watermark).

    connector_id identifies WHICH database this connector points at,
    independently of the table name. Two SqlConnectors on different
    databases that both happen to use a table called "policies" would
    otherwise produce identical source_key ("sql:policies") and
    identical source_id ("sql:policies:1" for each one's row 1) and
    silently collide in the shared state file and in Chroma. Passing a
    distinct connector_id for each database keeps them apart; the
    default (None -> use the table name) preserves this class's
    original single-database behavior unchanged.
    """

    system_name = "sql"

    def __init__(self, db_path: Path, table: str = "policies", connector_id: str | None = None):
        if not _VALID_SQL_IDENTIFIER.match(table):
            raise ValueError(f"Invalid SQL table identifier: {table!r}")

        self.db_path = db_path
        self.table = table
        # Preserves the original default: with no connector_id given,
        # behavior is identical to before this fix (source_key =
        # "sql:<table>"). A caller distinguishing two databases that
        # share a table name must supply a connector_id explicitly.
        # Either way, the resolved value goes through the same
        # non-empty-string check (table already passed a stricter SQL-
        # identifier check above, so this is never rejected for it).
        resolved_connector_id = connector_id if connector_id is not None else table
        self.connector_id = _validate_connector_id(resolved_connector_id)
        self.source_key = f"sql:{self.connector_id}"

    def fetch_changes(self, cursor: str | None) -> ChangePage:
        if cursor:
            last_updated_at, last_id = cursor.split("|", 1)
            last_id = int(last_id)
        else:
            last_updated_at, last_id = "", 0

        # Read-only connection for the sync query itself - this
        # connector never writes to the source system.
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row

        try:
            rows = conn.execute(
                f"""
                SELECT id, title, body, department, visibility, updated_at, is_deleted
                FROM {self.table}
                WHERE (updated_at, id) > (?, ?)
                ORDER BY updated_at, id
                """,
                (last_updated_at, last_id),
            ).fetchall()
        finally:
            conn.close()

        documents = []
        deleted_ids = []

        for row in rows:
            source_id = f"sql:{self.connector_id}:{row['id']}"

            if row["is_deleted"]:
                deleted_ids.append(source_id)
                continue

            documents.append(SourceDocument(
                source_id=source_id,
                text=f"{row['title']}\n\n{row['body']}",
                department=row["department"],
                visibility=row["visibility"],
                system="sql",
            ))

        if rows:
            last_row = rows[-1]
            next_cursor = f"{last_row['updated_at']}|{last_row['id']}"
        else:
            # Nothing changed since the last watermark - keep it as-is,
            # not None (None would mean "start from the beginning").
            next_cursor = cursor

        return ChangePage(documents=documents, deleted_ids=deleted_ids, next_cursor=next_cursor)


# ============================================================
# 3. FolderConnector - a mock SharePoint/Drive source
# ============================================================

class FolderConnector:
    """
    Reads files recursively from a local folder, detecting changes by
    content hash rather than by modification time (which a real sync
    from SharePoint/Drive can't always trust across systems).

    The cursor IS the previous run's {relative_path: hash} map, JSON-
    encoded - an opaque string from run_sync()'s point of view, the
    same role (self-contained resume state) the SQL watermark plays.

    connector_id identifies WHICH folder this connector points at,
    the same role SqlConnector.connector_id plays for a database.
    Without it, two different folders that both happen to contain a
    "handbook.md" would collide in Chroma: source_key used the full
    folder path, but source_id used only the bare relative filename -
    the two files would overwrite each other under the same source_id
    despite coming from entirely different folders. connector_id is
    now used in BOTH, so that can't happen; the relative path still
    appears inside the source_id (so files within one folder stay
    distinguishable from each other), it just doesn't double as the
    connector's own identity anymore. Default: the folder's own path,
    which preserves a working, unique identity with no extra argument
    needed, the same backward-compatible shape SqlConnector's default
    (the table name) has.

    Only files with a supported text extension are tracked at all -
    anything else (images, archives, arbitrary binaries) is skipped
    entirely, as if it weren't in the folder. This matters because a
    binary file decoded with errors="replace" doesn't fail, it just
    quietly turns into garbage replacement-character "text" that would
    otherwise get embedded and indexed as if it were real content.
    """

    system_name = "folder"

    _SUPPORTED_EXTENSIONS = {".txt", ".md"}

    def __init__(
        self,
        folder_path: Path,
        department: str = "general",
        visibility: str = "internal",
        connector_id: str | None = None,
    ):
        self.folder_path = Path(folder_path)
        # Sensible defaults (task 4.10): a folder source has no native
        # department/visibility columns the way the SQL source does.
        self.department = department
        self.visibility = visibility
        resolved_connector_id = connector_id if connector_id is not None else str(self.folder_path)
        self.connector_id = _validate_connector_id(resolved_connector_id)
        self.source_key = f"folder:{self.connector_id}"

    def fetch_changes(self, cursor: str | None) -> ChangePage:
        # An unavailable folder is NOT the same as an empty one - an
        # empty folder would make every previously-tracked file look
        # deleted, so a transient mount failure or a typo'd path could
        # wipe out every document that connector ever indexed. Fail
        # loudly instead; run_sync() already leaves the cursor
        # untouched on any exception from fetch_changes().
        if not self.folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {self.folder_path}")
        if not self.folder_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {self.folder_path}")

        previous_hashes = json.loads(cursor) if cursor else {}
        current_hashes = {}
        documents = []

        for file_path in sorted(self.folder_path.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in self._SUPPORTED_EXTENSIONS:
                continue

            relative_path = str(file_path.relative_to(self.folder_path))
            content = file_path.read_bytes()
            content_hash = hashlib.sha256(content).hexdigest()  # full digest, not truncated
            current_hashes[relative_path] = content_hash

            if previous_hashes.get(relative_path) != content_hash:
                documents.append(SourceDocument(
                    source_id=f"folder:{self.connector_id}:{relative_path}",
                    text=content.decode("utf-8", errors="replace"),
                    department=self.department,
                    visibility=self.visibility,
                    system="folder",
                ))
            # else: hash unchanged - no document returned (task 4.7).

        deleted_ids = [
            f"folder:{self.connector_id}:{relative_path}"
            for relative_path in previous_hashes
            if relative_path not in current_hashes
        ]

        next_cursor = json.dumps(current_hashes, sort_keys=True)

        return ChangePage(documents=documents, deleted_ids=deleted_ids, next_cursor=next_cursor)


# ============================================================
# 4. State persistence - shared file, one key per connector
# ============================================================

def _load_state(state_path: Path) -> dict:
    if not state_path.exists():
        return {}
    return json.loads(state_path.read_text())


def _save_state_atomically(state_path: Path, state: dict) -> None:
    """Write-to-temp-then-rename: a crash mid-write can never leave a
    half-written sync_state.json for the next run to choke on."""

    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, sort_keys=True))
    os.replace(tmp_path, state_path)  # atomic on POSIX


# ============================================================
# 5. run_sync() - generic over any connector with the right shape
# ============================================================

def run_sync(connector, state_path: Path, target_collection) -> dict:
    """
    One incremental sync pass for ONE connector. Depends only on
    connector.source_key and connector.fetch_changes(cursor) - no
    isinstance, no reference to SqlConnector/FolderConnector by name.

    Cursor safety: the new cursor is computed into a LOCAL variable and
    only written to disk at the very end, after every document and
    deletion in this page has been processed without raising. If
    anything raises partway through (a connector outage, a bad
    document, a simulated crash), this function returns early with
    that failure counted and recorded - the on-disk state file is
    never touched, so the OLD cursor is what the next run resumes
    from. Documents already ingested before the failure are not lost
    or duplicated on that next run: ingest_document() is itself
    idempotent (identical content -> "unchanged", not a second write),
    so re-processing the same page again is always safe.
    """

    counters = {"ingested": 0, "unchanged": 0, "replaced": 0, "deleted": 0, "failed": 0}
    errors: list[str] = []

    state = _load_state(state_path)
    cursor = state.get(connector.source_key)

    try:
        page = connector.fetch_changes(cursor)
    except Exception as error:
        # The whole source is unreachable/broken. Report it; this
        # source's state is left exactly as it was (source isolation -
        # a separate run_sync() call for a different connector is
        # completely unaffected, since each call only reads/writes its
        # own key in the shared state file).
        counters["failed"] += 1
        errors.append(f"{connector.source_key}: fetch_changes failed - {error}")
        return {"counters": counters, "errors": errors}

    any_failure = False

    for doc in page.documents:
        try:
            result = ingest_document(
                doc.text,
                doc.source_id,
                metadata={
                    "department": doc.department,
                    "system": doc.system,
                    "source_id": doc.source_id,
                    "visibility": doc.visibility,
                },
                target_collection=target_collection,
            )

            if result.status in ("ingested",):
                counters["ingested"] += 1
            elif result.status == "replaced":
                counters["replaced"] += 1
            elif result.status in ("unchanged", "duplicate"):
                # "duplicate" (identical content under a different
                # source) also causes zero new embeddings, so it's
                # counted the same way as "unchanged" for this
                # pipeline's purposes.
                counters["unchanged"] += 1
            else:
                # An ingest_document() status this pipeline doesn't
                # recognize is treated as a failure, not silently
                # ignored - the alternative (falling through with no
                # counter incremented at all) would hide a real problem
                # instead of reporting it, and could let the cursor
                # advance past a document whose outcome was never
                # actually verified.
                counters["failed"] += 1
                errors.append(
                    f"{doc.source_id}: unexpected ingest status {result.status!r}"
                )
                any_failure = True

        except Exception as error:
            counters["failed"] += 1
            errors.append(f"{doc.source_id}: ingest failed - {error}")
            any_failure = True

    for deleted_id in page.deleted_ids:
        try:
            target_collection.delete(where={"source": deleted_id})
            counters["deleted"] += 1

        except Exception as error:
            counters["failed"] += 1
            errors.append(f"{deleted_id}: delete failed - {error}")
            any_failure = True

    if any_failure:
        # At least one write in this page didn't succeed - the cursor
        # must NOT advance, or the failed item (and anything after it
        # in a real paginated source) would never be retried.
        return {"counters": counters, "errors": errors}

    # Everything in this page succeeded - NOW it's safe to persist the
    # new watermark, and only now.
    state[connector.source_key] = page.next_cursor
    _save_state_atomically(state_path, state)

    return {"counters": counters, "errors": errors}


# ============================================================
# 6. Production setup (not used by the test suite below, which uses
#    its own isolated temp paths - this just creates the real files
#    the task asked for)
# ============================================================

def _seed_real_source_db() -> None:
    init_source_db(DEFAULT_DB_PATH)
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    try:
        existing = conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0]
        if existing == 0:
            conn.executemany(
                """
                INSERT INTO policies (id, title, body, department, visibility, updated_at, is_deleted)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                [
                    (1, "Leave Policy", "Full-time employees accrue 18 days of annual leave per year.", "HR", "all-employees", "2026-01-01T00:00:00"),
                    (2, "Expense Policy", "Submit receipts within 30 days of purchase.", "Finance", "all-employees", "2026-01-02T00:00:00"),
                    (3, "Salary Bands", "Internal compensation bands by level.", "HR", "hr-only", "2026-01-03T00:00:00"),
                ],
            )
            conn.commit()
    finally:
        conn.close()
