import json
import sys
import sqlite3
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rag_pipeline_e2e import chroma_client, APP_LOG_FILE  # noqa: E402
import sync_pipeline  # noqa: E402
from sync_pipeline import (  # noqa: E402
    SqlConnector, FolderConnector, run_sync, init_source_db, _load_state,
)

# ============================================================
# PURPOSE
# ============================================================
# Exercises the REAL run_sync() against a REAL (throwaway) Chroma
# collection and the REAL ingest_document(), with temporary SQLite
# databases, a temporary folder, and a temporary state file - never
# touching data/source_systems.db, data/sync_state.json, or any
# production collection. Each check is independent-ish but shares
# state deliberately (this is an incremental pipeline - testing it
# step by step across runs is the point), matching the style of
# check_ingestion_idempotency.py.


def count_embedding_log_lines() -> int:
    if not APP_LOG_FILE.exists():
        return 0
    return sum(
        1 for line in APP_LOG_FILE.read_text(encoding="utf-8").splitlines()
        if "Embedding" in line and "chunks" in line
    )


def stored_sources(collection) -> set:
    return {m["source"] for m in collection.get(include=["metadatas"])["metadatas"]}


def check(label: str, condition: bool) -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    return condition


def main():
    results = []
    tmp_dir = tempfile.TemporaryDirectory()
    tmp_path = Path(tmp_dir.name)

    db_path = tmp_path / "source_systems_test.db"
    folder_path = tmp_path / "folder_source"
    folder_path.mkdir()
    state_path = tmp_path / "sync_state_test.json"

    test_collection = chroma_client.get_or_create_collection("test_sync_pipeline_tmp")

    try:
        # ------------------------------------------------------------
        # Setup: seed the SQL source and the folder source
        # ------------------------------------------------------------
        init_source_db(db_path)
        conn = sqlite3.connect(db_path)
        conn.executemany(
            """
            INSERT INTO policies (id, title, body, department, visibility, updated_at, is_deleted)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            [
                (1, "Leave Policy", "Full-time employees accrue 18 days of annual leave.", "HR", "all-employees", "2026-01-01T00:00:00"),
                (2, "Expense Policy", "Submit receipts within 30 days.", "Finance", "all-employees", "2026-01-02T00:00:00"),
                (3, "Salary Bands", "Internal compensation bands by level.", "HR", "hr-only", "2026-01-03T00:00:00"),
            ],
        )
        conn.commit()
        conn.close()

        (folder_path / "onboarding.md").write_text("New hires complete orientation in week one.")
        sub_dir = folder_path / "it"
        sub_dir.mkdir()
        (sub_dir / "vpn_setup.md").write_text("Install the VPN client and request access from IT.")

        sql_connector = SqlConnector(db_path)
        folder_connector = FolderConnector(folder_path)

        # ------------------------------------------------------------
        # Test 1: initial synchronization
        # ------------------------------------------------------------
        print("=== Test 1: initial synchronization ===")
        sql_result = run_sync(sql_connector, state_path, test_collection)
        folder_result = run_sync(folder_connector, state_path, test_collection)
        print("  sql counters:", sql_result["counters"])
        print("  folder counters:", folder_result["counters"])

        results.append(check(
            "3 SQL rows + 2 folder files = 5 ingested total",
            sql_result["counters"]["ingested"] == 3
            and folder_result["counters"]["ingested"] == 2,
        ))
        results.append(check(
            "no failures on initial sync",
            sql_result["counters"]["failed"] == 0 and folder_result["counters"]["failed"] == 0,
        ))
        all_sources = stored_sources(test_collection)
        results.append(check(
            "exactly 5 distinct sources stored, no duplicates",
            len(all_sources) == 5,
        ))
        results.append(check(
            "SQL and folder sources never collide (distinct prefixes)",
            all(s.startswith("sql:") for s in all_sources if "policies" in s)
            and all(s.startswith("folder:") for s in all_sources if s not in
                     {s2 for s2 in all_sources if s2.startswith("sql:")}),
        ))

        # ------------------------------------------------------------
        # Test 2: second synchronization without changes
        # ------------------------------------------------------------
        print()
        print("=== Test 2: second synchronization without changes ===")
        embeds_before = count_embedding_log_lines()
        sql_result2 = run_sync(sql_connector, state_path, test_collection)
        folder_result2 = run_sync(folder_connector, state_path, test_collection)
        embeds_after = count_embedding_log_lines()
        print("  sql counters:", sql_result2["counters"])
        print("  folder counters:", folder_result2["counters"])

        results.append(check(
            "0 new embedding calls on a no-op re-sync",
            embeds_after == embeds_before,
        ))
        results.append(check(
            "0 new documents ingested (sql and folder both report 0 ingested)",
            sql_result2["counters"]["ingested"] == 0
            and folder_result2["counters"]["ingested"] == 0,
        ))
        results.append(check(
            "all five documents still available",
            len(stored_sources(test_collection)) == 5,
        ))

        # ------------------------------------------------------------
        # Test 3: modify one SQL row
        # ------------------------------------------------------------
        print()
        print("=== Test 3: modify one SQL row (strengthened replacement verification) ===")
        # Inspected ingest_document()'s actual "replaced" path before writing
        # these checks: on a content change it deletes ALL of the source's
        # existing chunk ids (read fresh from Chroma) BEFORE upserting new
        # ones under a new doc_hash-derived id prefix. So a genuine
        # replacement should show: zero overlap between old and new chunk
        # ids, a single new doc_hash, the new text present, and the old
        # text string gone - not just "at least one chunk exists".
        old_chunks = test_collection.get(
            where={"source": "sql:policies:1"}, include=["documents", "metadatas"]
        )
        old_chunk_ids = set(old_chunks["ids"])
        old_doc_hash = old_chunks["metadatas"][0]["doc_hash"]
        OLD_BODY_FRAGMENT = "accrue 18 days"
        NEW_BODY_FRAGMENT = "accrue 20 days"

        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE policies SET body = ?, updated_at = ? WHERE id = 1",
            ("Full-time employees now accrue 20 days of annual leave.", "2026-02-01T00:00:00"),
        )
        conn.commit()
        conn.close()

        before_edit_sources = stored_sources(test_collection)
        sql_result3 = run_sync(sql_connector, state_path, test_collection)
        print("  sql counters:", sql_result3["counters"])

        results.append(check(
            "1 document replaced",
            sql_result3["counters"]["replaced"] == 1,
        ))
        results.append(check(
            "4 other documents untouched (same source set, no new ones)",
            stored_sources(test_collection) == before_edit_sources,
        ))

        new_chunks = test_collection.get(
            where={"source": "sql:policies:1"}, include=["documents", "metadatas"]
        )
        new_chunk_ids = set(new_chunks["ids"])
        new_doc_hashes = {m["doc_hash"] for m in new_chunks["metadatas"]}

        results.append(check(
            "new content is present in Chroma",
            any(NEW_BODY_FRAGMENT in doc for doc in new_chunks["documents"]),
        ))
        results.append(check(
            "previous content is absent from Chroma",
            all(OLD_BODY_FRAGMENT not in doc for doc in new_chunks["documents"]),
        ))
        results.append(check(
            "all old chunks for this source were replaced, not just added to "
            "(zero overlap between old and new chunk ids)",
            old_chunk_ids.isdisjoint(new_chunk_ids),
        ))
        results.append(check(
            "no duplicate or stale chunks: exactly one doc_hash, different from the old one",
            len(new_doc_hashes) == 1 and new_doc_hashes != {old_doc_hash},
        ))

        # ------------------------------------------------------------
        # Test 4: delete one SQL row and one folder file
        # ------------------------------------------------------------
        print()
        print("=== Test 4: delete one SQL row and one folder file ===")
        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE policies SET is_deleted = 1, updated_at = ? WHERE id = 2",
            ("2026-03-01T00:00:00",),
        )
        conn.commit()
        conn.close()
        (folder_path / "onboarding.md").unlink()

        sql_result4 = run_sync(sql_connector, state_path, test_collection)
        folder_result4 = run_sync(folder_connector, state_path, test_collection)
        print("  sql counters:", sql_result4["counters"])
        print("  folder counters:", folder_result4["counters"])

        results.append(check(
            "both deletions counted",
            sql_result4["counters"]["deleted"] == 1 and folder_result4["counters"]["deleted"] == 1,
        ))
        results.append(check(
            "deleted SQL document no longer searchable",
            test_collection.get(where={"source": "sql:policies:2"})["ids"] == [],
        ))
        results.append(check(
            "deleted folder document no longer searchable",
            test_collection.get(
                where={"source": f"folder:{folder_connector.connector_id}:onboarding.md"}
            )["ids"] == [],
        ))

        # ------------------------------------------------------------
        # Test 5: simulate a crash halfway through synchronization
        # ------------------------------------------------------------
        print()
        print("=== Test 5: simulated crash halfway through sync ===")
        conn = sqlite3.connect(db_path)
        conn.executemany(
            """
            INSERT INTO policies (id, title, body, department, visibility, updated_at, is_deleted)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            [
                (4, "Travel Policy", "Book travel through the approved portal.", "Finance", "all-employees", "2026-04-01T00:00:00"),
                (5, "WFH Policy", "Work from home up to two days a week.", "HR", "all-employees", "2026-04-02T00:00:00"),
            ],
        )
        conn.commit()
        conn.close()

        state_before_crash = _load_state(state_path)

        real_ingest_document = sync_pipeline.ingest_document
        call_count = {"n": 0}

        def flaky_ingest_document(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise RuntimeError("simulated crash mid-batch")
            return real_ingest_document(*args, **kwargs)

        sync_pipeline.ingest_document = flaky_ingest_document
        try:
            crash_result = run_sync(sql_connector, state_path, test_collection)
        finally:
            sync_pipeline.ingest_document = real_ingest_document

        print("  crash-run counters:", crash_result["counters"])
        results.append(check(
            "exactly one success and one failure recorded during the crash run",
            crash_result["counters"]["ingested"] == 1 and crash_result["counters"]["failed"] == 1,
        ))
        results.append(check(
            "cursor NOT advanced after the crash (state unchanged)",
            _load_state(state_path) == state_before_crash,
        ))

        recovery_result = run_sync(sql_connector, state_path, test_collection)
        print("  recovery-run counters:", recovery_result["counters"])
        results.append(check(
            "recovery run completes with no failures",
            recovery_result["counters"]["failed"] == 0,
        ))
        results.append(check(
            "recovery run does not duplicate the already-ingested document",
            recovery_result["counters"]["unchanged"] == 1 and recovery_result["counters"]["ingested"] == 1,
        ))
        results.append(check(
            "both id=4 and id=5 are now searchable, no documents permanently skipped",
            test_collection.get(where={"source": "sql:policies:4"})["ids"] != []
            and test_collection.get(where={"source": "sql:policies:5"})["ids"] != [],
        ))
        results.append(check(
            "cursor advanced only after the successful recovery run",
            _load_state(state_path) != state_before_crash,
        ))

        # ------------------------------------------------------------
        # Test 6: source isolation
        # ------------------------------------------------------------
        print()
        print("=== Test 6: source isolation ===")
        broken_connector = SqlConnector(tmp_path / "does_not_exist.db", table="broken_table")
        state_before_failure = _load_state(state_path)

        broken_result = run_sync(broken_connector, state_path, test_collection)
        print("  broken-connector counters:", broken_result["counters"])
        print("  broken-connector errors:", broken_result["errors"])

        results.append(check(
            "failure is reported in the result",
            broken_result["counters"]["failed"] == 1 and len(broken_result["errors"]) == 1,
        ))
        results.append(check(
            "failed source's state is not advanced (no new key written)",
            broken_connector.source_key not in _load_state(state_path)
            and _load_state(state_path) == state_before_failure,
        ))

        other_source_result = run_sync(folder_connector, state_path, test_collection)
        print("  unaffected folder connector counters:", other_source_result["counters"])
        results.append(check(
            "a different, working source still syncs normally after another one failed",
            other_source_result["counters"]["failed"] == 0,
        ))

        # ------------------------------------------------------------
        # Test 7: folder unavailable must not look like "folder is empty"
        # ------------------------------------------------------------
        print()
        print("=== Test 7: folder renamed/removed must fail, not mass-delete ===")
        folder_path_2 = tmp_path / "folder_source_2"
        folder_path_2.mkdir()
        (folder_path_2 / "handbook.md").write_text("The employee handbook lives here.")
        folder_connector_2 = FolderConnector(folder_path_2)

        setup_result = run_sync(folder_connector_2, state_path, test_collection)
        results.append(check(
            "setup: the folder's one file ingests normally",
            setup_result["counters"]["ingested"] == 1,
        ))
        state_before_removal = _load_state(state_path)

        renamed_path = tmp_path / "folder_source_2_renamed"
        folder_path_2.rename(renamed_path)  # simulates the folder disappearing

        removal_result = run_sync(folder_connector_2, state_path, test_collection)
        print("  result after the folder vanished:", removal_result["counters"], removal_result["errors"])

        results.append(check(
            "a subsequent sync reports failure (not an empty, successful page)",
            removal_result["counters"]["failed"] == 1,
        ))
        results.append(check(
            "the error is the expected FileNotFoundError, not something unrelated",
            "FileNotFoundError" in removal_result["errors"][0]
            or "Folder not found" in removal_result["errors"][0],
        ))
        results.append(check(
            "the previously indexed document was NOT deleted",
            test_collection.get(
                where={"source": f"folder:{folder_connector_2.connector_id}:handbook.md"}
            )["ids"] != [],
        ))
        results.append(check(
            "the stored cursor is unchanged",
            _load_state(state_path) == state_before_removal,
        ))

        folder_path_2 = renamed_path  # restore the local name for tidiness

        # ------------------------------------------------------------
        # Test 8: two SQL sources with the same table name must not collide
        # ------------------------------------------------------------
        print()
        print("=== Test 8: distinct connector_id keeps two same-table SQL sources apart ===")
        db_path_a = tmp_path / "source_a.db"
        db_path_b = tmp_path / "source_b.db"

        for db in (db_path_a, db_path_b):
            init_source_db(db)
            conn = sqlite3.connect(db)
            conn.execute(
                """
                INSERT INTO policies (id, title, body, department, visibility, updated_at, is_deleted)
                VALUES (1, ?, ?, 'HR', 'all-employees', '2026-01-01T00:00:00', 0)
                """,
                (f"Policy from {db.name}", f"Unique body text from {db.name}."),
            )
            conn.commit()
            conn.close()

        connector_a = SqlConnector(db_path_a, connector_id="source_a")
        connector_b = SqlConnector(db_path_b, connector_id="source_b")

        results.append(check(
            "the two connectors have distinct source_keys despite the same table name",
            connector_a.source_key != connector_b.source_key,
        ))

        result_a = run_sync(connector_a, state_path, test_collection)
        result_b = run_sync(connector_b, state_path, test_collection)
        print("  source_a counters:", result_a["counters"])
        print("  source_b counters:", result_b["counters"])

        state_now = _load_state(state_path)
        # Both rows happen to share the same (updated_at, id), so the two
        # cursor VALUES are legitimately identical strings - isolation only
        # requires distinct KEYS (no collision), not distinct values.
        results.append(check(
            "both sources maintain independent state entries (distinct keys)",
            connector_a.source_key in state_now
            and connector_b.source_key in state_now
            and connector_a.source_key != connector_b.source_key,
        ))
        results.append(check(
            "both row-1 documents are stored under distinct, non-colliding Chroma source IDs",
            test_collection.get(where={"source": "sql:source_a:1"})["ids"] != []
            and test_collection.get(where={"source": "sql:source_b:1"})["ids"] != []
            and test_collection.get(where={"source": "sql:source_a:1"})["ids"]
            != test_collection.get(where={"source": "sql:source_b:1"})["ids"],
        ))

        # ------------------------------------------------------------
        # Test 9: watermark assumptions
        # ------------------------------------------------------------
        print()
        print("=== Test 9: watermark assumptions (ties, forward updates, backdating) ===")
        db_path_c = tmp_path / "source_c.db"
        init_source_db(db_path_c)
        conn = sqlite3.connect(db_path_c)
        conn.executemany(
            """
            INSERT INTO policies (id, title, body, department, visibility, updated_at, is_deleted)
            VALUES (?, ?, ?, 'HR', 'all-employees', ?, 0)
            """,
            [
                (1, "Tie A", "First of two rows sharing one timestamp.", "2026-05-01T00:00:00"),
                (2, "Tie B", "Second of two rows sharing the same timestamp.", "2026-05-01T00:00:00"),
            ],
        )
        conn.commit()
        conn.close()

        connector_c = SqlConnector(db_path_c, connector_id="source_c")
        page = connector_c.fetch_changes(None)
        results.append(check(
            "both rows sharing the same updated_at are returned together",
            {doc.source_id for doc in page.documents} == {"sql:source_c:1", "sql:source_c:2"},
        ))
        results.append(check(
            "the watermark advances to the higher id among the tied rows",
            page.next_cursor == "2026-05-01T00:00:00|2",
        ))

        # Forward update: a later updated_at IS detected.
        conn = sqlite3.connect(db_path_c)
        conn.execute(
            "UPDATE policies SET body = ?, updated_at = ? WHERE id = 1",
            ("Updated with a later timestamp.", "2026-05-02T00:00:00"),
        )
        conn.commit()
        conn.close()
        forward_page = connector_c.fetch_changes(page.next_cursor)
        results.append(check(
            "a row updated with a LATER timestamp than the watermark is detected",
            len(forward_page.documents) == 1 and forward_page.documents[0].source_id == "sql:source_c:1",
        ))

        # Backdated update: NOT detected - this is an honest limitation,
        # not a bug being papered over. See SqlConnector's docstring.
        conn = sqlite3.connect(db_path_c)
        conn.execute(
            "UPDATE policies SET body = ?, updated_at = ? WHERE id = 2",
            ("Backdated edit - should NOT be picked up.", "2026-05-01T00:00:00"),
        )
        conn.commit()
        conn.close()
        backdated_page = connector_c.fetch_changes(forward_page.next_cursor)
        results.append(check(
            "KNOWN LIMITATION confirmed: a backdated update (updated_at <= "
            "watermark) is silently NOT detected",
            backdated_page.documents == [] and backdated_page.deleted_ids == [],
        ))

        # ------------------------------------------------------------
        # Test 10: robustness - full hash, identifier validation, file types
        # ------------------------------------------------------------
        print()
        print("=== Test 10: robustness improvements ===")

        results.append(check(
            "folder content hashes are full SHA-256 (64 hex chars), not truncated",
            all(len(h) == 64 for h in json.loads(
                FolderConnector(folder_path_2).fetch_changes(None).next_cursor
            ).values()),
        ))

        raised = False
        try:
            SqlConnector(db_path, table="policies; DROP TABLE policies; --")
        except ValueError:
            raised = True
        results.append(check(
            "an unsafe SQL table identifier is rejected before it ever reaches a query",
            raised,
        ))

        folder_path_3 = tmp_path / "folder_source_3"
        folder_path_3.mkdir()
        (folder_path_3 / "readme.md").write_text("A supported text file.")
        (folder_path_3 / "logo.bin").write_bytes(bytes(range(256)))  # arbitrary binary content
        connector_3 = FolderConnector(folder_path_3)
        page3 = connector_3.fetch_changes(None)

        results.append(check(
            "the supported .md file is picked up",
            any(doc.source_id == f"folder:{connector_3.connector_id}:readme.md" for doc in page3.documents),
        ))
        results.append(check(
            "the unsupported .bin file is never returned as a document",
            all(doc.source_id != f"folder:{connector_3.connector_id}:logo.bin" for doc in page3.documents),
        ))
        results.append(check(
            "the unsupported .bin file is not tracked at all (absent from the cursor state)",
            "logo.bin" not in json.loads(page3.next_cursor),
        ))

        # ------------------------------------------------------------
        # Test 11: folder connector_id collision fix
        # ------------------------------------------------------------
        print()
        print("=== Test 11: two folders with the same filename, distinct connector_id ===")
        folder_hr = tmp_path / "sharepoint_hr"
        folder_it = tmp_path / "sharepoint_it"
        folder_hr.mkdir()
        folder_it.mkdir()
        (folder_hr / "handbook.md").write_text("HR's version of the handbook.")
        (folder_it / "handbook.md").write_text("IT's version of the handbook.")

        connector_hr = FolderConnector(folder_hr, connector_id="sharepoint_hr")
        connector_it = FolderConnector(folder_it, connector_id="sharepoint_it")

        results.append(check(
            "distinct connector_id produces distinct source_keys",
            connector_hr.source_key != connector_it.source_key
            and connector_hr.source_key == "folder:sharepoint_hr"
            and connector_it.source_key == "folder:sharepoint_it",
        ))

        result_hr = run_sync(connector_hr, state_path, test_collection)
        result_it = run_sync(connector_it, state_path, test_collection)
        print("  sharepoint_hr counters:", result_hr["counters"])
        print("  sharepoint_it counters:", result_it["counters"])

        results.append(check(
            "both identically-named files ingest without colliding",
            result_hr["counters"]["ingested"] == 1 and result_it["counters"]["ingested"] == 1,
        ))
        hr_chunks = test_collection.get(where={"source": "folder:sharepoint_hr:handbook.md"})
        it_chunks = test_collection.get(where={"source": "folder:sharepoint_it:handbook.md"})
        results.append(check(
            "both documents remain independently searchable under distinct source IDs",
            hr_chunks["ids"] != [] and it_chunks["ids"] != []
            and set(hr_chunks["ids"]).isdisjoint(set(it_chunks["ids"])),
        ))
        results.append(check(
            "each document holds its OWN folder's content, not the other one's",
            "HR's version" in hr_chunks["documents"][0]
            and "IT's version" in it_chunks["documents"][0],
        ))
        state_after_both = _load_state(state_path)
        results.append(check(
            "state keys are distinct for the two connectors",
            connector_hr.source_key in state_after_both
            and connector_it.source_key in state_after_both,
        ))

        # ------------------------------------------------------------
        # Test 12: unknown ingestion status is treated as a failure
        # ------------------------------------------------------------
        print()
        print("=== Test 12: an unrecognized ingest_document() status ===")

        # A connector with a genuinely pending (never-before-seen) document -
        # reusing an already-synced one would fetch zero changes, and the
        # mocked ingest_document below would never even get called.
        folder_finance = tmp_path / "sharepoint_finance"
        folder_finance.mkdir()
        (folder_finance / "budget.md").write_text("Finance's budget notes.")
        connector_finance = FolderConnector(folder_finance, connector_id="sharepoint_finance")

        class _FakeResult:
            status = "weird_unexpected_status"

        state_before_unknown_status = _load_state(state_path)
        real_ingest_document_2 = sync_pipeline.ingest_document
        sync_pipeline.ingest_document = lambda *a, **kw: _FakeResult()
        try:
            unknown_status_result = run_sync(connector_finance, state_path, test_collection)
        finally:
            sync_pipeline.ingest_document = real_ingest_document_2

        print("  counters:", unknown_status_result["counters"])
        print("  errors:", unknown_status_result["errors"])
        results.append(check(
            "an unexpected status is counted as a failure, not silently ignored",
            unknown_status_result["counters"]["failed"] >= 1,
        ))
        results.append(check(
            "a useful error message names the unexpected status",
            any("weird_unexpected_status" in e for e in unknown_status_result["errors"]),
        ))
        results.append(check(
            "the cursor does not advance on an unexpected status",
            _load_state(state_path) == state_before_unknown_status,
        ))

        # ------------------------------------------------------------
        # Test 13: connector_id validation (SQL and folder)
        # ------------------------------------------------------------
        print()
        print("=== Test 13: connector_id validation ===")

        # None is intentionally excluded here - it's the valid "use the
        # default" sentinel for connector_id, not a bad value.
        for bad_value in ["", "   ", 123]:
            raised_sql = False
            try:
                SqlConnector(db_path, connector_id=bad_value)
            except ValueError:
                raised_sql = True
            results.append(check(
                f"SqlConnector rejects invalid connector_id {bad_value!r}",
                raised_sql,
            ))

            raised_folder = False
            try:
                FolderConnector(folder_hr, connector_id=bad_value)
            except ValueError:
                raised_folder = True
            results.append(check(
                f"FolderConnector rejects invalid connector_id {bad_value!r}",
                raised_folder,
            ))

        results.append(check(
            "a normal, valid connector_id is still accepted (no over-restriction)",
            SqlConnector(db_path, connector_id="perfectly-fine_id.123").connector_id
            == "perfectly-fine_id.123",
        ))

        # ------------------------------------------------------------
        # Permission metadata check - verified honestly, not assumed
        # ------------------------------------------------------------
        print()
        print("=== Permission metadata reaching stored chunks (honest check) ===")
        stored_meta = test_collection.get(
            where={"source": "sql:policies:1"}, include=["metadatas"]
        )["metadatas"][0]
        print("  actual stored metadata for sql:policies:1:", stored_meta)
        results.append(check(
            "department IS stored (ingest_document reads this field)",
            stored_meta.get("department") == "HR",
        ))
        results.append(check(
            "source (= source_id) IS stored, under the existing 'source' key",
            stored_meta.get("source") == "sql:policies:1",
        ))
        results.append(check(
            "KNOWN LIMITATION confirmed: 'system' is NOT stored by the existing ingest_document()",
            "system" not in stored_meta,
        ))
        results.append(check(
            "KNOWN LIMITATION confirmed: 'visibility' is NOT stored by the existing ingest_document()",
            "visibility" not in stored_meta,
        ))

        print()
        passed = sum(results)
        print(f"{passed}/{len(results)} checks passed.")
        if passed != len(results):
            raise SystemExit(1)

    finally:
        chroma_client.delete_collection("test_sync_pipeline_tmp")
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
