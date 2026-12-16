# SQLite Database Design

ResearchPilot AI persists research sessions locally in SQLite using Python's built-in `sqlite3` module (`database/connection.py` and `database/repository.py`). No API keys or secrets are ever stored in the database.

---

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    research_sessions ||--o{ sources : "has (CASCADE)"
    research_sessions ||--o{ findings : "has (CASCADE)"
    research_sessions ||--o| analysis_results : "has (CASCADE)"
    research_sessions ||--o| fact_check_results : "has (CASCADE)"
    research_sessions ||--o| reports : "has (CASCADE)"

    research_sessions {
        TEXT session_id PK
        TEXT research_topic
        TEXT user_requirements
        TEXT research_depth
        INTEGER max_subtopics
        INTEGER max_research_iterations
        TEXT status
        INTEGER success
        INTEGER mock_mode
        INTEGER research_iteration
        TEXT research_plan_json
        TEXT subtopics_json
        TEXT stage_history_json
        TEXT warnings_json
        TEXT errors_json
        TEXT created_at
        TEXT finished_at
        TEXT completed_at
    }

    sources {
        INTEGER id PK
        TEXT session_id FK
        TEXT source_id
        INTEGER source_order
        TEXT title
        TEXT url
        TEXT publisher
        TEXT published_date
        TEXT retrieved_info
        TEXT subtopic
    }

    findings {
        INTEGER id PK
        TEXT session_id FK
        INTEGER finding_order
        TEXT subtopic
        TEXT summary
        TEXT source_ids_json
        TEXT confidence_note
    }

    analysis_results {
        TEXT session_id PK
        TEXT themes_json
        TEXT agreements_json
        TEXT disagreements_json
        TEXT key_insights_json
        TEXT research_gaps_json
        TEXT interpretation_notes_json
    }

    fact_check_results {
        TEXT session_id PK
        TEXT claim_checks_json
        TEXT weak_or_outdated_sources_json
        INTEGER insufficient_evidence
        TEXT followup_queries_json
    }

    reports {
        TEXT session_id PK
        TEXT title
        TEXT executive_summary
        TEXT markdown_content
        TEXT cited_source_ids_json
        TEXT limitations_json
        INTEGER word_count
        INTEGER source_count
        TEXT generated_at
    }
```

---

## 2. Tables, Keys, and Constraints (`database/connection.py`)

| Table | Purpose | Keys & Uniqueness Constraints | Key Integrity Rules |
|---|---|---|---|
| `research_sessions` | Core session metadata, configuration, status, serialized plan, stage history, warnings, errors | `PRIMARY KEY (session_id)` | `CHECK` constraints enforce `research_depth`, `max_subtopics` (1–7), `max_research_iterations` (0–3), valid `status`, `success` matching `status = 'completed'`, explicit `mock_mode` (0/1), and `NOT (status = 'failed' AND completed_at IS NOT NULL)` |
| `sources` | Ordered retrieved sources preserving `S1..Sn` IDs and URLs | `PRIMARY KEY (id)`, `FOREIGN KEY (session_id) ON DELETE CASCADE`, `UNIQUE (session_id, source_id)`, `UNIQUE (session_id, source_order)`, `UNIQUE (session_id, url)` | Prevents duplicate source IDs, ordering collisions, and duplicate URLs within any single session |
| `findings` | Ordered research findings linked back to `source_ids_json` | `PRIMARY KEY (id)`, `FOREIGN KEY (session_id) ON DELETE CASCADE`, `UNIQUE (session_id, finding_order)` | Preserves extraction order and subtopic association |
| `analysis_results` | Optional synthesized themes, agreements, disagreements, insights, gaps, and interpretation notes | `PRIMARY KEY (session_id)`, `FOREIGN KEY (session_id) ON DELETE CASCADE` | 1:0..1 child row (absent on early failures) |
| `fact_check_results` | Optional claim verification verdicts, weak source flags, and follow-up queries | `PRIMARY KEY (session_id)`, `FOREIGN KEY (session_id) ON DELETE CASCADE` | `insufficient_evidence` constrained to `0` or `1`; 1:0..1 child row |
| `reports` | Final report title, executive summary, Markdown body, cited IDs, limitations, and counts | `PRIMARY KEY (session_id)`, `FOREIGN KEY (session_id) ON DELETE CASCADE` | Stores non-negative `word_count` and `source_count`; absent on failed runs without a report |

---

## 3. Indexes & Schema Versioning

- **Indexes:**
  - `idx_sessions_created_at` on `research_sessions(created_at DESC)` — supports newest-first Research History pagination.
  - `idx_sessions_status` on `research_sessions(status)` — supports status filtering.
  - `idx_sources_session_order` on `sources(session_id, source_order)` — supports ordered source reconstruction.
  - `idx_findings_session_order` on `findings(session_id, finding_order)` — supports ordered finding reconstruction.
- **Schema Versioning:**
  - Configured via SQLite's built-in `PRAGMA user_version` (`CURRENT_SCHEMA_VERSION = 1`).
  - `_initialize_on_connection()` initializes tables/indexes idempotently when `user_version == 0`, runs future step-wise `_MIGRATIONS` when upgrading, and raises `DatabaseSchemaError` if a database has `user_version > CURRENT_SCHEMA_VERSION`.
- **Connection Management:**
  - `create_connection()` resolves `DATABASE_PATH` (default `researchpilot.db`, checking `"DATABASE_PATH" not in os.environ` before calling `load_dotenv()`), creates parent directories only when missing, sets `sqlite3.Row`, and enables `PRAGMA foreign_keys = ON` on **every** connection.
  - `get_connection()` commits on context exit and executes `conn.rollback()` on any raised exception before closing.

---

## 4. Repository Operations (`database/repository.py` — `ResearchRepository`)

1. **`save_session(result, session_id, created_at, finished_at, research_input)`:**
   - Runs `_validate_session_invariants()` before opening a write transaction to verify `status`/`success` consistency, unique `source_id`/`url`, and that all `source_ids` in findings, `ClaimVerification` entries, and `final_report.cited_source_ids` reference existing `sources` in that session (`RepositoryValidationError` on violation).
   - Rejects pre-existing `session_id` values with `DuplicateSessionError` rather than overwriting or mutating saved sessions.
   - Inserts the parent `research_sessions` row, batches child rows for `sources` and `findings` with `conn.executemany(...)`, and inserts optional `analysis_results`, `fact_check_results`, and `reports` inside a single atomic `get_connection()` transaction (rolling back everything on error).
2. **`list_sessions(limit=20, offset=0)`:**
   - Returns lightweight `SessionSummary` records ordered by `rs.created_at DESC, rs.rowid DESC` using subquery counts/existence checks (`source_count`, `has_report`) without loading `markdown_content` or large JSON payloads.
3. **`get_session(session_id)`:**
   - Fetches session row plus ordered `sources` (`ORDER BY source_order ASC`), `findings` (`ORDER BY finding_order ASC`), `analysis_results`, `fact_check_results`, and `reports`, and reconstructs a full Pydantic-validated `ResearchServiceResult` usable directly by the Streamlit dashboard and `ReportService` without re-running agents. Raises `RepositoryValidationError` if stored JSON is corrupted or invalid.
4. **`delete_session(session_id)`:**
   - Executes `DELETE FROM research_sessions WHERE session_id = ?;` relying on SQLite `ON DELETE CASCADE` (enforced via `PRAGMA foreign_keys = ON`) to clean up all child rows, returning `True` if a row existed or `False` otherwise.
