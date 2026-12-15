"""Unit tests for SQLite database connection, schema initialization, and constraints."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from database.connection import (
    CURRENT_SCHEMA_VERSION,
    DatabaseConfigurationError,
    DatabaseSchemaError,
    get_connection,
    get_database_path,
    get_schema_version,
    initialize_database,
)


def test_fresh_database_initialization_creates_tables_indexes_and_version(
    tmp_path: Path,
) -> None:
    """Fresh database initialization should create all 6 tables, 4 indexes, and set v1."""
    db_file = tmp_path / "nested" / "researchpilot.db"
    version = initialize_database(db_file)

    assert version == CURRENT_SCHEMA_VERSION == 1
    assert db_file.exists()

    with get_connection(db_file) as conn:
        assert get_schema_version(conn) == 1
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        assert {
            "research_sessions",
            "sources",
            "findings",
            "analysis_results",
            "fact_check_results",
            "reports",
        }.issubset(tables)

        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index';"
            ).fetchall()
        }
        assert {
            "idx_sessions_created_at",
            "idx_sessions_status",
            "idx_sources_session_order",
            "idx_findings_session_order",
        }.issubset(indexes)


def test_repeated_initialization_is_idempotent_and_preserves_data(tmp_path: Path) -> None:
    """Calling initialize_database multiple times must preserve existing rows safely."""
    db_file = tmp_path / "idempotent.db"
    initialize_database(db_file)

    with get_connection(db_file) as conn:
        conn.execute(
            """
            INSERT INTO research_sessions (
                session_id, research_topic, research_depth, status, success, mock_mode, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            ("sess-1", "AI in Testing", "Standard", "completed", 1, 1, "2026-12-15T10:00:00Z"),
        )

    version_again = initialize_database(db_file)
    assert version_again == 1

    with get_connection(db_file) as conn:
        row = conn.execute(
            "SELECT research_topic FROM research_sessions WHERE session_id = ?;",
            ("sess-1",),
        ).fetchone()
        assert row is not None
        assert row["research_topic"] == "AI in Testing"


def test_foreign_keys_enabled_on_every_connection_and_cascade_deletes(
    tmp_path: Path,
) -> None:
    """PRAGMA foreign_keys must be ON and child rows must cascade-delete with parent."""
    db_file = tmp_path / "fk_test.db"
    initialize_database(db_file)

    with get_connection(db_file) as conn:
        fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1

        # Inserting orphan source without parent session must fail
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO sources (
                    session_id, source_id, source_order, title, url, publisher, retrieved_info, subtopic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                ("missing-session", "S1", 0, "Title", "https://example.org", "example.org", "Info", "Topic"),
            )

        # Insert parent + child, then delete parent to verify CASCADE
        conn.execute(
            """
            INSERT INTO research_sessions (
                session_id, research_topic, research_depth, status, success, mock_mode, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            ("sess-fk", "AI Testing", "Basic", "completed", 1, 0, "2026-12-15T10:00:00Z"),
        )
        conn.execute(
            """
            INSERT INTO sources (
                session_id, source_id, source_order, title, url, publisher, retrieved_info, subtopic
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            ("sess-fk", "S1", 0, "Title", "https://example.org", "example.org", "Info", "Topic"),
        )
        conn.execute("DELETE FROM research_sessions WHERE session_id = ?;", ("sess-fk",))
        remaining = conn.execute(
            "SELECT COUNT(*) FROM sources WHERE session_id = ?;",
            ("sess-fk",),
        ).fetchone()[0]
        assert remaining == 0


def test_schema_constraints_enforce_order_uniqueness_mock_mode_and_status_consistency(
    tmp_path: Path,
) -> None:
    """Refined constraints should reject duplicate orders, missing mock_mode, and inconsistent status."""
    db_file = tmp_path / "constraints.db"
    initialize_database(db_file)

    with get_connection(db_file) as conn:
        # mock_mode has no silent default -> omitting it fails
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO research_sessions (
                    session_id, research_topic, research_depth, status, success, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                ("s-no-mock", "AI Testing", "Standard", "failed", 0, "2026-12-15T10:00:00Z"),
            )

        # status='completed' with success=0 fails
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO research_sessions (
                    session_id, research_topic, research_depth, status, success, mock_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                ("s-bad-1", "AI Testing", "Standard", "completed", 0, 1, "2026-12-15T10:00:00Z"),
            )

        # status='failed' with completed_at IS NOT NULL fails
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO research_sessions (
                    session_id, research_topic, research_depth, status, success, mock_mode,
                    created_at, finished_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    "s-bad-2",
                    "AI Testing",
                    "Standard",
                    "failed",
                    0,
                    1,
                    "2026-12-15T10:00:00Z",
                    "2026-12-15T10:01:00Z",
                    "2026-12-15T10:01:00Z",
                ),
            )

        # Valid failed session with finished_at and completed_at=NULL succeeds
        conn.execute(
            """
            INSERT INTO research_sessions (
                session_id, research_topic, research_depth, status, success, mock_mode,
                created_at, finished_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "s-ok",
                "AI Testing",
                "Standard",
                "failed",
                0,
                0,
                "2026-12-15T10:00:00Z",
                "2026-12-15T10:01:00Z",
                None,
            ),
        )

        # Duplicate source_order fails UNIQUE(session_id, source_order)
        conn.execute(
            """
            INSERT INTO sources (
                session_id, source_id, source_order, title, url, publisher, retrieved_info, subtopic
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            ("s-ok", "S1", 0, "Src 1", "https://example.org/1", "example.org", "Info 1", "Sub"),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO sources (
                    session_id, source_id, source_order, title, url, publisher, retrieved_info, subtopic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                ("s-ok", "S2", 0, "Src 2", "https://example.org/2", "example.org", "Info 2", "Sub"),
            )

        # Duplicate finding_order fails UNIQUE(session_id, finding_order)
        conn.execute(
            """
            INSERT INTO findings (
                session_id, finding_order, subtopic, summary, source_ids_json
            ) VALUES (?, ?, ?, ?, ?);
            """,
            ("s-ok", 0, "Sub", "Summary 1", '["S1"]'),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO findings (
                    session_id, finding_order, subtopic, summary, source_ids_json
                ) VALUES (?, ?, ?, ?, ?);
                """,
                ("s-ok", 0, "Sub", "Summary 2", '["S1"]'),
            )


def test_unsupported_future_schema_version_raises_error(tmp_path: Path) -> None:
    """Opening a database with a newer PRAGMA user_version must raise DatabaseSchemaError."""
    db_file = tmp_path / "future.db"
    with get_connection(db_file) as conn:
        conn.execute("PRAGMA user_version = 99;")

    with pytest.raises(DatabaseSchemaError, match="Unsupported database schema version 99"):
        initialize_database(db_file)


def test_database_path_reads_env_and_rejects_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_database_path should read DATABASE_PATH from env and reject explicit blank strings."""
    monkeypatch.setenv("DATABASE_PATH", "custom_data/history.db")
    assert get_database_path() == Path("custom_data/history.db")

    with pytest.raises(DatabaseConfigurationError, match="must not be empty"):
        get_database_path("   ")
