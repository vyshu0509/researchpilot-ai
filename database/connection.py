"""SQLite connection management, schema initialization, and PRAGMA user_version handling."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from dotenv import load_dotenv

CURRENT_SCHEMA_VERSION = 1
DEFAULT_DATABASE_PATH = "researchpilot.db"


class DatabaseError(Exception):
    """Base exception for SQLite database errors."""


class DatabaseConfigurationError(DatabaseError):
    """Raised when the database path or connection configuration is invalid."""


class DatabaseSchemaError(DatabaseError):
    """Raised when the database schema version is incompatible or migration fails."""


_SCHEMA_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS research_sessions (
        session_id TEXT PRIMARY KEY,
        research_topic TEXT NOT NULL CHECK (length(trim(research_topic)) >= 3),
        user_requirements TEXT NOT NULL DEFAULT '',
        research_depth TEXT NOT NULL CHECK (research_depth IN ('Basic', 'Standard', 'Detailed')),
        max_subtopics INTEGER NOT NULL DEFAULT 4 CHECK (max_subtopics BETWEEN 1 AND 7),
        max_research_iterations INTEGER NOT NULL DEFAULT 1 CHECK (max_research_iterations BETWEEN 0 AND 3),
        status TEXT NOT NULL CHECK (
            status IN (
                'pending',
                'planning',
                'researching',
                'analyzing',
                'fact_checking',
                'writing',
                'completed',
                'failed'
            )
        ),
        success INTEGER NOT NULL CHECK (success IN (0, 1)),
        mock_mode INTEGER NOT NULL CHECK (mock_mode IN (0, 1)),
        research_iteration INTEGER NOT NULL DEFAULT 0 CHECK (research_iteration >= 0),
        -- Canonical plan is stored in research_plan_json; subtopics_json mirrors
        -- research_plan.subtopics (or stores standalone subtopics if planning stopped early).
        research_plan_json TEXT NULL,
        subtopics_json TEXT NOT NULL DEFAULT '[]',
        stage_history_json TEXT NOT NULL DEFAULT '[]',
        warnings_json TEXT NOT NULL DEFAULT '[]',
        errors_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        finished_at TEXT NULL,
        completed_at TEXT NULL,
        CHECK ((status = 'completed' AND success = 1) OR (status != 'completed' AND success = 0)),
        CHECK (NOT (status = 'failed' AND completed_at IS NOT NULL))
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sources (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES research_sessions(session_id) ON DELETE CASCADE,
        source_id TEXT NOT NULL CHECK (length(trim(source_id)) >= 2),
        source_order INTEGER NOT NULL CHECK (source_order >= 0),
        title TEXT NOT NULL,
        url TEXT NOT NULL,
        publisher TEXT NOT NULL,
        published_date TEXT NULL,
        retrieved_info TEXT NOT NULL,
        subtopic TEXT NOT NULL,
        UNIQUE (session_id, source_id),
        UNIQUE (session_id, source_order),
        UNIQUE (session_id, url)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS findings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES research_sessions(session_id) ON DELETE CASCADE,
        finding_order INTEGER NOT NULL CHECK (finding_order >= 0),
        subtopic TEXT NOT NULL,
        summary TEXT NOT NULL,
        source_ids_json TEXT NOT NULL,
        confidence_note TEXT NULL,
        UNIQUE (session_id, finding_order)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS analysis_results (
        session_id TEXT PRIMARY KEY REFERENCES research_sessions(session_id) ON DELETE CASCADE,
        themes_json TEXT NOT NULL DEFAULT '[]',
        agreements_json TEXT NOT NULL DEFAULT '[]',
        disagreements_json TEXT NOT NULL DEFAULT '[]',
        key_insights_json TEXT NOT NULL DEFAULT '[]',
        research_gaps_json TEXT NOT NULL DEFAULT '[]',
        interpretation_notes_json TEXT NOT NULL DEFAULT '[]'
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS fact_check_results (
        session_id TEXT PRIMARY KEY REFERENCES research_sessions(session_id) ON DELETE CASCADE,
        claim_checks_json TEXT NOT NULL DEFAULT '[]',
        weak_or_outdated_sources_json TEXT NOT NULL DEFAULT '[]',
        insufficient_evidence INTEGER NOT NULL DEFAULT 0 CHECK (insufficient_evidence IN (0, 1)),
        followup_queries_json TEXT NOT NULL DEFAULT '[]'
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS reports (
        session_id TEXT PRIMARY KEY REFERENCES research_sessions(session_id) ON DELETE CASCADE,
        title TEXT NOT NULL,
        executive_summary TEXT NOT NULL,
        markdown_content TEXT NOT NULL,
        cited_source_ids_json TEXT NOT NULL DEFAULT '[]',
        limitations_json TEXT NOT NULL DEFAULT '[]',
        word_count INTEGER NOT NULL DEFAULT 0 CHECK (word_count >= 0),
        source_count INTEGER NOT NULL DEFAULT 0 CHECK (source_count >= 0),
        generated_at TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON research_sessions(created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_sessions_status ON research_sessions(status);",
    "CREATE INDEX IF NOT EXISTS idx_sources_session_order ON sources(session_id, source_order);",
    "CREATE INDEX IF NOT EXISTS idx_findings_session_order ON findings(session_id, finding_order);",
)

_MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {}


def get_database_path(db_path: Path | str | None = None) -> Path:
    """Resolve the SQLite database path from argument or DATABASE_PATH env variable."""
    if db_path is not None:
        raw = str(db_path).strip()
    else:
        if "DATABASE_PATH" not in os.environ:
            load_dotenv()
        raw = os.getenv("DATABASE_PATH", DEFAULT_DATABASE_PATH).strip() or DEFAULT_DATABASE_PATH

    if not raw:
        raise DatabaseConfigurationError("DATABASE_PATH must not be empty.")
    return Path(raw)


def create_connection(
    db_path: Path | str | None = None,
    timeout: float = 10.0,
) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and PRAGMA foreign_keys enabled."""
    resolved = get_database_path(db_path)
    if str(resolved) != ":memory:" and not resolved.parent.exists():
        resolved.parent.mkdir(parents=True, exist_ok=True)

    try:
        conn = sqlite3.connect(str(resolved), timeout=timeout)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to connect to SQLite database '{resolved}': {exc}") from exc


@contextmanager
def get_connection(
    db_path: Path | str | None = None,
    timeout: float = 10.0,
) -> Iterator[sqlite3.Connection]:
    """Context-managed SQLite connection that commits on success and rolls back on error."""
    conn = create_connection(db_path=db_path, timeout=timeout)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the current SQLite PRAGMA user_version integer."""
    row = conn.execute("PRAGMA user_version;").fetchone()
    return int(row[0]) if row is not None else 0


def initialize_database(
    db_path: Path | str | None = None,
    conn: sqlite3.Connection | None = None,
) -> int:
    """Idempotently initialize or migrate the database schema and return the schema version."""
    if conn is not None:
        conn.execute("PRAGMA foreign_keys = ON;")
        return _initialize_on_connection(conn)

    with get_connection(db_path=db_path) as managed_conn:
        return _initialize_on_connection(managed_conn)


def _initialize_on_connection(conn: sqlite3.Connection) -> int:
    """Apply initial schema or pending migrations on an open connection."""
    current_version = get_schema_version(conn)

    if current_version > CURRENT_SCHEMA_VERSION:
        raise DatabaseSchemaError(
            f"Unsupported database schema version {current_version}. "
            f"This application supports up to version {CURRENT_SCHEMA_VERSION}."
        )

    if current_version == CURRENT_SCHEMA_VERSION:
        return current_version

    try:
        with conn:
            if current_version == 0:
                for stmt in _SCHEMA_V1_STATEMENTS:
                    conn.execute(stmt)
                conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")
                return CURRENT_SCHEMA_VERSION

            version = current_version
            while version < CURRENT_SCHEMA_VERSION:
                migration = _MIGRATIONS.get(version)
                if migration is None:
                    raise DatabaseSchemaError(
                        f"Missing migration step from schema version {version} to {version + 1}."
                    )
                migration(conn)
                version += 1
                conn.execute(f"PRAGMA user_version = {version};")
            return version
    except sqlite3.Error as exc:
        raise DatabaseSchemaError(f"Database schema initialization failed: {exc}") from exc
