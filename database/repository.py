"""SQLite repository for saving, listing, reconstructing, and deleting research sessions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from agents.researcher import ResearchFinding
from database.connection import DatabaseError, get_connection, initialize_database
from graph.state import (
    AnalysisResult,
    ClaimVerification,
    FactCheckResult,
    FinalReport,
    ResearchDepth,
    ResearchInput,
    ResearchPlan,
    SubtopicPlan,
    WorkflowStatus,
)
from services.report_service import ReportService
from services.research_service import ResearchServiceResult
from tools.source_extractor import SourceMetadata

_SUBTOPIC_LIST_ADAPTER = TypeAdapter(list[SubtopicPlan])
_CLAIM_LIST_ADAPTER = TypeAdapter(list[ClaimVerification])


class RepositoryError(DatabaseError):
    """Base exception for ResearchRepository persistence and reconstruction errors."""


class RepositoryValidationError(RepositoryError):
    """Raised when session data violates citation, status, or schema invariants."""


class DuplicateSessionError(RepositoryValidationError):
    """Raised when attempting to save a session using an already-existing session_id."""


class SessionSummary(BaseModel):
    """Lightweight session summary returned by list_sessions() without report bodies."""

    session_id: str
    research_topic: str
    research_depth: ResearchDepth
    max_subtopics: int
    max_research_iterations: int
    status: WorkflowStatus
    success: bool
    mock_mode: bool
    created_at: str
    finished_at: str | None = None
    completed_at: str | None = None
    source_count: int = Field(ge=0)
    has_report: bool


class ResearchRepository:
    """Handles atomic persistence and reconstruction of research sessions in SQLite."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = db_path
        self._report_service = ReportService()
        initialize_database(self.db_path)

    def save_session(
        self,
        result: ResearchServiceResult,
        session_id: str | None = None,
        created_at: str | None = None,
        finished_at: str | None = None,
        research_input: ResearchInput | None = None,
    ) -> str:
        """Persist a ResearchServiceResult atomically across all tables and return session_id."""
        if not isinstance(result, ResearchServiceResult):
            raise RepositoryValidationError(
                f"Expected ResearchServiceResult, got {type(result).__name__}."
            )

        sid = (session_id or str(uuid.uuid4())).strip()
        if not sid:
            raise RepositoryValidationError("session_id must not be empty.")

        max_subtopics = (
            research_input.max_subtopics
            if research_input is not None
            else result.max_subtopics
        )
        max_iterations = (
            research_input.max_research_iterations
            if research_input is not None
            else result.max_research_iterations
        )

        self._validate_session_invariants(result)

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        created_ts = created_at or now_iso
        finished_ts = finished_at or (
            now_iso if result.status in {"completed", "failed"} else None
        )
        completed_ts = (
            finished_ts if (result.status == "completed" and result.success) else None
        )

        # Keep research_plan_json canonical and subtopics_json consistent with it.
        if result.research_plan is not None:
            plan_json = result.research_plan.model_dump_json()
            subtopics_to_store = result.research_plan.subtopics
        else:
            plan_json = None
            subtopics_to_store = result.subtopics
        subtopics_json = _SUBTOPIC_LIST_ADAPTER.dump_json(subtopics_to_store).decode("utf-8")

        report_word_count = 0
        if result.final_report is not None:
            plain_text = self._report_service.to_plain_text(
                result.final_report,
                sources=result.sources,
            )
            report_word_count = len(plain_text.split())

        try:
            with get_connection(self.db_path) as conn:
                existing = conn.execute(
                    "SELECT 1 FROM research_sessions WHERE session_id = ?;",
                    (sid,),
                ).fetchone()
                if existing is not None:
                    raise DuplicateSessionError(
                        f"Session '{sid}' already exists; duplicate session IDs cannot overwrite existing sessions."
                    )

                conn.execute(
                    """
                    INSERT INTO research_sessions (
                        session_id,
                        research_topic,
                        user_requirements,
                        research_depth,
                        max_subtopics,
                        max_research_iterations,
                        status,
                        success,
                        mock_mode,
                        research_iteration,
                        research_plan_json,
                        subtopics_json,
                        stage_history_json,
                        warnings_json,
                        errors_json,
                        created_at,
                        finished_at,
                        completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        sid,
                        result.research_topic,
                        result.user_requirements,
                        result.research_depth,
                        max_subtopics,
                        max_iterations,
                        result.status,
                        1 if result.success else 0,
                        1 if result.mock_mode else 0,
                        result.research_iteration,
                        plan_json,
                        subtopics_json,
                        json.dumps(result.stage_history),
                        json.dumps(result.warnings),
                        json.dumps(result.errors),
                        created_ts,
                        finished_ts,
                        completed_ts,
                    ),
                )

                if result.sources:
                    conn.executemany(
                        """
                        INSERT INTO sources (
                            session_id, source_id, source_order, title, url,
                            publisher, published_date, retrieved_info, subtopic
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        [
                            (
                                sid,
                                src.source_id,
                                order,
                                src.title,
                                src.url,
                                src.publisher,
                                src.published_date,
                                src.retrieved_info,
                                src.subtopic,
                            )
                            for order, src in enumerate(result.sources)
                        ],
                    )

                if result.findings:
                    conn.executemany(
                        """
                        INSERT INTO findings (
                            session_id, finding_order, subtopic, summary,
                            source_ids_json, confidence_note
                        ) VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        [
                            (
                                sid,
                                order,
                                finding.subtopic,
                                finding.summary,
                                json.dumps(finding.source_ids),
                                finding.confidence_note,
                            )
                            for order, finding in enumerate(result.findings)
                        ],
                    )

                if result.analysis is not None:
                    conn.execute(
                        """
                        INSERT INTO analysis_results (
                            session_id, themes_json, agreements_json, disagreements_json,
                            key_insights_json, research_gaps_json, interpretation_notes_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            sid,
                            json.dumps(result.analysis.themes),
                            json.dumps(result.analysis.agreements),
                            json.dumps(result.analysis.disagreements),
                            json.dumps(result.analysis.key_insights),
                            json.dumps(result.analysis.research_gaps),
                            json.dumps(result.analysis.interpretation_notes),
                        ),
                    )

                if result.fact_checks is not None:
                    claims_json = _CLAIM_LIST_ADAPTER.dump_json(
                        result.fact_checks.claim_checks
                    ).decode("utf-8")
                    conn.execute(
                        """
                        INSERT INTO fact_check_results (
                            session_id, claim_checks_json, weak_or_outdated_sources_json,
                            insufficient_evidence, followup_queries_json
                        ) VALUES (?, ?, ?, ?, ?);
                        """,
                        (
                            sid,
                            claims_json,
                            json.dumps(result.fact_checks.weak_or_outdated_sources),
                            1 if result.fact_checks.insufficient_evidence else 0,
                            json.dumps(result.fact_checks.followup_queries),
                        ),
                    )

                if result.final_report is not None:
                    conn.execute(
                        """
                        INSERT INTO reports (
                            session_id, title, executive_summary, markdown_content,
                            cited_source_ids_json, limitations_json,
                            word_count, source_count, generated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            sid,
                            result.final_report.title,
                            result.final_report.executive_summary,
                            result.final_report.markdown_content,
                            json.dumps(result.final_report.cited_source_ids),
                            json.dumps(result.final_report.limitations),
                            report_word_count,
                            len(result.sources),
                            completed_ts or now_iso,
                        ),
                    )

            return sid
        except DuplicateSessionError:
            raise
        except sqlite3.IntegrityError as exc:
            if "research_sessions.session_id" in str(exc):
                raise DuplicateSessionError(
                    f"Session '{sid}' already exists; duplicate session IDs cannot overwrite existing sessions."
                ) from exc
            raise RepositoryValidationError(
                f"Database constraint rejected session '{sid}': {exc}"
            ) from exc
        except sqlite3.Error as exc:
            raise RepositoryError(f"Failed to save session '{sid}': {exc}") from exc

    def list_sessions(
        self,
        limit: int = 20,
        offset: int = 0,
    ) -> list[SessionSummary]:
        """Return newest-first lightweight session summaries without loading full reports."""
        if limit < 1:
            raise RepositoryValidationError("limit must be at least 1.")
        if offset < 0:
            raise RepositoryValidationError("offset must not be negative.")

        try:
            with get_connection(self.db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT
                        rs.session_id,
                        rs.research_topic,
                        rs.research_depth,
                        rs.max_subtopics,
                        rs.max_research_iterations,
                        rs.status,
                        rs.success,
                        rs.mock_mode,
                        rs.created_at,
                        rs.finished_at,
                        rs.completed_at,
                        (SELECT COUNT(*) FROM sources s WHERE s.session_id = rs.session_id) AS source_count,
                        EXISTS(SELECT 1 FROM reports r WHERE r.session_id = rs.session_id) AS has_report
                    FROM research_sessions rs
                    ORDER BY rs.created_at DESC, rs.rowid DESC
                    LIMIT ? OFFSET ?;
                    """,
                    (limit, offset),
                ).fetchall()
        except sqlite3.Error as exc:
            raise RepositoryError(f"Failed to list sessions: {exc}") from exc

        return [
            SessionSummary(
                session_id=row["session_id"],
                research_topic=row["research_topic"],
                research_depth=row["research_depth"],
                max_subtopics=int(row["max_subtopics"]),
                max_research_iterations=int(row["max_research_iterations"]),
                status=row["status"],
                success=bool(row["success"]),
                mock_mode=bool(row["mock_mode"]),
                created_at=row["created_at"],
                finished_at=row["finished_at"],
                completed_at=row["completed_at"],
                source_count=int(row["source_count"]),
                has_report=bool(row["has_report"]),
            )
            for row in rows
        ]

    def get_session(self, session_id: str) -> ResearchServiceResult | None:
        """Reconstruct a complete, Pydantic-validated ResearchServiceResult by session_id."""
        sid = session_id.strip()
        if not sid:
            return None

        try:
            with get_connection(self.db_path) as conn:
                session_row = conn.execute(
                    "SELECT * FROM research_sessions WHERE session_id = ?;",
                    (sid,),
                ).fetchone()
                if session_row is None:
                    return None

                source_rows = conn.execute(
                    "SELECT * FROM sources WHERE session_id = ? ORDER BY source_order ASC;",
                    (sid,),
                ).fetchall()
                finding_rows = conn.execute(
                    "SELECT * FROM findings WHERE session_id = ? ORDER BY finding_order ASC;",
                    (sid,),
                ).fetchall()
                analysis_row = conn.execute(
                    "SELECT * FROM analysis_results WHERE session_id = ?;",
                    (sid,),
                ).fetchone()
                fact_row = conn.execute(
                    "SELECT * FROM fact_check_results WHERE session_id = ?;",
                    (sid,),
                ).fetchone()
                report_row = conn.execute(
                    "SELECT * FROM reports WHERE session_id = ?;",
                    (sid,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise RepositoryError(f"Failed to load session '{sid}': {exc}") from exc

        try:
            research_plan = (
                ResearchPlan.model_validate_json(session_row["research_plan_json"])
                if session_row["research_plan_json"] is not None
                else None
            )
            subtopics = (
                list(research_plan.subtopics)
                if research_plan is not None
                else _SUBTOPIC_LIST_ADAPTER.validate_json(session_row["subtopics_json"])
            )

            sources = [
                SourceMetadata(
                    source_id=row["source_id"],
                    title=row["title"],
                    url=row["url"],
                    publisher=row["publisher"],
                    published_date=row["published_date"],
                    retrieved_info=row["retrieved_info"],
                    subtopic=row["subtopic"],
                )
                for row in source_rows
            ]

            findings = [
                ResearchFinding(
                    subtopic=row["subtopic"],
                    summary=row["summary"],
                    source_ids=json.loads(row["source_ids_json"]),
                    confidence_note=row["confidence_note"],
                )
                for row in finding_rows
            ]

            analysis = (
                AnalysisResult(
                    themes=json.loads(analysis_row["themes_json"]),
                    agreements=json.loads(analysis_row["agreements_json"]),
                    disagreements=json.loads(analysis_row["disagreements_json"]),
                    key_insights=json.loads(analysis_row["key_insights_json"]),
                    research_gaps=json.loads(analysis_row["research_gaps_json"]),
                    interpretation_notes=json.loads(analysis_row["interpretation_notes_json"]),
                )
                if analysis_row is not None
                else None
            )

            fact_checks = (
                FactCheckResult(
                    claim_checks=_CLAIM_LIST_ADAPTER.validate_json(
                        fact_row["claim_checks_json"]
                    ),
                    weak_or_outdated_sources=json.loads(
                        fact_row["weak_or_outdated_sources_json"]
                    ),
                    insufficient_evidence=bool(fact_row["insufficient_evidence"]),
                    followup_queries=json.loads(fact_row["followup_queries_json"]),
                )
                if fact_row is not None
                else None
            )

            final_report = (
                FinalReport(
                    title=report_row["title"],
                    executive_summary=report_row["executive_summary"],
                    markdown_content=report_row["markdown_content"],
                    cited_source_ids=json.loads(report_row["cited_source_ids_json"]),
                    limitations=json.loads(report_row["limitations_json"]),
                )
                if report_row is not None
                else None
            )

            status: WorkflowStatus = session_row["status"]
            reconstructed_success = (
                status == "completed"
                and bool(session_row["success"])
                and final_report is not None
            )

            return ResearchServiceResult(
                success=reconstructed_success,
                status=status,
                research_topic=session_row["research_topic"],
                user_requirements=session_row["user_requirements"],
                research_depth=session_row["research_depth"],
                max_subtopics=int(session_row["max_subtopics"]),
                max_research_iterations=int(session_row["max_research_iterations"]),
                mock_mode=bool(session_row["mock_mode"]),
                research_plan=research_plan,
                subtopics=subtopics,
                sources=sources,
                findings=findings,
                analysis=analysis,
                fact_checks=fact_checks,
                final_report=final_report,
                stage_history=json.loads(session_row["stage_history_json"]),
                research_iteration=int(session_row["research_iteration"]),
                warnings=json.loads(session_row["warnings_json"]),
                errors=json.loads(session_row["errors_json"]),
            )
        except (ValidationError, json.JSONDecodeError, TypeError) as exc:
            raise RepositoryValidationError(
                f"Stored data for session '{sid}' failed validation: {exc}"
            ) from exc

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and cascade-delete all child records. Return True if deleted."""
        sid = session_id.strip()
        if not sid:
            return False

        try:
            with get_connection(self.db_path) as conn:
                cursor = conn.execute(
                    "DELETE FROM research_sessions WHERE session_id = ?;",
                    (sid,),
                )
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise RepositoryError(f"Failed to delete session '{sid}': {exc}") from exc

    @staticmethod
    def _validate_session_invariants(result: ResearchServiceResult) -> None:
        """Validate status/success consistency and citation references before DB writes."""
        if result.status == "completed" and (
            not result.success or result.final_report is None
        ):
            raise RepositoryValidationError(
                "A completed session must have success=True and a non-None final_report."
            )
        if result.status != "completed" and result.success:
            raise RepositoryValidationError(
                "Only sessions with status='completed' may have success=True."
            )

        valid_source_ids: set[str] = set()
        seen_urls: set[str] = set()
        for src in result.sources:
            if src.source_id in valid_source_ids:
                raise RepositoryValidationError(
                    f"Duplicate source_id '{src.source_id}' within session."
                )
            if src.url in seen_urls:
                raise RepositoryValidationError(
                    f"Duplicate source URL '{src.url}' within session."
                )
            valid_source_ids.add(src.source_id)
            seen_urls.add(src.url)

        for idx, finding in enumerate(result.findings):
            missing = [sid for sid in finding.source_ids if sid not in valid_source_ids]
            if missing:
                raise RepositoryValidationError(
                    f"Finding #{idx} references unknown source_id(s): {missing}"
                )

        if result.fact_checks is not None:
            for idx, check in enumerate(result.fact_checks.claim_checks):
                missing = [
                    sid
                    for sid in check.supporting_source_ids
                    if sid not in valid_source_ids
                ]
                if missing:
                    raise RepositoryValidationError(
                        f"ClaimVerification #{idx} references unknown source_id(s): {missing}"
                    )

        if result.final_report is not None:
            missing = [
                sid
                for sid in result.final_report.cited_source_ids
                if sid not in valid_source_ids
            ]
            if missing:
                raise RepositoryValidationError(
                    f"FinalReport references unknown cited_source_ids: {missing}"
                )
