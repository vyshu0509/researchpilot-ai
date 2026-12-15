"""Unit tests for ResearchRepository CRUD, transactions, citations, and reconstruction."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agents.researcher import ResearchFinding
from database.connection import get_connection
from database.repository import (
    DuplicateSessionError,
    RepositoryError,
    RepositoryValidationError,
    ResearchRepository,
    SessionSummary,
)
from graph.state import FinalReport
from services.llm_provider import MockChatModel
from services.report_service import ReportService
from services.research_service import ResearchService, ResearchServiceResult
from tools.source_extractor import SourceMetadata
from tools.web_search import MockSearchProvider


def _run_mock_research(
    topic: str = "Impact of generative AI on software engineering",
    requirements: str = "Include testing and limitations",
    depth: str = "Detailed",
    max_subtopics: int = 3,
    max_iterations: int = 2,
) -> ResearchServiceResult:
    service = ResearchService(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )
    return service.execute(
        research_topic=topic,
        user_requirements=requirements,
        research_depth=depth,  # type: ignore[arg-type]
        max_subtopics=max_subtopics,
        max_research_iterations=max_iterations,
    )


def test_save_and_retrieve_successful_session_preserves_all_fields_and_report_service_compat(
    tmp_path: Path,
) -> None:
    """Saved completed session should reconstruct identically and work with ReportService."""
    db_file = tmp_path / "repo.db"
    repo = ResearchRepository(db_file)
    original = _run_mock_research(
        topic="AI in Automated Software Testing",
        requirements="Focus on CI pipelines and edge cases",
        depth="Detailed",
        max_subtopics=5,
        max_iterations=2,
    )

    session_id = repo.save_session(original)
    loaded = repo.get_session(session_id)

    assert loaded is not None
    assert loaded.success is True
    assert loaded.status == "completed"
    assert loaded.research_topic == original.research_topic
    assert loaded.user_requirements == "Focus on CI pipelines and edge cases"
    assert loaded.research_depth == "Detailed"
    assert loaded.max_subtopics == 5
    assert loaded.max_research_iterations == 2
    assert loaded.mock_mode is True
    assert loaded.research_plan == original.research_plan
    assert loaded.subtopics == original.subtopics
    assert loaded.sources == original.sources
    assert loaded.findings == original.findings
    assert loaded.analysis == original.analysis
    assert loaded.fact_checks == original.fact_checks
    assert loaded.final_report == original.final_report
    assert loaded.stage_history == original.stage_history
    assert loaded.warnings == original.warnings
    assert loaded.errors == original.errors

    # Reconstructed session works directly with ReportService without rerunning agents
    package = ReportService().extract(loaded)
    assert package.title == original.final_report.title  # type: ignore[union-attr]
    assert "## References" in package.markdown_content


def test_save_and_retrieve_failed_session_with_explicit_mock_mode_and_timestamps(
    tmp_path: Path,
) -> None:
    """Failed sessions must persist errors and finished_at with completed_at=None."""
    db_file = tmp_path / "failed.db"
    repo = ResearchRepository(db_file)

    failed = ResearchServiceResult(
        success=False,
        status="failed",
        research_topic="Live API Key Missing Run",
        user_requirements="Test live failure",
        research_depth="Basic",
        max_subtopics=2,
        max_research_iterations=0,
        mock_mode=False,
        stage_history=["initialized"],
        errors=["Research execution failed: GOOGLE_API_KEY is missing."],
    )

    sid = repo.save_session(
        failed,
        created_at="2026-12-15T10:00:00+00:00",
        finished_at="2026-12-15T10:00:05+00:00",
    )
    loaded = repo.get_session(sid)

    assert loaded is not None
    assert loaded.success is False
    assert loaded.status == "failed"
    assert loaded.mock_mode is False
    assert loaded.max_subtopics == 2
    assert loaded.max_research_iterations == 0
    assert loaded.final_report is None
    assert loaded.analysis is None
    assert loaded.fact_checks is None
    assert loaded.sources == []
    assert loaded.findings == []
    assert loaded.errors == ["Research execution failed: GOOGLE_API_KEY is missing."]

    summaries = repo.list_sessions()
    assert len(summaries) == 1
    assert summaries[0].success is False
    assert summaries[0].status == "failed"
    assert summaries[0].mock_mode is False
    assert summaries[0].finished_at == "2026-12-15T10:00:05+00:00"
    assert summaries[0].completed_at is None
    assert summaries[0].has_report is False


def test_preserves_explicit_source_and_finding_ordering(tmp_path: Path) -> None:
    """Sources and findings must be reconstructed in exact insertion order, not lexical ID order."""
    db_file = tmp_path / "ordering.db"
    repo = ResearchRepository(db_file)

    sources = [
        SourceMetadata(
            source_id="S10",
            title="Tenth Source First",
            url="https://example.org/10",
            publisher="example.org",
            retrieved_info="Evidence 10",
            subtopic="Sub B",
        ),
        SourceMetadata(
            source_id="S2",
            title="Second Source Second",
            url="https://example.org/2",
            publisher="example.org",
            retrieved_info="Evidence 2",
            subtopic="Sub A",
        ),
    ]
    findings = [
        ResearchFinding(subtopic="Sub B", summary="Second topic listed first", source_ids=["S10"]),
        ResearchFinding(subtopic="Sub A", summary="First topic listed second", source_ids=["S2"]),
    ]
    report = FinalReport(
        title="Ordering Test",
        executive_summary="Summary [S10][S2].",
        markdown_content="# Ordering Test\n\nBody [S10][S2].",
        cited_source_ids=["S10", "S2"],
    )

    result = ResearchServiceResult(
        success=True,
        status="completed",
        research_topic="Ordering Check",
        mock_mode=True,
        sources=sources,
        findings=findings,
        final_report=report,
    )

    sid = repo.save_session(result)
    loaded = repo.get_session(sid)

    assert loaded is not None
    assert [s.source_id for s in loaded.sources] == ["S10", "S2"]
    assert [f.summary for f in loaded.findings] == [
        "Second topic listed first",
        "First topic listed second",
    ]


def test_list_sessions_pagination_newest_first_and_empty_history(tmp_path: Path) -> None:
    """list_sessions should handle empty DB, newest-first ordering, and limit/offset pagination."""
    db_file = tmp_path / "history.db"
    repo = ResearchRepository(db_file)

    assert repo.list_sessions() == []

    id_1 = repo.save_session(
        _run_mock_research(topic="First Topic", max_subtopics=1, max_iterations=0),
        created_at="2026-12-15T09:00:00+00:00",
    )
    id_2 = repo.save_session(
        _run_mock_research(topic="Second Topic", max_subtopics=2, max_iterations=0),
        created_at="2026-12-15T10:00:00+00:00",
    )
    id_3 = repo.save_session(
        _run_mock_research(topic="Third Topic", max_subtopics=1, max_iterations=0),
        created_at="2026-12-15T11:00:00+00:00",
    )

    page_1 = repo.list_sessions(limit=2, offset=0)
    page_2 = repo.list_sessions(limit=2, offset=2)

    assert len(page_1) == 2
    assert all(isinstance(item, SessionSummary) for item in page_1)
    assert [item.session_id for item in page_1] == [id_3, id_2]
    assert page_1[0].research_topic == "Third Topic"
    assert page_1[0].has_report is True
    assert page_1[1].source_count == 4

    assert len(page_2) == 1
    assert page_2[0].session_id == id_1


def test_delete_session_cascades_and_handles_missing_ids(tmp_path: Path) -> None:
    """delete_session should cascade-delete all child records and return False for missing IDs."""
    db_file = tmp_path / "delete.db"
    repo = ResearchRepository(db_file)
    sid = repo.save_session(_run_mock_research(max_subtopics=2, max_iterations=0))

    assert repo.delete_session("nonexistent-id") is False
    assert repo.get_session("nonexistent-id") is None

    assert repo.delete_session(sid) is True
    assert repo.get_session(sid) is None
    assert repo.list_sessions() == []

    with get_connection(db_file) as conn:
        for table in (
            "research_sessions",
            "sources",
            "findings",
            "analysis_results",
            "fact_check_results",
            "reports",
        ):
            count = conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
            assert count == 0


def test_invalid_citations_and_inconsistent_status_rejected_before_write(
    tmp_path: Path,
) -> None:
    """Unknown citation IDs or inconsistent status/success must raise RepositoryValidationError."""
    db_file = tmp_path / "validation.db"
    repo = ResearchRepository(db_file)

    bad_citation = ResearchServiceResult(
        success=True,
        status="completed",
        research_topic="Bad Citation Test",
        mock_mode=True,
        sources=[],
        findings=[
            ResearchFinding(
                subtopic="Testing",
                summary="Unsupported finding",
                source_ids=["S99"],
            )
        ],
        final_report=FinalReport(
            title="Report",
            executive_summary="Summary",
            markdown_content="# Report",
            cited_source_ids=[],
        ),
    )
    with pytest.raises(RepositoryValidationError, match="unknown source_id"):
        repo.save_session(bad_citation)

    inconsistent = ResearchServiceResult(
        success=True,
        status="failed",
        research_topic="Inconsistent Status",
        mock_mode=True,
    )
    with pytest.raises(RepositoryValidationError, match="status='completed'"):
        repo.save_session(inconsistent)

    assert repo.list_sessions() == []


def test_save_session_rolls_back_atomically_on_mid_transaction_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If an error occurs mid-save, the entire transaction must roll back cleanly."""
    db_file = tmp_path / "rollback.db"
    repo = ResearchRepository(db_file)
    result = _run_mock_research(max_subtopics=2, max_iterations=0)

    # Corrupt final_report insert via a sqlite trigger so the failure happens at the very end.
    with get_connection(db_file) as conn:
        conn.execute(
            """
            CREATE TRIGGER abort_report_insert
            BEFORE INSERT ON reports
            BEGIN
                SELECT RAISE(ABORT, 'Simulated mid-transaction disk failure');
            END;
            """
        )

    with pytest.raises(RepositoryError, match="Simulated mid-transaction disk failure"):
        repo.save_session(result, session_id="rollback-test")

    # Verify parent and child tables remain completely empty after rollback
    assert repo.list_sessions() == []
    assert repo.get_session("rollback-test") is None
    with get_connection(db_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM research_sessions;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sources;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM findings;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM analysis_results;").fetchone()[0] == 0


def test_corrupted_stored_json_fails_validation_on_get_session(tmp_path: Path) -> None:
    """Corrupted database JSON should raise RepositoryValidationError via Pydantic."""
    db_file = tmp_path / "corrupt.db"
    repo = ResearchRepository(db_file)
    sid = repo.save_session(_run_mock_research(max_subtopics=1, max_iterations=0))

    with get_connection(db_file) as conn:
        conn.execute(
            "UPDATE research_sessions SET research_plan_json = ? WHERE session_id = ?;",
            ("{not valid json", sid),
        )

    with pytest.raises(RepositoryValidationError, match="failed validation"):
        repo.get_session(sid)


def test_duplicate_session_id_rejected_and_existing_session_remains_unchanged(
    tmp_path: Path,
) -> None:
    """Saving with an existing session_id must fail cleanly without overwriting original data."""
    db_file = tmp_path / "duplicate.db"
    repo = ResearchRepository(db_file)

    first = _run_mock_research(
        topic="Original Research Topic",
        requirements="Original scope",
        depth="Standard",
        max_subtopics=2,
        max_iterations=0,
    )
    second = _run_mock_research(
        topic="Attempted Overwrite Topic",
        requirements="Different scope",
        depth="Detailed",
        max_subtopics=3,
        max_iterations=1,
    )

    saved_id = repo.save_session(first, session_id="fixed-session-id")
    assert saved_id == "fixed-session-id"

    with pytest.raises(DuplicateSessionError, match="already exists"):
        repo.save_session(second, session_id="fixed-session-id")

    summaries = repo.list_sessions()
    assert len(summaries) == 1
    assert summaries[0].research_topic == "Original Research Topic"

    loaded = repo.get_session("fixed-session-id")
    assert loaded is not None
    assert loaded.research_topic == "Original Research Topic"
    assert loaded.user_requirements == "Original scope"
    assert loaded.research_depth == "Standard"
    assert loaded.max_subtopics == 2
    assert loaded.sources == first.sources
    assert loaded.final_report == first.final_report
