"""Automated UI tests for Streamlit app, Results Dashboard, and Research History."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agents.researcher import ResearchFinding
from database.connection import DatabaseError
from database.repository import (
    DuplicateSessionError,
    RepositoryError,
    RepositoryValidationError,
    ResearchRepository,
)
from graph.state import ResearchPlan, SubtopicPlan
from services.research_service import ResearchService, ResearchServiceResult
from tools.source_extractor import SourceMetadata

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture(autouse=True)
def isolated_ui_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Ensure every UI test uses an isolated temporary SQLite database."""
    db_file = tmp_path / "ui_test.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_file))
    return db_file


def test_app_renders_input_form_status_and_empty_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initial page should render form, metrics, and empty-history sidebar message."""
    monkeypatch.setenv("MOCK_MODE", "true")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert at.title[0].value == "ResearchPilot AI"
    assert at.metric[0].value == "Mock Mode"
    assert len(at.text_area) == 2
    assert len(at.selectbox) == 1
    assert at.selectbox[0].options == ["Basic", "Standard", "Detailed"]
    assert len(at.slider) == 2
    assert at.button[0].label == "Start Research"
    assert any("No saved research sessions yet" in item.value for item in at.sidebar.info)


def test_invalid_research_topic_shows_validation_error_and_does_not_save(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Invalid input should show validation error and not create a DB record."""
    monkeypatch.setenv("MOCK_MODE", "true")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    at.text_area(key="input_research_topic").input("ai").run()
    at.button[0].click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "at least 3" in at.error[0].value
    assert at.session_state["latest_result"] is None
    assert ResearchRepository(isolated_ui_db).list_sessions() == []


def test_valid_submission_auto_saves_and_reruns_do_not_duplicate(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Completed research saves automatically once, renders tabs/downloads, and survives reruns."""
    monkeypatch.setenv("MOCK_MODE", "true")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    at.text_area(key="input_research_topic").input(
        "Impact of generative AI on software testing"
    )
    at.text_area(key="input_user_requirements").input("Focus on unit tests and limitations")
    at.selectbox(key="input_research_depth").select("Basic")
    at.slider(key="input_max_subtopics").set_value(2)
    at.slider(key="input_max_iterations").set_value(0)
    at.button[0].click().run()

    assert not at.exception
    assert len(at.success) == 1
    assert "Research completed" in at.success[0].value

    # Saved to SQLite with original configuration
    repo = ResearchRepository(isolated_ui_db)
    sessions = repo.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].research_topic == "Impact of generative AI on software testing"
    assert sessions[0].research_depth == "Basic"
    assert sessions[0].max_subtopics == 2
    assert sessions[0].max_research_iterations == 0
    assert sessions[0].success is True

    # Appears in sidebar history
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Impact of generative AI on software testing" in sidebar_md

    # Dashboard tabs and downloads work
    assert [t.label for t in at.tabs] == [
        "Complete Report",
        "Research Findings",
        "Sources",
        "Analysis",
        "Fact Checking",
    ]
    md_btn = at.download_button(key="download_markdown_btn")
    txt_btn = at.download_button(key="download_text_btn")
    assert md_btn.proto.url
    assert txt_btn.proto.url

    # Subsequent reruns and download clicks must not duplicate saved sessions
    md_btn.click().run()
    txt_btn.click().run()
    at.run()
    assert not at.exception
    assert len(repo.list_sessions()) == 1


def test_failed_research_with_partial_results_is_saved(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Failed executions (including partial results) should be persisted with status='failed'."""
    monkeypatch.setenv("MOCK_MODE", "true")
    partial_failure = ResearchServiceResult(
        success=False,
        status="failed",
        research_topic="Partial Failure Persistence Topic",
        user_requirements="Check partial saving",
        research_depth="Standard",
        max_subtopics=3,
        max_research_iterations=1,
        mock_mode=True,
        research_plan=ResearchPlan(
            objective="Planned before failure",
            subtopics=[SubtopicPlan(title="Sub A", search_queries=["query a"])],
        ),
        sources=[
            SourceMetadata(
                source_id="S1",
                title="Partial Source",
                url="https://example.org/partial",
                publisher="example.org",
                retrieved_info="Partial snippet captured before later step failed.",
                subtopic="Sub A",
            )
        ],
        findings=[
            ResearchFinding(
                subtopic="Sub A",
                summary="Partial finding captured.",
                source_ids=["S1"],
            )
        ],
        errors=["Analysis stage timed out"],
    )
    monkeypatch.setattr(ResearchService, "execute", lambda *_args, **_kwargs: partial_failure)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="input_research_topic").input("Partial Failure Persistence Topic")
    at.button[0].click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "Analysis stage timed out" in at.error[0].value

    repo = ResearchRepository(isolated_ui_db)
    sessions = repo.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].status == "failed"
    assert sessions[0].success is False
    assert sessions[0].source_count == 1
    assert sessions[0].has_report is False

    loaded = repo.get_session(sessions[0].session_id)
    assert loaded is not None
    assert len(loaded.sources) == 1
    assert len(loaded.findings) == 1


def test_reopen_saved_session_from_history_without_rerunning_workflow(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Clicking Open on a saved session must load from SQLite without invoking ResearchService."""
    monkeypatch.setenv("MOCK_MODE", "true")
    service = ResearchService()
    first_result = service.execute(
        research_topic="Saved Session Alpha",
        research_depth="Basic",
        max_subtopics=2,
        max_research_iterations=0,
    )
    second_result = service.execute(
        research_topic="Saved Session Beta",
        research_depth="Standard",
        max_subtopics=2,
        max_research_iterations=0,
    )

    repo = ResearchRepository(isolated_ui_db)
    id_alpha = repo.save_session(
        first_result,
        created_at="2026-12-15T10:00:00+00:00",
    )
    id_beta = repo.save_session(
        second_result,
        created_at="2026-12-15T11:00:00+00:00",
    )

    def forbid_workflow(*_args, **_kwargs):
        raise AssertionError("Research workflow must NOT run when reopening history")

    monkeypatch.setattr(ResearchService, "execute", forbid_workflow)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    # Newest first: Beta before Alpha
    assert sidebar_md.index("Saved Session Beta") < sidebar_md.index("Saved Session Alpha")

    at.sidebar.button(key=f"open_session_{id_alpha}").click().run()

    assert not at.exception
    assert at.session_state["active_session_id"] == id_alpha
    loaded = at.session_state["latest_result"]
    assert loaded is not None
    assert loaded.research_topic == "Saved Session Alpha"
    assert len(at.download_button) == 2
    assert [t.label for t in at.tabs] == [
        "Complete Report",
        "Research Findings",
        "Sources",
        "Analysis",
        "Fact Checking",
    ]
    assert id_beta != id_alpha


def test_delete_session_requires_confirmation_and_removes_from_history(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Deleting a session requires explicit confirmation and removes it from SQLite and UI."""
    monkeypatch.setenv("MOCK_MODE", "true")
    repo = ResearchRepository(isolated_ui_db)
    saved = ResearchService().execute(
        research_topic="Session To Delete",
        max_subtopics=1,
        max_research_iterations=0,
    )
    sid = repo.save_session(saved)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"open_session_{sid}").click().run()
    assert at.session_state["latest_result"] is not None

    # Click Delete -> shows confirmation, session still exists
    at.sidebar.button(key=f"delete_session_{sid}").click().run()
    assert len(repo.list_sessions()) == 1
    assert any("Confirm permanent deletion" in w.value for w in at.sidebar.warning)

    # Confirm Delete -> removed from SQLite and active dashboard cleared
    at.sidebar.button(key=f"confirm_delete_{sid}").click().run()
    assert not at.exception
    assert repo.list_sessions() == []
    assert at.session_state["latest_result"] is None
    assert any("No saved research sessions yet" in i.value for i in at.sidebar.info)


def test_missing_session_on_open_handled_gracefully(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Opening a missing or externally deleted session should never crash."""
    monkeypatch.setenv("MOCK_MODE", "true")
    repo = ResearchRepository(isolated_ui_db)
    saved = ResearchService().execute(
        research_topic="Externally Deleted Session",
        max_subtopics=1,
        max_research_iterations=0,
    )
    sid = repo.save_session(saved)

    # Case 1: Race condition where list_sessions sees the row, then get_session returns None
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    monkeypatch.setattr(ResearchRepository, "get_session", lambda *_args, **_kwargs: None)
    at.sidebar.button(key=f"open_session_{sid}").click().run()
    assert not at.exception
    assert any("could not be found" in i.value for i in at.sidebar.info)

    # Case 2: Session deleted externally before the next rerun refreshes cleanly
    assert repo.delete_session(sid) is True
    at.run()
    assert not at.exception
    assert any("No saved research sessions yet" in i.value for i in at.sidebar.info)


def test_history_pagination_handles_more_than_one_page(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Sidebar history should paginate when more than 5 sessions are stored."""
    monkeypatch.setenv("MOCK_MODE", "true")
    repo = ResearchRepository(isolated_ui_db)
    sample = ResearchService().execute(
        research_topic="Template",
        max_subtopics=1,
        max_research_iterations=0,
    )
    for idx in range(6):
        item = sample.model_copy(update={"research_topic": f"Paginated Topic {idx}"})
        repo.save_session(item, created_at=f"2026-12-15T10:0{idx}:00+00:00")

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    page1_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Paginated Topic 5" in page1_md
    assert "Paginated Topic 0" not in page1_md

    at.sidebar.button(key="history_next_btn").click().run()
    page2_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Paginated Topic 0" in page2_md


def test_persistence_failure_does_not_hide_generated_research_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If save_session fails, the UI must warn the user while still showing full results."""
    monkeypatch.setenv("MOCK_MODE", "true")

    def broken_save(*_args, **_kwargs):
        raise DatabaseError("Disk write failed")

    monkeypatch.setattr(ResearchRepository, "save_session", broken_save)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="input_research_topic").input("Persistence Failure Resilience")
    at.slider(key="input_max_subtopics").set_value(2)
    at.slider(key="input_max_iterations").set_value(0)
    at.button[0].click().run()

    assert not at.exception
    assert any("Disk write failed" in w.value for w in at.warning)
    assert len(at.success) == 1
    assert at.session_state["latest_result"] is not None
    assert len(at.download_button) == 2
    assert len(at.tabs) == 5


@pytest.mark.parametrize(
    ("exc_cls", "exc_msg", "expected_phrase"),
    [
        (
            DuplicateSessionError,
            "Session 'abc' already exists",
            "Session already exists in history",
        ),
        (
            RepositoryValidationError,
            "Invalid citation reference S999",
            "repository validation",
        ),
        (
            RepositoryError,
            "Repository transaction aborted",
            "save research session in repository",
        ),
    ],
)
def test_repository_level_persistence_failures_show_warning_and_preserve_results(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[RepositoryError],
    exc_msg: str,
    expected_phrase: str,
) -> None:
    """Repository exceptions should warn clearly by type without hiding the research result."""
    monkeypatch.setenv("MOCK_MODE", "true")

    def broken_repo_save(*_args, **_kwargs):
        raise exc_cls(exc_msg)

    monkeypatch.setattr(ResearchRepository, "save_session", broken_repo_save)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="input_research_topic").input("Repository Failure Handling")
    at.slider(key="input_max_subtopics").set_value(2)
    at.slider(key="input_max_iterations").set_value(0)
    at.button[0].click().run()

    assert not at.exception
    assert any(
        expected_phrase in w.value and exc_msg in w.value for w in at.warning
    )
    assert len(at.success) == 1
    assert at.session_state["latest_result"] is not None
    assert len(at.download_button) == 2
    assert len(at.tabs) == 5


def test_programming_error_in_persistence_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected programming errors (e.g. TypeError) must surface rather than being hidden."""
    monkeypatch.setenv("MOCK_MODE", "true")

    def buggy_save(*_args, **_kwargs):
        raise TypeError("Unexpected programmer bug")

    monkeypatch.setattr(ResearchRepository, "save_session", buggy_save)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="input_research_topic").input("Bug Visibility Check")
    at.slider(key="input_max_subtopics").set_value(2)
    at.button[0].click().run()

    assert len(at.exception) >= 1
    assert "Unexpected programmer bug" in at.exception[0].message


def test_dashboard_handles_empty_or_missing_result_sections_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard must render cleanly without crashing when optional result sections are empty."""
    monkeypatch.setenv("MOCK_MODE", "true")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    at.session_state["latest_result"] = ResearchServiceResult(
        success=True,
        status="completed",
        research_topic="Empty Sections Test",
        research_depth="Standard",
        sources=[],
        findings=[],
        analysis=None,
        fact_checks=None,
        final_report=None,
    )
    at.run()

    assert not at.exception
    info_messages = [item.value for item in at.info]
    assert any("No executive summary or formatted report" in msg for msg in info_messages)
    assert any("No complete report" in msg for msg in info_messages)
    assert any("No research findings" in msg for msg in info_messages)
    assert any("No sources were collected" in msg for msg in info_messages)
    assert any("No analysis output" in msg for msg in info_messages)
    assert any("No fact-checking results" in msg for msg in info_messages)


def test_workflow_failure_displays_friendly_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If ResearchService fails (e.g. missing live API key), UI displays a friendly error."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert at.metric[0].value == "Live API Mode"

    at.text_area(key="input_research_topic").input("AI code review reliability")
    at.slider(key="input_max_subtopics").set_value(2)
    at.button[0].click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "GOOGLE_API_KEY" in at.error[0].value


def test_partial_task_errors_displayed_alongside_successful_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When success=True and errors exist, partial errors and warnings display distinctly."""
    monkeypatch.setenv("MOCK_MODE", "true")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    at.session_state["latest_result"] = ResearchServiceResult(
        success=True,
        status="completed",
        research_topic="Partial Failure Visibility",
        research_depth="Standard",
        sources=[
            SourceMetadata(
                source_id="S1",
                title="Healthy Subtopic Source",
                url="https://example.org/healthy",
                publisher="example.org",
                retrieved_info="Valid evidence from healthy branch.",
                subtopic="Healthy Subtopic",
            )
        ],
        findings=[
            ResearchFinding(
                subtopic="Healthy Subtopic",
                summary="Supported finding from healthy branch.",
                source_ids=["S1"],
            )
        ],
        warnings=["Subtopic 1 returned fewer sources than expected."],
        errors=["Task T2 ('Productivity') failed: 429 rate limit."],
    )
    at.run()

    assert not at.exception
    assert len(at.success) == 1
    assert any("fewer sources" in w.value for w in at.warning)
    assert any("429 rate limit" in e.value for e in at.error)
    assert any(
        "Non-fatal Errors / Partial Failures" in exp.label for exp in at.expander
    )


def test_onboarding_shown_when_no_session_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty dashboard should present concise onboarding guidance without crashing."""
    monkeypatch.setenv("MOCK_MODE", "true")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Welcome to ResearchPilot AI" in markdown_text
    assert "Start Research" in markdown_text


def test_workflow_execution_trace_for_new_reopened_and_empty_sessions(
    monkeypatch: pytest.MonkeyPatch,
    isolated_ui_db: Path,
) -> None:
    """Workflow Execution Trace should render real stage_history for new, reopened, and empty sessions."""
    monkeypatch.setenv("MOCK_MODE", "true")

    # 1. Newly completed research session
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_area(key="input_research_topic").input("Cloud observability best practices")
    at.slider(key="input_max_subtopics").set_value(2)
    at.slider(key="input_max_iterations").set_value(0)
    at.button[0].click().run()

    assert not at.exception
    trace_expanders = [exp for exp in at.expander if exp.label == "Workflow Execution Trace"]
    assert len(trace_expanders) == 1
    trace_md = "\n".join(m.value for m in trace_expanders[0].markdown)
    trace_captions = "\n".join(c.value for c in trace_expanders[0].caption)
    assert "Planning research (Planner Agent)" in trace_md
    assert "`planner`" in trace_md
    assert "Writing the final report (Report Writer Agent)" in trace_md
    assert "Additional research rounds completed: 0" in trace_captions

    # 2. Reopened historical session from SQLite (without re-running workflow)
    repo = ResearchRepository(isolated_ui_db)
    saved_sessions = repo.list_sessions()
    assert len(saved_sessions) == 1
    sid = saved_sessions[0].session_id

    at_reopen = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at_reopen.sidebar.button(key=f"open_session_{sid}").click().run()
    assert not at_reopen.exception
    reopen_traces = [
        exp for exp in at_reopen.expander if exp.label == "Workflow Execution Trace"
    ]
    assert len(reopen_traces) == 1
    reopen_md = "\n".join(m.value for m in reopen_traces[0].markdown)
    assert "`coordinator_research`" in reopen_md
    assert "`fact_checker`" in reopen_md
    assert "`report_writer`" in reopen_md

    # 3. Empty or missing stage_history handled gracefully
    at_empty = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at_empty.session_state["latest_result"] = ResearchServiceResult(
        success=True,
        status="completed",
        research_topic="Missing Stage History Check",
        research_depth="Basic",
        stage_history=[],
        research_iteration=0,
    )
    at_empty.run()

    assert not at_empty.exception
    empty_traces = [
        exp for exp in at_empty.expander if exp.label == "Workflow Execution Trace"
    ]
    assert len(empty_traces) == 1
    assert any(
        "No workflow stage history was recorded" in item.value
        for item in empty_traces[0].info
    )
