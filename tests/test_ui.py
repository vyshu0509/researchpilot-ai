"""Automated UI tests for the Streamlit application and Research Results Dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from services.research_service import ResearchServiceResult

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_input_form_and_status_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Initial page should render branding, execution mode metric, and input controls."""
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


def test_invalid_research_topic_shows_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submitting a topic shorter than 3 characters should show validation error."""
    monkeypatch.setenv("MOCK_MODE", "true")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    at.text_area(key="input_research_topic").input("ai").run()
    at.button[0].click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "at least 3" in at.error[0].value
    assert at.session_state["latest_result"] is None


def test_valid_submission_renders_results_dashboard_tabs_and_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful submission should populate all 5 dashboard tabs and .md/.txt downloads."""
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

    result = at.session_state["latest_result"]
    assert result is not None
    assert result.success is True
    assert len(at.session_state["progress_events"]) == 5

    # Executive summary metrics + downloads
    metric_labels = [m.label for m in at.metric]
    assert "Research Depth" in metric_labels
    assert "Sources Collected" in metric_labels
    assert "Report Words" in metric_labels
    assert "Cited Sources" in metric_labels

    assert len(at.download_button) == 2
    dl_labels = [btn.label for btn in at.download_button]
    assert "Download Markdown (.md)" in dl_labels
    assert "Download Plain Text (.txt)" in dl_labels

    md_btn = at.download_button(key="download_markdown_btn")
    txt_btn = at.download_button(key="download_text_btn")
    assert md_btn.proto.url
    assert txt_btn.proto.url
    md_btn.click().run()
    assert not at.exception
    txt_btn.click().run()
    assert not at.exception

    # All 5 tabs exist and key dashboard content is rendered
    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == [
        "Complete Report",
        "Research Findings",
        "Sources",
        "Analysis",
        "Fact Checking",
    ]

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "## Executive Summary" in all_markdown
    assert "## References" in all_markdown
    assert "[S1]" in all_markdown
    assert "https://research.example.org" in all_markdown
    assert "Identified Themes" in all_markdown
    assert "Claim Verifications" in all_markdown

    # Results remain intact across a subsequent Streamlit rerun
    at.run()
    assert not at.exception
    assert at.session_state["latest_result"] is not None
    assert len(at.download_button) == 2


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
