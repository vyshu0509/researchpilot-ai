"""Unit tests for ResearchService."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from graph.state import FinalReport, ResearchInput
from services.llm_provider import MockChatModel
from services.research_service import (
    ResearchProgressEvent,
    ResearchService,
    ResearchServiceResult,
)
from tools.web_search import MockSearchProvider, SearchServiceError


def test_research_service_executes_successfully_in_mock_mode() -> None:
    """ResearchService.execute() should run the workflow and return structured research data."""
    service = ResearchService(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )
    result = service.execute(
        research_topic="Impact of generative AI on software engineering",
        user_requirements="Focus on productivity and automated testing",
        research_depth="Standard",
        max_subtopics=3,
        max_research_iterations=0,
    )

    assert isinstance(result, ResearchServiceResult)
    assert result.success is True
    assert result.status == "completed"
    assert result.mock_mode is True
    assert result.research_plan is not None
    assert len(result.subtopics) == 3
    assert len(result.sources) == 6
    assert len(result.findings) == 6
    assert result.analysis is not None
    assert result.fact_checks is not None
    assert isinstance(result.final_report, FinalReport)
    assert "## References" in result.final_report.markdown_content
    assert result.errors == []


def test_research_service_validates_inputs() -> None:
    """Invalid topics, depths, or counts should fail validation via ResearchInput."""
    service = ResearchService(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )

    with pytest.raises(ValidationError):
        service.execute(research_topic="  ")

    with pytest.raises(ValidationError):
        service.execute(research_topic="AI Testing", research_depth="InvalidDepth")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        service.execute(research_topic="AI Testing", max_subtopics=10)

    with pytest.raises(ValueError, match="research_input or research_topic"):
        service.execute()


def test_research_service_handles_missing_api_keys_in_live_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live mode without API keys should return a failed ResearchServiceResult with clear errors."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    service = ResearchService()
    result = service.execute(research_topic="AI in Software Engineering")

    assert result.success is False
    assert result.status == "failed"
    assert result.mock_mode is False
    assert result.final_report is None
    assert any("GOOGLE_API_KEY" in err for err in result.errors)


def test_research_service_handles_workflow_failures_gracefully() -> None:
    """Upstream search errors or workflow exceptions must return structured failure results."""
    failing_search_service = ResearchService(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(error_to_raise=SearchServiceError("Tavily down")),
        max_retries=0,
    )
    search_result = failing_search_service.execute(
        research_topic="AI Software Testing",
        max_subtopics=2,
    )
    assert search_result.success is False
    assert search_result.status == "failed"
    assert any("Tavily down" in err for err in search_result.errors)

    class ExplodingWorkflow:
        def invoke(self, _state):
            raise RuntimeError("Unexpected graph crash")

    crash_service = ResearchService(workflow=ExplodingWorkflow())
    crash_result = crash_service.execute(
        research_input=ResearchInput(research_topic="Crash Handling")
    )
    assert crash_result.success is False
    assert crash_result.status == "failed"
    assert any("Unexpected graph crash" in err for err in crash_result.errors)


def test_research_service_streams_progress_and_matches_non_streaming_result() -> None:
    """execute(on_progress=...) should emit real progress events and match execute() output."""
    service = ResearchService(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )
    events: list[ResearchProgressEvent] = []

    streamed_result = service.execute(
        research_topic="Automated Software Testing",
        max_subtopics=2,
        max_research_iterations=0,
        on_progress=events.append,
    )
    direct_result = service.execute(
        research_topic="Automated Software Testing",
        max_subtopics=2,
        max_research_iterations=0,
    )

    assert [e.node for e in events] == [
        "planner",
        "research",
        "analyst",
        "fact_checker",
        "report_writer",
    ]
    assert [e.stage_label for e in events] == [
        "Planning research",
        "Searching sources",
        "Analysing findings",
        "Fact-checking claims",
        "Writing the report",
    ]

    assert streamed_result.success is True
    assert streamed_result.stage_history == direct_result.stage_history
    assert len(streamed_result.sources) == len(direct_result.sources)
    assert len(streamed_result.findings) == len(direct_result.findings)
    assert streamed_result.final_report is not None
    assert direct_result.final_report is not None
    assert (
        streamed_result.final_report.markdown_content
        == direct_result.final_report.markdown_content
    )


def test_stream_progress_yields_events() -> None:
    """stream_progress() should yield ResearchProgressEvent objects directly."""
    service = ResearchService(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )
    events = list(
        service.stream_progress(
            research_topic="AI Code Review",
            max_subtopics=2,
            max_research_iterations=0,
        )
    )
    assert len(events) == 5
    assert events[-1].node == "report_writer"
    assert events[-1].status == "completed"


def test_stream_progress_handles_missing_llm_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing LLM configuration should emit a failed error_end progress event cleanly."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")

    service = ResearchService()
    events = list(service.stream_progress(research_topic="LLM Config Failure"))

    assert len(events) == 1
    assert events[0].node == "error_end"
    assert events[0].stage_label == "Terminating after error"
    assert events[0].status == "failed"
    assert events[0].update["status"] == "failed"
    assert any("GOOGLE_API_KEY" in err for err in events[0].update["errors"])


def test_stream_progress_handles_search_configuration_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing search configuration should emit a failed error_end progress event cleanly."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    service = ResearchService(llm=MockChatModel())
    events = list(service.stream_progress(research_topic="Search Config Failure"))

    assert len(events) == 1
    assert events[0].node == "error_end"
    assert events[0].status == "failed"
    assert events[0].update["status"] == "failed"
    assert any("TAVILY_API_KEY" in err for err in events[0].update["errors"])


def test_stream_progress_handles_workflow_initialization_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workflow compilation failures should yield an explicit failed progress event."""

    def broken_builder(**_kwargs):
        raise RuntimeError("Graph compilation failed")

    monkeypatch.setattr("services.research_service.build_research_workflow", broken_builder)

    service = ResearchService(llm=MockChatModel(), search_provider=MockSearchProvider())
    events = list(service.stream_progress(research_topic="Workflow Init Failure"))

    assert len(events) == 1
    assert events[0].node == "error_end"
    assert events[0].status == "failed"
    assert any("Graph compilation failed" in err for err in events[0].update["errors"])


def test_stream_progress_does_not_swallow_unexpected_programming_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected programming errors must propagate instead of being masked."""

    def buggy_builder(**_kwargs):
        raise TypeError("Unexpected internal type mismatch")

    monkeypatch.setattr("services.research_service.build_research_workflow", buggy_builder)

    service = ResearchService(llm=MockChatModel(), search_provider=MockSearchProvider())
    with pytest.raises(TypeError, match="Unexpected internal type mismatch"):
        list(service.stream_progress(research_topic="Unexpected Bug"))


def test_research_service_reuses_compiled_workflow_and_invalidates_on_env_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ResearchService should compile once per configuration and recompile if env/config changes."""
    from graph.workflow import build_research_workflow as real_builder

    compile_calls = 0

    def counting_builder(**kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_builder(**kwargs)

    monkeypatch.setattr("services.research_service.build_research_workflow", counting_builder)
    monkeypatch.setenv("MOCK_MODE", "true")

    service = ResearchService(llm=MockChatModel(), search_provider=MockSearchProvider())
    service.execute(research_topic="Topic One", max_subtopics=2, max_research_iterations=0)
    service.execute(research_topic="Topic Two", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 1

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    service.execute(research_topic="Topic Three", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 2


def test_research_service_cache_fingerprints_secrets_and_invalidates_on_key_or_mode_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_compiled_cache must not store raw API keys and must invalidate on key or MOCK_MODE changes."""
    from graph.workflow import build_research_workflow as real_builder

    compile_calls = 0

    def counting_builder(**kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_builder(**kwargs)

    monkeypatch.setattr("services.research_service.build_research_workflow", counting_builder)
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "raw-google-secret-001")
    monkeypatch.setenv("GEMINI_API_KEY", "raw-gemini-secret-002")
    monkeypatch.setenv("TAVILY_API_KEY", "raw-tavily-secret-003")

    service = ResearchService(llm=MockChatModel(), search_provider=MockSearchProvider())
    service.execute(research_topic="Cache Security Topic", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 1
    assert service._compiled_cache is not None

    cache_repr = repr(service._compiled_cache[0])
    assert "raw-google-secret-001" not in cache_repr
    assert "raw-gemini-secret-002" not in cache_repr
    assert "raw-tavily-secret-003" not in cache_repr

    # Unchanged config reuses compiled workflow
    service.execute(research_topic="Cache Security Repeat", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 1

    # Rotating each API key must invalidate the cache
    monkeypatch.setenv("GOOGLE_API_KEY", "raw-google-secret-rotated")
    service.execute(research_topic="Google Key Rotated", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 2
    assert "raw-google-secret-rotated" not in repr(service._compiled_cache[0])

    monkeypatch.setenv("GEMINI_API_KEY", "raw-gemini-secret-rotated")
    service.execute(research_topic="Gemini Key Rotated", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 3
    assert "raw-gemini-secret-rotated" not in repr(service._compiled_cache[0])

    monkeypatch.setenv("TAVILY_API_KEY", "raw-tavily-secret-rotated")
    service.execute(research_topic="Tavily Key Rotated", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 4
    assert "raw-tavily-secret-rotated" not in repr(service._compiled_cache[0])

    # Changing MOCK_MODE must invalidate the cache (still offline via injected mock providers)
    monkeypatch.setenv("MOCK_MODE", "false")
    service.execute(research_topic="Mode Flipped", max_subtopics=2, max_research_iterations=0)
    assert compile_calls == 5
