"""End-to-end integration tests for the multi-agent LangGraph research workflow."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.fact_checker import FactCheckerAgent
from graph.state import (
    ClaimVerification,
    FactCheckResult,
    FinalReport,
    ResearchInput,
    create_initial_state,
)
from graph.workflow import build_research_workflow, run_research, stream_research
from services.llm_provider import MockChatModel
from tools.web_search import MockSearchProvider, SearchServiceError


def test_workflow_compiles_with_expected_nodes() -> None:
    """build_research_workflow should compile a StateGraph with all required nodes."""
    workflow = build_research_workflow(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )
    node_names = set(workflow.get_graph().nodes.keys())
    for expected in {
        "planner",
        "research",
        "analyst",
        "fact_checker",
        "additional_research",
        "report_writer",
        "error_end",
    }:
        assert expected in node_names


def test_workflow_end_to_end_execution_in_mock_mode() -> None:
    """Workflow should run end-to-end in Mock Mode and produce a verified FinalReport."""
    research_input = ResearchInput(
        research_topic="Impact of generative AI on software engineering",
        user_requirements="Include productivity, testing, and limitations",
        research_depth="Standard",
        max_subtopics=3,
        max_research_iterations=0,
    )

    final_state = run_research(
        research_input=research_input,
        workflow=build_research_workflow(
            llm=MockChatModel(),
            search_provider=MockSearchProvider(),
        ),
    )

    assert final_state["status"] == "completed"
    assert final_state["research_plan"] is not None
    assert len(final_state["subtopics"]) == 3
    assert len(final_state["sources"]) == 6  # 2 mock sources per subtopic
    assert len(final_state["findings"]) == 6
    assert final_state["analysis"] is not None
    assert final_state["fact_checks"] is not None
    assert isinstance(final_state["final_report"], FinalReport)

    assert final_state["stage_history"] == [
        "initialized",
        "planner",
        "coordinator_research",
        "analyst",
        "fact_checker",
        "report_writer",
    ]

    valid_ids = {s.source_id for s in final_state["sources"]}
    report = final_state["final_report"]
    assert report.cited_source_ids
    assert all(sid in valid_ids for sid in report.cited_source_ids)
    assert "## References" in report.markdown_content
    for src in final_state["sources"]:
        assert src.url in report.markdown_content


def test_workflow_triggers_additional_research_and_respects_max_iterations() -> None:
    """Insufficient evidence triggers additional_research once and stops at max_research_iterations."""

    class AlwaysInsufficientFactChecker:
        def __init__(self) -> None:
            self.calls = 0

        def run_on_state(self, _state) -> dict:
            self.calls += 1
            return {
                "fact_checks": FactCheckResult(
                    claim_checks=[
                        ClaimVerification(
                            claim="Longitudinal enterprise defect rate remains unverified.",
                            status="Requires additional research",
                            supporting_source_ids=[],
                            explanation="Needs additional empirical evidence.",
                        )
                    ],
                    insufficient_evidence=True,
                    followup_queries=["enterprise generative ai defect rate longitudinal study"],
                ),
                "needs_additional_research": True,
                "additional_queries": ["enterprise generative ai defect rate longitudinal study"],
                "status": "fact_checking",
                "current_stage": "fact_checker",
                "stage_history": ["fact_checker"],
                "warnings": [],
                "errors": [],
            }

    fc_stub = AlwaysInsufficientFactChecker()
    workflow = build_research_workflow(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
        fact_checker=fc_stub,  # type: ignore[arg-type]
    )

    final_state = run_research(
        research_topic="AI Code Generation Reliability",
        max_subtopics=2,
        max_research_iterations=1,
        workflow=workflow,
    )

    assert final_state["status"] == "completed"
    assert final_state["research_iteration"] == 1
    assert fc_stub.calls == 2  # Initial check + post-additional-research check
    assert final_state["stage_history"] == [
        "initialized",
        "planner",
        "coordinator_research",
        "analyst",
        "fact_checker",
        "additional_research",
        "analyst",
        "fact_checker",
        "report_writer",
    ]
    assert len(final_state["sources"]) == 6  # 4 from Round 1 + 2 from Round 2
    assert [s.source_id for s in final_state["sources"]] == [
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "S6",
    ]


def test_workflow_handles_empty_search_results_gracefully() -> None:
    """Empty search results should degrade to ReportWriter with a transparent fallback report."""
    workflow = build_research_workflow(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(return_empty=True),
    )

    final_state = run_research(
        research_topic="Very Niche Unindexed Topic",
        max_subtopics=2,
        max_research_iterations=1,
        workflow=workflow,
    )

    assert final_state["status"] == "completed"
    assert final_state["sources"] == []
    assert final_state["findings"] == []
    assert final_state["final_report"] is not None
    assert final_state["final_report"].cited_source_ids == []
    assert "no verified sources" in final_state["final_report"].executive_summary.lower()


def test_workflow_handles_search_service_failure_via_error_end() -> None:
    """When all search requests raise errors, workflow should terminate cleanly at error_end."""
    workflow = build_research_workflow(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(error_to_raise=SearchServiceError("Tavily unreachable")),
        max_retries=0,
    )

    final_state = run_research(
        research_topic="AI in Software Engineering",
        max_subtopics=2,
        workflow=workflow,
    )

    assert final_state["status"] == "failed"
    assert final_state["current_stage"] == "error_end"
    assert final_state["final_report"] is None
    assert any("Tavily unreachable" in err for err in final_state["errors"])


def test_workflow_handles_planner_exception_and_invalid_raw_state() -> None:
    """Planner crash or invalid raw state must route cleanly to error_end."""

    class ExplodingPlanner:
        def run(self, **_kwargs):
            raise RuntimeError("Planner crashed unexpectedly")

    workflow = build_research_workflow(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
        planner=ExplodingPlanner(),  # type: ignore[arg-type]
    )
    crash_state = run_research(research_topic="Crash Test", workflow=workflow)
    assert crash_state["status"] == "failed"
    assert crash_state["current_stage"] == "error_end"
    assert any("Planner crashed unexpectedly" in e for e in crash_state["errors"])

    # Invalid initial input raises ValidationError via ResearchInput
    with pytest.raises(ValidationError):
        run_research(research_topic="  ", workflow=workflow)

    # Bypassing ResearchInput validation directly into compiled graph routes to error_end
    bad_raw = create_initial_state(research_topic="Valid")
    bad_raw["research_topic"] = " "
    raw_out = workflow.invoke(bad_raw)
    assert raw_out["status"] == "failed"
    assert raw_out["current_stage"] == "error_end"


def test_stream_research_emits_real_node_updates() -> None:
    """stream_research should yield real node-by-node update dictionaries."""
    workflow = build_research_workflow(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )
    events = list(
        stream_research(
            research_topic="Automated Software Testing",
            max_subtopics=2,
            max_research_iterations=0,
            workflow=workflow,
        )
    )

    emitted_nodes = [next(iter(event.keys())) for event in events]
    assert emitted_nodes == [
        "planner",
        "research",
        "analyst",
        "fact_checker",
        "report_writer",
    ]


def test_fact_checker_llm_failure_skips_additional_research_and_reports_limitation() -> None:
    """FactChecker LLM errors must not trigger additional_research and must warn in report."""

    def failing_fact_check_llm(_schema, _prompt):
        raise RuntimeError("Fact-checker model rate limited")

    failing_fc = FactCheckerAgent(
        llm=MockChatModel(structured_responder=failing_fact_check_llm)
    )
    workflow = build_research_workflow(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
        fact_checker=failing_fc,
    )

    final_state = run_research(
        research_topic="Generative AI in Software Engineering",
        max_subtopics=2,
        max_research_iterations=2,
        workflow=workflow,
    )

    assert final_state["status"] == "completed"
    assert final_state["fact_check_failed"] is True
    assert final_state["research_iteration"] == 0
    assert "additional_research" not in final_state["stage_history"]
    assert final_state["stage_history"] == [
        "initialized",
        "planner",
        "coordinator_research",
        "analyst",
        "fact_checker",
        "report_writer",
    ]
    assert any("Fact-checker model rate limited" in err for err in final_state["errors"])

    report = final_state["final_report"]
    assert report is not None
    assert "could not be completed" in report.executive_summary.lower()
    assert "could not be completed" in report.markdown_content.lower()
    assert any("fact verification could not be completed" in lim.lower() for lim in report.limitations)
