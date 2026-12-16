"""Unit tests for deterministic LangGraph routing functions."""

from __future__ import annotations

from agents.analyst import AnalysisAgent
from agents.coordinator import CoordinatorAgent
from agents.fact_checker import FactCheckerAgent
from agents.planner import ResearchPlannerAgent
from agents.report_writer import ReportWriterAgent
from agents.researcher import ResearchAgent, ResearchFinding
from graph.routing import (
    ROUTE_ADDITIONAL_RESEARCH,
    ROUTE_ANALYST,
    ROUTE_END,
    ROUTE_ERROR_END,
    ROUTE_FACT_CHECKER,
    ROUTE_PLANNER,
    ROUTE_REPORT_WRITER,
    ROUTE_RESEARCH,
    next_workflow_step,
    route_after_analysis,
    route_after_fact_check,
    route_after_planning,
    route_after_report,
    route_after_research,
    route_after_start,
)
from graph.state import (
    AnalysisResult,
    FactCheckResult,
    FinalReport,
    ResearchPlan,
    SubtopicPlan,
    create_initial_state,
)
from services.llm_provider import MockChatModel
from tools.source_extractor import SourceMetadata
from tools.web_search import MockSearchProvider


def _sample_source() -> SourceMetadata:
    return SourceMetadata(
        source_id="S1",
        title="AI Testing Survey",
        url="https://research.example.org/ai-testing",
        publisher="research.example.org",
        published_date="2026-03-01",
        retrieved_info="Controlled studies report productivity gains alongside review overhead.",
        subtopic="Testing",
    )


def test_normal_execution_sequence_with_real_agent_state_updates() -> None:
    """Routing decisions should match actual state updates produced by all agents."""
    state = create_initial_state(
        research_topic="Generative AI in Software Engineering",
        max_subtopics=2,
        max_research_iterations=1,
    )
    assert next_workflow_step(state) == ROUTE_PLANNER
    assert route_after_start(state) == ROUTE_PLANNER

    # Planner update
    planner = ResearchPlannerAgent(llm=MockChatModel())
    plan_out = planner.run(
        research_topic=state["research_topic"],
        max_subtopics=state["max_subtopics"],
    )
    state["research_plan"] = plan_out.plan
    state["subtopics"] = plan_out.subtopics
    state["current_stage"] = "planner"
    state["status"] = "planning"
    assert next_workflow_step(state) == ROUTE_RESEARCH
    assert route_after_planning(state) == ROUTE_RESEARCH

    # Coordinator + Researcher update
    coordinator = CoordinatorAgent(
        research_agent=ResearchAgent(llm=MockChatModel(), search_provider=MockSearchProvider())
    )
    coord_update = coordinator.run_on_state(state)
    state["research_outputs"] = coord_update["research_outputs"]
    state["sources"] = coord_update["sources"]
    state["findings"] = coord_update["findings"]
    state["status"] = coord_update["status"]
    state["current_stage"] = coord_update["current_stage"]
    assert next_workflow_step(state) == ROUTE_ANALYST
    assert route_after_research(state) == ROUTE_ANALYST

    # Analyst update
    analyst = AnalysisAgent(llm=MockChatModel())
    analyst_update = analyst.run_on_state(state)
    state["analysis"] = analyst_update["analysis"]
    state["status"] = analyst_update["status"]
    state["current_stage"] = analyst_update["current_stage"]
    assert next_workflow_step(state) == ROUTE_FACT_CHECKER
    assert route_after_analysis(state) == ROUTE_FACT_CHECKER

    # Fact-Checker update (simulate sufficient evidence)
    state["fact_checks"] = FactCheckResult(insufficient_evidence=False)
    state["needs_additional_research"] = False
    state["status"] = "fact_checking"
    state["current_stage"] = "fact_checker"
    assert next_workflow_step(state) == ROUTE_REPORT_WRITER
    assert route_after_fact_check(state) == ROUTE_REPORT_WRITER

    # Report Writer update
    writer = ReportWriterAgent(llm=MockChatModel())
    writer_update = writer.run_on_state(state)
    state["final_report"] = writer_update["final_report"]
    state["status"] = writer_update["status"]
    state["current_stage"] = writer_update["current_stage"]
    assert next_workflow_step(state) == ROUTE_END
    assert route_after_report(state) == ROUTE_END


def test_additional_research_routing_and_max_iteration_guard() -> None:
    """Fact-checker insufficient evidence routes to additional_research until max iterations."""
    state = create_initial_state(
        research_topic="AI Code Review",
        max_research_iterations=2,
    )
    state["fact_checks"] = FactCheckResult(
        insufficient_evidence=True,
        followup_queries=["ai code review empirical defect rates"],
    )
    state["needs_additional_research"] = True
    state["additional_queries"] = ["ai code review empirical defect rates"]

    # Iteration 0 < 2 -> route to additional research
    state["research_iteration"] = 0
    assert route_after_fact_check(state) == ROUTE_ADDITIONAL_RESEARCH

    # Iteration 1 < 2 -> still allowed
    state["research_iteration"] = 1
    assert route_after_fact_check(state) == ROUTE_ADDITIONAL_RESEARCH

    # Iteration 2 >= 2 -> hard stop, proceed to report writer
    state["research_iteration"] = 2
    assert route_after_fact_check(state) == ROUTE_REPORT_WRITER

    # Even if iteration < max, missing follow-up queries must not loop uselessly
    state["research_iteration"] = 0
    state["additional_queries"] = []
    state["fact_checks"] = FactCheckResult(insufficient_evidence=True, followup_queries=[])
    assert route_after_fact_check(state) == ROUTE_REPORT_WRITER


def test_fact_checker_real_mock_output_triggers_additional_research_then_stops() -> None:
    """Integration check with FactCheckerAgent.run_on_state() and iteration limit."""
    state = create_initial_state(research_topic="AI Testing", max_research_iterations=1)
    state["sources"] = [_sample_source()]  # Only 1 source -> FactChecker flags insufficient
    state["findings"] = [
        ResearchFinding(
            subtopic="Testing",
            summary="Quantum computing removes all software bugs.",
            source_ids=["S1"],
        )
    ]

    fc_update = FactCheckerAgent(llm=MockChatModel()).run_on_state(state)
    state["fact_checks"] = fc_update["fact_checks"]
    state["needs_additional_research"] = fc_update["needs_additional_research"]
    state["additional_queries"] = fc_update["additional_queries"]
    state["status"] = fc_update["status"]

    assert route_after_fact_check(state) == ROUTE_ADDITIONAL_RESEARCH

    state["research_iteration"] = 1
    assert route_after_fact_check(state) == ROUTE_REPORT_WRITER


def test_fact_checker_failure_skips_additional_research() -> None:
    """Fact-checker execution failures must route to report_writer, not additional_research."""
    state = create_initial_state(research_topic="AI Testing", max_research_iterations=2)
    state["research_iteration"] = 0
    state["fact_check_failed"] = True
    # Even if stale flags existed, fact_check_failed must stop an unnecessary research loop
    state["needs_additional_research"] = True
    state["additional_queries"] = ["stale query"]
    state["fact_checks"] = FactCheckResult(insufficient_evidence=False, followup_queries=[])

    assert route_after_fact_check(state) == ROUTE_REPORT_WRITER


def test_missing_or_invalid_state_routes_to_error_end() -> None:
    """Invalid topics, missing plans, or empty subtopic queries must terminate at error_end."""
    bad_state = create_initial_state(research_topic="Valid Topic")
    bad_state["research_topic"] = " "
    assert route_after_start(bad_state) == ROUTE_ERROR_END

    bad_subtopics = create_initial_state(research_topic="Valid Topic")
    bad_subtopics["max_subtopics"] = 0
    assert route_after_start(bad_subtopics) == ROUTE_ERROR_END

    missing_plan = create_initial_state(research_topic="Valid Topic")
    assert route_after_planning(missing_plan) == ROUTE_ERROR_END

    empty_queries_plan = create_initial_state(research_topic="Valid Topic")
    empty_queries_plan["research_plan"] = ResearchPlan(
        objective="Test",
        subtopics=[SubtopicPlan(title="Subtopic", search_queries=["  "])],
    )
    assert route_after_planning(empty_queries_plan) == ROUTE_ERROR_END


def test_empty_research_results_degrade_to_report_writer_unless_failed() -> None:
    """Empty non-failed research degrades to report_writer; failed empty research terminates."""
    empty_ok = create_initial_state(research_topic="Niche Topic")
    empty_ok["status"] = "researching"
    empty_ok["sources"] = []
    empty_ok["findings"] = []
    assert route_after_research(empty_ok) == ROUTE_REPORT_WRITER

    sources_only = create_initial_state(research_topic="Partial Topic")
    sources_only["status"] = "researching"
    sources_only["sources"] = [_sample_source()]
    sources_only["findings"] = []
    assert route_after_research(sources_only) == ROUTE_REPORT_WRITER

    total_fail = create_initial_state(research_topic="Broken Topic")
    total_fail["status"] = "failed"
    total_fail["sources"] = []
    total_fail["findings"] = []
    assert route_after_research(total_fail) == ROUTE_ERROR_END


def test_error_termination_across_stages() -> None:
    """Any stage with status='failed' or missing final_report must route to error_end."""
    failed_state = create_initial_state(research_topic="Failure Case")
    failed_state["status"] = "failed"

    assert route_after_start(failed_state) == ROUTE_ERROR_END
    assert route_after_planning(failed_state) == ROUTE_ERROR_END
    assert route_after_analysis(failed_state) == ROUTE_ERROR_END
    assert route_after_fact_check(failed_state) == ROUTE_ERROR_END
    assert route_after_report(failed_state) == ROUTE_ERROR_END

    no_report = create_initial_state(research_topic="Missing Report")
    no_report["status"] = "completed"
    no_report["final_report"] = None
    assert route_after_report(no_report) == ROUTE_ERROR_END


def test_successful_report_routing() -> None:
    """Completed state with a valid FinalReport must route to end."""
    done = create_initial_state(research_topic="Completed Topic")
    done["status"] = "completed"
    done["analysis"] = AnalysisResult(themes=["Theme [S1]"])
    done["final_report"] = FinalReport(
        title="Completed Topic Report",
        executive_summary="Executive summary.",
        markdown_content="# Report\n\nBody [S1].",
        cited_source_ids=["S1"],
    )
    assert route_after_report(done) == ROUTE_END
