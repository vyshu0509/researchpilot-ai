"""Unit tests for the shared LangGraph ResearchState and Pydantic state schemas."""

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.researcher import ResearchFinding
from graph.state import (
    ClaimVerification,
    FactCheckResult,
    FinalReport,
    ResearchPlan,
    ResearchState,
    SubtopicPlan,
    create_initial_state,
)
from tools.source_extractor import SourceMetadata


def test_create_initial_state_sets_defaults_and_trims_inputs() -> None:
    """create_initial_state should validate inputs and populate default state values."""
    state = create_initial_state(research_topic="  AI in Software Engineering  ")

    assert state["research_topic"] == "AI in Software Engineering"
    assert state["user_requirements"] == ""
    assert state["research_depth"] == "Standard"
    assert state["max_subtopics"] == 4
    assert state["max_research_iterations"] == 1
    assert state["research_plan"] is None
    assert state["subtopics"] == []
    assert state["search_queries"] == []
    assert state["research_outputs"] == []
    assert state["sources"] == []
    assert state["findings"] == []
    assert state["analysis"] is None
    assert state["fact_checks"] is None
    assert state["research_iteration"] == 0
    assert state["needs_additional_research"] is False
    assert state["additional_queries"] == []
    assert state["status"] == "pending"
    assert state["current_stage"] == "initialized"
    assert state["stage_history"] == ["initialized"]
    assert state["errors"] == []
    assert state["warnings"] == []
    assert state["final_report"] is None


def test_create_initial_state_accepts_optional_parameters() -> None:
    """Optional configuration parameters should override defaults cleanly."""
    state = create_initial_state(
        research_topic="Generative AI testing",
        user_requirements="  Focus on unit testing and CI pipelines  ",
        research_depth="Detailed",
        max_subtopics=5,
        max_research_iterations=2,
    )

    assert state["user_requirements"] == "Focus on unit testing and CI pipelines"
    assert state["research_depth"] == "Detailed"
    assert state["max_subtopics"] == 5
    assert state["max_research_iterations"] == 2


def test_state_validation_rejects_invalid_inputs() -> None:
    """Pydantic validators should reject empty topics, bad depths, and out-of-range counts."""
    with pytest.raises(ValidationError):
        create_initial_state(research_topic="  ")

    with pytest.raises(ValidationError):
        create_initial_state(research_topic="AI testing", research_depth="UltraDeep")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        create_initial_state(research_topic="AI testing", max_subtopics=0)

    with pytest.raises(ValidationError):
        SubtopicPlan(title="   ")

    with pytest.raises(ValidationError):
        ClaimVerification(claim="Unsupported claim", status="Definitely True")  # type: ignore[arg-type]


def test_state_compatible_with_langgraph_state_graph_and_reducers() -> None:
    """ResearchState should compile in LangGraph StateGraph and merge node updates cleanly."""

    def planner_node(state: ResearchState) -> dict:
        plan = ResearchPlan(
            objective=f"Investigate {state['research_topic']}",
            subtopics=[SubtopicPlan(title="Automated Testing", search_queries=["ai testing"])],
        )
        return {
            "research_plan": plan,
            "subtopics": plan.subtopics,
            "search_queries": ["ai testing", "llm code review"],
            "status": "planning",
            "current_stage": "planner",
            "stage_history": ["planner"],
        }

    def research_branch_a(_state: ResearchState) -> dict:
        return {
            "search_queries": ["ai testing", "mutation testing ai"],
            "sources": [
                SourceMetadata(
                    source_id="S1",
                    title="Survey A",
                    url="https://example.org/a",
                    publisher="example.org",
                    retrieved_info="Evidence from source A.",
                    subtopic="Automated Testing",
                )
            ],
            "findings": [
                ResearchFinding(
                    subtopic="Automated Testing",
                    summary="Finding A",
                    source_ids=["S1"],
                )
            ],
            "stage_history": ["research_a"],
        }

    def research_branch_b(_state: ResearchState) -> dict:
        return {
            "sources": [
                SourceMetadata(
                    source_id="S1",
                    title="Duplicate URL",
                    url="https://example.org/a",
                    publisher="example.org",
                    retrieved_info="Duplicate URL should be deduplicated.",
                    subtopic="Automated Testing",
                ),
                SourceMetadata(
                    source_id="S2",
                    title="Study B",
                    url="https://example.edu/b",
                    publisher="example.edu",
                    retrieved_info="Evidence from source B.",
                    subtopic="Automated Testing",
                ),
            ],
            "findings": [
                ResearchFinding(
                    subtopic="Automated Testing",
                    summary="Finding B",
                    source_ids=["S2"],
                )
            ],
            "warnings": ["Limited benchmark data"],
            "stage_history": ["research_b"],
        }

    def finalize_node(_state: ResearchState) -> dict:
        return {
            "fact_checks": FactCheckResult(
                claim_checks=[
                    ClaimVerification(
                        claim="AI assists unit test generation.",
                        status="Supported by sources",
                        supporting_source_ids=["S1"],
                    )
                ]
            ),
            "final_report": FinalReport(
                title="AI in Automated Testing",
                executive_summary="Summary of findings.",
                markdown_content="# AI in Automated Testing\n\nReport body [S1][S2].",
                cited_source_ids=["S1", "S2"],
            ),
            "status": "completed",
            "current_stage": "report_writer",
            "stage_history": ["report_writer"],
        }

    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner_node)
    builder.add_node("branch_a", research_branch_a)
    builder.add_node("branch_b", research_branch_b)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "branch_a")
    builder.add_edge("planner", "branch_b")
    builder.add_edge("branch_a", "finalize")
    builder.add_edge("branch_b", "finalize")
    builder.add_edge("finalize", END)

    graph = builder.compile()
    result = graph.invoke(create_initial_state("AI in Software Engineering"))

    assert result["status"] == "completed"
    assert result["research_plan"] is not None
    assert len(result["sources"]) == 2
    assert {s.url for s in result["sources"]} == {"https://example.org/a", "https://example.edu/b"}
    assert len(result["findings"]) == 2
    assert result["search_queries"] == ["ai testing", "llm code review", "mutation testing ai"]
    assert result["warnings"] == ["Limited benchmark data"]
    assert result["errors"] == []
    assert result["final_report"] is not None
    assert "initialized" in result["stage_history"]
    assert "report_writer" in result["stage_history"]


def test_merge_findings_deduplicates_verbatim_repeats_while_keeping_distinct_perspectives() -> None:
    """_merge_findings must drop identical summary+source duplicates without losing distinct claims from the same source."""
    from graph.state import _merge_findings

    f1 = ResearchFinding(
        subtopic="Velocity",
        summary="Deployment frequency increased by 35% in large orgs.",
        source_ids=["S1"],
    )
    f1_duplicate = ResearchFinding(
        subtopic="Follow-up Verification Round 1",
        summary="  Deployment   frequency increased by 35% in large orgs. ",
        source_ids=["S1"],
    )
    f2_distinct_perspective = ResearchFinding(
        subtopic="Velocity",
        summary="Same source S1 also warns onboarding latency worsened in small teams.",
        source_ids=["S1"],
    )

    merged = _merge_findings([f1], [f1_duplicate, f2_distinct_perspective])
    assert len(merged) == 2
    assert merged[0].summary == f1.summary
    assert merged[1].summary == f2_distinct_perspective.summary

    other_planned_subtopic = ResearchFinding(
        subtopic="Quality",
        summary=f1.summary,
        source_ids=["S1"],
    )
    merged_cross = _merge_findings([f1], [other_planned_subtopic])
    assert len(merged_cross) == 2
