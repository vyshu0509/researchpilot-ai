"""Unit tests for the Research Planner Agent."""

import pytest

from agents.planner import LLMResearchPlan, PlannerOutput, ResearchPlannerAgent
from graph.state import ResearchPlan, SubtopicPlan
from prompts.planner_prompt import build_planner_messages
from services.llm_provider import MockChatModel


def test_planner_prompt_includes_topic_depth_and_limits() -> None:
    """build_planner_messages should include topic, requirements, depth, and subtopic limit."""
    messages = build_planner_messages(
        research_topic="Generative AI in Software Engineering",
        user_requirements="Focus on testing and productivity",
        research_depth="Detailed",
        max_subtopics=5,
    )

    assert messages[0][0] == "system"
    assert "max_subtopics" in messages[0][1]
    assert "Generative AI in Software Engineering" in messages[1][1]
    assert "Focus on testing and productivity" in messages[1][1]
    assert "Detailed" in messages[1][1]
    assert "5" in messages[1][1]


def test_planner_runs_in_mock_mode_and_scales_by_depth() -> None:
    """Mock Mode should produce non-overlapping subtopics scaled by depth and max_subtopics."""
    agent = ResearchPlannerAgent(llm=MockChatModel())

    basic_out = agent.run(
        research_topic="AI in Software Engineering",
        research_depth="Basic",
        max_subtopics=3,
    )
    detailed_out = agent.run(
        research_topic="AI in Software Engineering",
        research_depth="Detailed",
        max_subtopics=5,
    )

    assert isinstance(basic_out, PlannerOutput)
    assert isinstance(basic_out.plan, ResearchPlan)
    assert len(basic_out.subtopics) == 3
    assert len(basic_out.search_queries) == 3  # 1 query per subtopic for Basic
    assert basic_out.errors == []

    assert len(detailed_out.subtopics) == 5
    assert len(detailed_out.search_queries) == 15  # 3 queries per subtopic for Detailed


def test_planner_deduplicates_subtopics_queries_and_caps_count() -> None:
    """Duplicate subtopics/queries should be removed and excess subtopics capped with warnings."""

    def custom_planner_responder(_schema, _prompt):
        return LLMResearchPlan(
            objective="Analyze AI code assistants",
            approach="Structured multi-angle review",
            subtopics=[
                SubtopicPlan(
                    title="Developer Productivity",
                    rationale="Measures speed gains",
                    search_queries=["ai coding productivity", "ai coding benchmarks"],
                ),
                SubtopicPlan(
                    title="developer productivity",  # Duplicate (different case)
                    rationale="Duplicate angle",
                    search_queries=["duplicate query"],
                ),
                SubtopicPlan(
                    title="Automated Testing",
                    rationale="Covers QA workflows",
                    search_queries=["ai coding productivity", "llm unit test generation"],
                ),
                SubtopicPlan(
                    title="Employment Trends",
                    rationale="Covers workforce impact",
                    search_queries=[],  # Should receive fallback query if kept
                ),
                SubtopicPlan(
                    title="Extra Subtopic Beyond Cap",
                    rationale="Should be capped out",
                    search_queries=["extra query"],
                ),
            ],
        )

    agent = ResearchPlannerAgent(llm=MockChatModel(structured_responder=custom_planner_responder))
    out = agent.run(research_topic="AI Code Assistants", max_subtopics=3)

    assert [s.title for s in out.subtopics] == [
        "Developer Productivity",
        "Automated Testing",
        "Employment Trends",
    ]
    assert out.subtopics[1].search_queries == ["llm unit test generation"]
    assert out.subtopics[2].search_queries == ["AI Code Assistants Employment Trends"]
    assert any("duplicate subtopic" in w.lower() for w in out.warnings)
    assert any("capped subtopics" in w.lower() for w in out.warnings)


def test_planner_handles_llm_failure_with_safe_fallback() -> None:
    """If the LLM fails, planner should record the error and return a usable fallback plan."""

    def broken_responder(_schema, _prompt):
        raise RuntimeError("LLM timeout")

    agent = ResearchPlannerAgent(llm=MockChatModel(structured_responder=broken_responder))
    out = agent.run(research_topic="Cloud Native Security", max_subtopics=4)

    assert len(out.errors) == 1
    assert "LLM timeout" in out.errors[0]
    assert len(out.subtopics) == 1
    assert len(out.search_queries) == 1
    assert out.plan.objective


def test_planner_validates_inputs() -> None:
    """Empty topic or out-of-range max_subtopics should raise ValueError."""
    agent = ResearchPlannerAgent(llm=MockChatModel())

    with pytest.raises(ValueError, match="research_topic"):
        agent.run(research_topic="  ")

    with pytest.raises(ValueError, match="max_subtopics"):
        agent.run(research_topic="AI Testing", max_subtopics=0)

    with pytest.raises(ValueError, match="max_subtopics"):
        agent.run(research_topic="AI Testing", max_subtopics=10)
