"""Unit tests for the Coordinator Agent."""

from __future__ import annotations

import pytest

from agents.coordinator import CoordinatorAgent, CoordinatorResult
from agents.researcher import ResearchAgent, ResearchFinding, ResearchOutput
from graph.state import ResearchPlan, SubtopicPlan, create_initial_state
from services.llm_provider import MockChatModel
from tools.source_extractor import SourceMetadata
from tools.web_search import MockSearchProvider


def test_create_tasks_assigns_ids_and_pending_status() -> None:
    """create_tasks should produce one pending ResearchTask per planned subtopic."""
    plan = ResearchPlan(
        objective="Evaluate AI in Software Engineering",
        subtopics=[
            SubtopicPlan(title="Automated Testing", search_queries=["ai testing"]),
            SubtopicPlan(title="Developer Productivity", search_queries=["ai productivity"]),
        ],
    )
    coordinator = CoordinatorAgent(
        research_agent=ResearchAgent(llm=MockChatModel(), search_provider=MockSearchProvider())
    )

    tasks = coordinator.create_tasks(plan)
    assert len(tasks) == 2
    assert tasks[0].task_id == "T1"
    assert tasks[0].subtopic == "Automated Testing"
    assert tasks[0].queries == ["ai testing"]
    assert tasks[0].status == "pending"
    assert tasks[1].task_id == "T2"
    assert tasks[1].status == "pending"


def test_execute_plan_runs_multiple_subtopics_in_mock_mode() -> None:
    """Coordinator should execute all subtopics, assign unique Source IDs, and keep citations traceable."""
    plan = ResearchPlan(
        objective="Evaluate AI in Software Engineering",
        subtopics=[
            SubtopicPlan(title="Automated Testing", search_queries=["ai automated testing"]),
            SubtopicPlan(title="Developer Productivity", search_queries=["ai developer productivity"]),
        ],
    )
    coordinator = CoordinatorAgent(
        research_agent=ResearchAgent(llm=MockChatModel(), search_provider=MockSearchProvider())
    )

    result = coordinator.execute_plan(plan)
    assert isinstance(result, CoordinatorResult)
    assert result.completed_count == 2
    assert result.failed_count == 0
    assert len(result.research_outputs) == 2
    assert [s.source_id for s in result.sources] == ["S1", "S2", "S3", "S4"]
    assert len(result.findings) == 4
    valid_ids = {s.source_id for s in result.sources}
    for finding in result.findings:
        assert all(sid in valid_ids for sid in finding.source_ids)


def test_execute_plan_deduplicates_shared_urls_and_remaps_citations() -> None:
    """If two subtopics retrieve the same URL, Coordinator should deduplicate and remap IDs."""

    class SharedUrlResearchAgent:
        def run(self, subtopic: str, queries: list[str], **_kwargs) -> ResearchOutput:
            shared = SourceMetadata(
                source_id="S1",
                title="Shared Industry Report",
                url="https://example.org/shared-report",
                publisher="example.org",
                retrieved_info="Shared evidence.",
                subtopic=subtopic,
            )
            unique = SourceMetadata(
                source_id="S2",
                title=f"{subtopic} Paper",
                url=f"https://example.edu/{subtopic.lower().replace(' ', '-')}",
                publisher="example.edu",
                retrieved_info=f"Specific evidence for {subtopic}.",
                subtopic=subtopic,
            )
            return ResearchOutput(
                subtopic=subtopic,
                queries_executed=queries,
                sources=[shared, unique],
                findings=[
                    ResearchFinding(
                        subtopic=subtopic,
                        summary=f"Claim citing shared and unique for {subtopic}",
                        source_ids=["S1", "S2"],
                    )
                ],
            )

    plan = ResearchPlan(
        objective="Cross-topic synthesis",
        subtopics=[
            SubtopicPlan(title="Topic Alpha", search_queries=["q1"]),
            SubtopicPlan(title="Topic Beta", search_queries=["q2"]),
        ],
    )
    coordinator = CoordinatorAgent(research_agent=SharedUrlResearchAgent())  # type: ignore[arg-type]
    result = coordinator.execute_plan(plan)

    assert len(result.sources) == 3  # Shared URL counted once
    assert [s.source_id for s in result.sources] == ["S1", "S2", "S3"]
    assert result.findings[0].source_ids == ["S1", "S2"]
    assert result.findings[1].source_ids == ["S1", "S3"]


def test_coordinator_isolates_individual_task_failures() -> None:
    """A permanent failure in one task must not stop remaining subtopic tasks."""

    class PartialFailResearchAgent:
        def run(self, subtopic: str, queries: list[str], **_kwargs) -> ResearchOutput:
            if subtopic == "Failing Subtopic":
                raise RuntimeError("Upstream search crashed")
            src = SourceMetadata(
                source_id="S1",
                title="Healthy Source",
                url="https://example.org/healthy",
                publisher="example.org",
                retrieved_info="Valid evidence.",
                subtopic=subtopic,
            )
            return ResearchOutput(
                subtopic=subtopic,
                queries_executed=queries,
                sources=[src],
                findings=[
                    ResearchFinding(
                        subtopic=subtopic,
                        summary="Healthy finding.",
                        source_ids=["S1"],
                    )
                ],
            )

    plan = ResearchPlan(
        objective="Resilience test",
        subtopics=[
            SubtopicPlan(title="Failing Subtopic", search_queries=["fail query"]),
            SubtopicPlan(title="Healthy Subtopic", search_queries=["good query"]),
        ],
    )
    coordinator = CoordinatorAgent(
        research_agent=PartialFailResearchAgent(),  # type: ignore[arg-type]
        max_retries=1,
    )
    result = coordinator.execute_plan(plan)

    assert result.completed_count == 1
    assert result.failed_count == 1
    assert result.tasks[0].status == "failed"
    assert result.tasks[0].attempts == 2  # 1 initial + 1 retry
    assert result.tasks[1].status == "completed"
    assert result.tasks[1].attempts == 1
    assert len(result.sources) == 1
    assert any("Failing Subtopic" in err for err in result.errors)


def test_coordinator_retries_transient_failure_and_succeeds() -> None:
    """Transient failure on attempt 1 should succeed on retry without failing the task."""

    class FlakyResearchAgent:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, subtopic: str, queries: list[str], **_kwargs) -> ResearchOutput:
            self.calls += 1
            if self.calls == 1:
                return ResearchOutput(
                    subtopic=subtopic,
                    queries_executed=queries,
                    sources=[],
                    findings=[],
                    errors=["Temporary 429 rate limit"],
                )
            src = SourceMetadata(
                source_id="S1",
                title="Recovered Source",
                url="https://example.org/recovered",
                publisher="example.org",
                retrieved_info="Recovered evidence.",
                subtopic=subtopic,
            )
            return ResearchOutput(
                subtopic=subtopic,
                queries_executed=queries,
                sources=[src],
                findings=[
                    ResearchFinding(
                        subtopic=subtopic,
                        summary="Recovered finding.",
                        source_ids=["S1"],
                    )
                ],
            )

    plan = ResearchPlan(
        objective="Retry test",
        subtopics=[SubtopicPlan(title="Testing", search_queries=["q1"])],
    )
    coordinator = CoordinatorAgent(
        research_agent=FlakyResearchAgent(),  # type: ignore[arg-type]
        max_retries=1,
    )
    result = coordinator.execute_plan(plan)

    assert result.completed_count == 1
    assert result.failed_count == 0
    assert result.tasks[0].status == "completed"
    assert result.tasks[0].attempts == 2
    assert result.errors == []
    assert len(result.sources) == 1


def test_coordinator_handles_empty_research_plan() -> None:
    """An empty ResearchPlan should return a clean warning and zero tasks."""
    coordinator = CoordinatorAgent(
        research_agent=ResearchAgent(llm=MockChatModel(), search_provider=MockSearchProvider())
    )
    empty_plan = ResearchPlan(objective="Empty plan", subtopics=[])

    result = coordinator.execute_plan(empty_plan)
    assert result.tasks == []
    assert result.research_outputs == []
    assert result.sources == []
    assert result.completed_count == 0
    assert result.failed_count == 0
    assert any("no subtopics" in w.lower() for w in result.warnings)


def test_coordinator_run_on_state_updates_research_state() -> None:
    """run_on_state should return partial updates matching ResearchState structure."""
    state = create_initial_state(research_topic="AI Software Testing")
    state["research_plan"] = ResearchPlan(
        objective="Investigate AI testing",
        subtopics=[
            SubtopicPlan(title="Unit Test Generation", search_queries=["ai unit tests"]),
        ],
    )

    coordinator = CoordinatorAgent(
        research_agent=ResearchAgent(llm=MockChatModel(), search_provider=MockSearchProvider())
    )
    update = coordinator.run_on_state(state)

    assert update["status"] == "researching"
    assert update["current_stage"] == "coordinator_research"
    assert update["stage_history"] == ["coordinator_research"]
    assert len(update["research_outputs"]) == 1
    assert len(update["sources"]) == 2
    assert len(update["findings"]) == 2
    assert update["errors"] == []


def test_coordinator_validates_configuration() -> None:
    """Invalid retry or max_results configuration should raise ValueError."""
    agent = ResearchAgent(llm=MockChatModel(), search_provider=MockSearchProvider())
    with pytest.raises(ValueError, match="max_retries"):
        CoordinatorAgent(research_agent=agent, max_retries=-1)
    with pytest.raises(ValueError, match="max_results_per_query"):
        CoordinatorAgent(research_agent=agent, max_results_per_query=0)


def test_coordinator_deduplicates_identical_subtopic_findings_preserving_perspectives() -> None:
    """Coordinator should merge identical intra-subtopic summaries while keeping distinct perspectives on the same source."""

    class MultiPerspectiveAgent:
        def run(self, subtopic: str, queries: list[str], **_kwargs) -> ResearchOutput:
            src = SourceMetadata(
                source_id="S1",
                title="Shared Report",
                url="https://example.org/shared",
                publisher="example.org",
                retrieved_info="Evidence.",
                subtopic=subtopic,
            )
            return ResearchOutput(
                subtopic=subtopic,
                queries_executed=queries,
                sources=[src],
                findings=[
                    ResearchFinding(
                        subtopic=subtopic,
                        summary="Identical repeated summary.",
                        source_ids=["S1"],
                    ),
                    ResearchFinding(
                        subtopic=subtopic,
                        summary="  identical repeated   summary. ",
                        source_ids=["S1"],
                    ),
                    ResearchFinding(
                        subtopic=subtopic,
                        summary="Distinct opposing nuance backed by the same source.",
                        source_ids=["S1"],
                    ),
                ],
            )

    plan = ResearchPlan(
        objective="Deduplication test",
        subtopics=[SubtopicPlan(title="Trade-offs", search_queries=["q1"])],
    )
    coordinator = CoordinatorAgent(research_agent=MultiPerspectiveAgent())  # type: ignore[arg-type]
    res = coordinator.execute_plan(plan)

    assert len(res.findings) == 2
    assert res.findings[0].summary == "Identical repeated summary."
    assert res.findings[1].summary == "Distinct opposing nuance backed by the same source."
