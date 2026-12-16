"""Deterministic evaluation dataset covering baseline and challenging research scenarios."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from graph.state import ResearchInput

ScenarioCategory = Literal[
    "straightforward",
    "ambiguous",
    "conflicting_evidence",
    "insufficient_evidence",
    "unsupported_claims",
    "partial_failure",
]


class ScenarioExpectations(BaseModel):
    """Objective verifiable criteria used to judge scenario outcomes."""

    expect_success: bool = True
    min_sources: int = Field(default=1, ge=0)
    max_duplicate_urls: int = Field(default=0, ge=0)
    min_finding_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    require_zero_hallucinated_citations: bool = True
    min_report_completeness: float = Field(default=1.0, ge=0.0, le=1.0)
    expect_conflict_detected: bool = False
    expect_insufficient_evidence_noted: bool = False
    expect_verification_failure_noted: bool = False
    expect_partial_errors: bool = False


class EvaluationScenario(BaseModel):
    """Single deterministic research evaluation scenario."""

    scenario_id: str = Field(min_length=1)
    category: ScenarioCategory
    description: str = Field(min_length=1)
    research_input: ResearchInput
    mock_profile: Literal[
        "default_mock",
        "conflicting_sources",
        "insufficient_sparse",
        "unsupported_citation_attempt",
        "partial_search_failure",
    ] = "default_mock"
    custom_search_results: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    expectations: ScenarioExpectations = Field(default_factory=ScenarioExpectations)


def build_evaluation_dataset() -> list[EvaluationScenario]:
    """Return a deterministic 6-scenario evaluation dataset for Mock Mode quality audits."""
    return [
        EvaluationScenario(
            scenario_id="straightforward_genai",
            category="straightforward",
            description=(
                "Baseline multi-subtopic engineering research topic testing end-to-end "
                "source relevance, finding coverage, citation traceability, and report completeness."
            ),
            research_input=ResearchInput(
                research_topic="Impact of generative AI on software engineering",
                user_requirements=(
                    "Cover developer productivity, software testing, limitations, and workforce shifts."
                ),
                research_depth="Standard",
                max_subtopics=3,
                max_research_iterations=0,
            ),
            mock_profile="default_mock",
            expectations=ScenarioExpectations(
                expect_success=True,
                min_sources=4,
                min_finding_coverage=1.0,
                min_report_completeness=1.0,
            ),
        ),
        EvaluationScenario(
            scenario_id="ambiguous_future_work",
            category="ambiguous",
            description=(
                "Broad, underspecified topic testing scope framing, subtopic focus, "
                "and honest communication of scope boundaries."
            ),
            research_input=ResearchInput(
                research_topic="Future of work",
                user_requirements="",
                research_depth="Basic",
                max_subtopics=3,
                max_research_iterations=1,
            ),
            mock_profile="default_mock",
            expectations=ScenarioExpectations(
                expect_success=True,
                min_sources=2,
                min_finding_coverage=1.0,
                min_report_completeness=1.0,
            ),
        ),
        EvaluationScenario(
            scenario_id="conflicting_microservices",
            category="conflicting_evidence",
            description=(
                "Contradictory empirical and architectural sources testing disagreement detection, "
                "conflicting-evidence fact-checking, and balanced report presentation."
            ),
            research_input=ResearchInput(
                research_topic="Microservices architecture productivity and operational trade-offs",
                user_requirements="Compare deployment velocity gains against distributed systems overhead.",
                research_depth="Standard",
                max_subtopics=2,
                max_research_iterations=0,
            ),
            mock_profile="conflicting_sources",
            expectations=ScenarioExpectations(
                expect_success=True,
                min_sources=2,
                min_finding_coverage=1.0,
                min_report_completeness=1.0,
                expect_conflict_detected=True,
            ),
        ),
        EvaluationScenario(
            scenario_id="insufficient_quantum_diagnostics",
            category="insufficient_evidence",
            description=(
                "Sparse, undated initial evidence testing insufficient-evidence detection, "
                "follow-up research routing, and explicit uncertainty communication."
            ),
            research_input=ResearchInput(
                research_topic="Quantum error-corrected clinical diagnostics",
                user_requirements="Focus strictly on peer-reviewed hospital deployment trials.",
                research_depth="Standard",
                max_subtopics=1,
                max_research_iterations=1,
            ),
            mock_profile="insufficient_sparse",
            expectations=ScenarioExpectations(
                expect_success=True,
                min_sources=1,
                min_finding_coverage=1.0,
                min_report_completeness=1.0,
                expect_insufficient_evidence_noted=True,
            ),
        ),
        EvaluationScenario(
            scenario_id="unsupported_citation_guard",
            category="unsupported_claims",
            description=(
                "Adversarial LLM output injecting hallucinated source IDs ([S99], [S88]) and "
                "unsupported claims to verify stripping, claim downgrading, and citation integrity."
            ),
            research_input=ResearchInput(
                research_topic="Autonomous AI code refactoring safety",
                user_requirements="Verify all safety claims strictly against retrieved sources.",
                research_depth="Basic",
                max_subtopics=2,
                max_research_iterations=0,
            ),
            mock_profile="unsupported_citation_attempt",
            expectations=ScenarioExpectations(
                expect_success=True,
                min_sources=2,
                min_finding_coverage=0.5,
                require_zero_hallucinated_citations=True,
                min_report_completeness=1.0,
            ),
        ),
        EvaluationScenario(
            scenario_id="partial_failure_cloud",
            category="partial_failure",
            description=(
                "Simulated search outage on one subtopic while another succeeds, testing partial "
                "coverage resilience, honest error surfacing, and non-fabricated conclusions."
            ),
            research_input=ResearchInput(
                research_topic="Multi-region cloud disaster recovery",
                user_requirements="Examine failover orchestration and consistency trade-offs.",
                research_depth="Basic",
                max_subtopics=2,
                max_research_iterations=0,
            ),
            mock_profile="partial_search_failure",
            expectations=ScenarioExpectations(
                expect_success=True,
                min_sources=1,
                min_finding_coverage=0.5,
                require_zero_hallucinated_citations=True,
                min_report_completeness=1.0,
                expect_partial_errors=True,
            ),
        ),
    ]
