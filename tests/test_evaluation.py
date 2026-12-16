"""Deterministic research quality evaluation tests (Mock Mode, zero live API calls)."""

from __future__ import annotations

from agents.researcher import ResearchFinding
from evaluation import (
    EvaluationScenario,
    EvaluationSuiteReport,
    ResearchQualityEvaluator,
    ScenarioExpectations,
    build_evaluation_dataset,
)
from graph.state import (
    ClaimVerification,
    FactCheckResult,
    FinalReport,
    ResearchPlan,
    SubtopicPlan,
)
from services.research_service import ResearchServiceResult
from tools.source_extractor import SourceMetadata


def test_evaluation_dataset_covers_required_scenarios_deterministically() -> None:
    """Dataset must cover straightforward, ambiguous, conflicting, insufficient, unsupported, and partial-failure cases."""
    dataset = build_evaluation_dataset()
    categories = {item.category for item in dataset}

    assert len(dataset) == 6
    assert categories == {
        "straightforward",
        "ambiguous",
        "conflicting_evidence",
        "insufficient_evidence",
        "unsupported_claims",
        "partial_failure",
    }


def test_full_mock_mode_evaluation_suite_is_reproducible_and_passes_objective_checks() -> None:
    """Running the evaluation dataset twice in Mock Mode must produce identical reproducible metrics."""
    evaluator = ResearchQualityEvaluator()
    report_run_1 = evaluator.evaluate_dataset()
    report_run_2 = evaluator.evaluate_dataset()

    assert isinstance(report_run_1, EvaluationSuiteReport)
    assert report_run_1.scenarios_evaluated == 6
    assert report_run_1.scenarios_passed == 6
    assert report_run_1.total_hallucinated_citations == 0
    assert report_run_1.mean_citation_validity == 1.0
    assert report_run_1.mean_report_completeness == 1.0

    # Reproducibility check
    assert report_run_1.model_dump() == report_run_2.model_dump()


def test_citation_traceability_and_unsupported_claim_guardrails() -> None:
    """Adversarial hallucinated source IDs must be stripped/downgraded across the pipeline."""
    dataset = {s.scenario_id: s for s in build_evaluation_dataset()}
    evaluator = ResearchQualityEvaluator()

    res = evaluator.evaluate_scenario(dataset["unsupported_citation_guard"])
    assert res.passed_all_objective_checks is True
    assert res.metrics.hallucinated_citation_ids == []
    assert res.metrics.citation_validity_rate == 1.0
    assert res.metrics.fact_check_consistency_rate == 1.0
    assert res.metrics.claim_traceability_rate == 1.0


def test_conflicting_and_insufficient_evidence_evaluation() -> None:
    """Conflicting sources and sparse insufficient evidence must surface conflicts and uncertainty."""
    dataset = {s.scenario_id: s for s in build_evaluation_dataset()}
    evaluator = ResearchQualityEvaluator()

    conflict_res = evaluator.evaluate_scenario(dataset["conflicting_microservices"])
    assert conflict_res.passed_all_objective_checks is True
    assert conflict_res.metrics.conflict_detected is True
    assert conflict_res.metrics.duplicate_url_count == 0

    insufficient_res = evaluator.evaluate_scenario(dataset["insufficient_quantum_diagnostics"])
    assert insufficient_res.passed_all_objective_checks is True
    assert insufficient_res.metrics.uncertainty_communicated is True
    assert insufficient_res.research_iteration >= 1
    assert insufficient_res.metrics.missing_date_count >= 1


def test_partial_failure_evaluation_reflects_incomplete_coverage_and_errors() -> None:
    """Partial subtopic search failure should preserve errors and reflect reduced subtopic coverage."""
    dataset = {s.scenario_id: s for s in build_evaluation_dataset()}
    evaluator = ResearchQualityEvaluator()

    partial_res = evaluator.evaluate_scenario(dataset["partial_failure_cloud"])
    assert partial_res.passed_all_objective_checks is True
    assert partial_res.workflow_success is True
    assert partial_res.metrics.finding_coverage_rate < 1.0
    assert partial_res.metrics.hallucinated_citation_ids == []
    assert any("Partial" in w or "Incomplete subtopic coverage" in w for w in partial_res.weaknesses_detected)


def test_evaluator_detects_synthetic_quality_defects() -> None:
    """Evaluator must catch hallucinated citations, irrelevant sources, bad fact-checks, and incomplete reports."""
    scenario = EvaluationScenario(
        scenario_id="synthetic_defect_probe",
        category="unsupported_claims",
        description="Verify evaluator penalizes real quality defects.",
        research_input=build_evaluation_dataset()[0].research_input,
        expectations=ScenarioExpectations(
            expect_success=True,
            min_sources=1,
            min_finding_coverage=1.0,
            require_zero_hallucinated_citations=True,
            min_report_completeness=1.0,
        ),
    )

    flawed_result = ResearchServiceResult(
        success=True,
        status="completed",
        research_topic=scenario.research_input.research_topic,
        research_plan=ResearchPlan(
            objective="Test objective",
            subtopics=[
                SubtopicPlan(title="Topic A", search_queries=["q1"]),
                SubtopicPlan(title="Topic B", search_queries=["q2"]),
            ],
        ),
        subtopics=[
            SubtopicPlan(title="Topic A", search_queries=["q1"]),
            SubtopicPlan(title="Topic B", search_queries=["q2"]),
        ],
        sources=[
            SourceMetadata(
                source_id="S1",
                title="Unrelated Pastry Recipe",
                url="https://baking.example.org/croissant",
                publisher="baking.example.org",
                retrieved_info="Butter and flour folding instructions for croissants.",
                subtopic="Topic A",
            )
        ],
        findings=[
            ResearchFinding(
                subtopic="Topic A",
                summary="Short hallucinated claim.",
                source_ids=["S99"],
            )
        ],
        fact_checks=FactCheckResult(
            claim_checks=[
                ClaimVerification(
                    claim="Unbacked claim marked supported.",
                    status="Supported by sources",
                    supporting_source_ids=["S99"],
                )
            ]
        ),
        final_report=FinalReport(
            title="Incomplete Report",
            executive_summary="Cites [S99] without valid bibliography.",
            markdown_content="# Incomplete Report\n\n## Executive Summary\n\nClaims [S99].\n",
            cited_source_ids=["S99"],
            limitations=[],
        ),
    )

    scored = ResearchQualityEvaluator().score_result(scenario, flawed_result)
    assert scored.passed_all_objective_checks is False
    assert scored.metrics.source_relevance_rate == 0.0
    assert scored.metrics.finding_coverage_rate == 0.0
    assert scored.metrics.finding_support_rate == 0.0
    assert "S99" in scored.metrics.hallucinated_citation_ids
    assert scored.metrics.citation_validity_rate < 1.0
    assert scored.metrics.fact_check_consistency_rate == 0.0
    assert scored.metrics.report_completeness_score < 1.0
