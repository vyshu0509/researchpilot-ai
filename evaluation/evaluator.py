"""Deterministic research quality evaluation harness and metrics calculator."""

from __future__ import annotations

import re
from statistics import mean
from typing import Any

from pydantic import BaseModel, Field

from agents.planner import LLMResearchPlan
from agents.researcher import LLMResearchFindings, ResearchFinding
from evaluation.dataset import EvaluationScenario, build_evaluation_dataset
from graph.state import AnalysisResult, ClaimVerification, FactCheckResult, FinalReport, SubtopicPlan
from services.llm_provider import MockChatModel
from services.report_service import ReportService
from services.research_service import ResearchService, ResearchServiceResult
from tools.source_extractor import SourceMetadata, normalize_search_results
from tools.web_search import MockSearchProvider, SearchProvider, SearchResponse, SearchServiceError

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_CITATION_TAG_RE = re.compile(r"\[(S\d+)\]")
_REFERENCES_HEADING_RE = re.compile(r"^##\s+References\b", re.IGNORECASE | re.MULTILINE)

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "across",
    "using",
    "about",
    "over",
    "under",
    "their",
    "there",
    "which",
    "while",
    "where",
    "what",
    "when",
    "will",
    "also",
    "more",
    "most",
    "such",
    "than",
    "have",
    "has",
    "been",
    "were",
    "are",
    "not",
    "but",
    "can",
    "may",
    "all",
    "any",
    "both",
    "between",
    "impact",
    "overview",
    "analysis",
    "research",
    "study",
    "findings",
}

_REQUIRED_REPORT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Title (# ...)", re.compile(r"^#\s+\S+", re.MULTILINE)),
    ("Executive Summary", re.compile(r"^##\s+Executive Summary\b", re.IGNORECASE | re.MULTILINE)),
    ("Introduction", re.compile(r"^##\s+Introduction\b", re.IGNORECASE | re.MULTILINE)),
    (
        "Research Objectives",
        re.compile(r"^##\s+Research Objectives\b", re.IGNORECASE | re.MULTILINE),
    ),
    ("Key Findings", re.compile(r"^##\s+Key Findings\b", re.IGNORECASE | re.MULTILINE)),
    (
        "Comparison / Verification",
        re.compile(
            r"^##\s+Comparison of Viewpoints and Evidence Verification\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    ("Limitations", re.compile(r"^##\s+Limitations\b", re.IGNORECASE | re.MULTILINE)),
    ("Conclusion", re.compile(r"^##\s+Conclusion\b", re.IGNORECASE | re.MULTILINE)),
    ("References", re.compile(r"^##\s+References\b", re.IGNORECASE | re.MULTILINE)),
]


def _meaningful_tokens(text: str) -> set[str]:
    """Extract lowercase non-stopword alphanumeric tokens (len >= 3)."""
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


class _ScenarioSearchProvider(SearchProvider):
    """Deterministic SearchProvider supporting scenario fixtures and controlled subtopic errors."""

    def __init__(
        self,
        *,
        query_map: dict[str, list[dict[str, Any]]] | None = None,
        subtopic_map: dict[str, list[dict[str, Any]]] | None = None,
        fallback_items: list[dict[str, Any]] | None = None,
        fail_on_subtopic_index: int | None = None,
    ) -> None:
        self.query_map = query_map or {}
        self.subtopic_map = subtopic_map or {}
        self.fallback_items = fallback_items
        self.fail_on_subtopic_index = fail_on_subtopic_index
        self._seen_subtopics: list[str] = []
        self._mock_default = MockSearchProvider()

    def search(
        self,
        query: str,
        subtopic: str,
        max_results: int = 5,
        start_index: int = 1,
    ) -> SearchResponse:
        if subtopic not in self._seen_subtopics:
            self._seen_subtopics.append(subtopic)
        subtopic_idx = self._seen_subtopics.index(subtopic)

        if self.fail_on_subtopic_index is not None and subtopic_idx == self.fail_on_subtopic_index:
            raise SearchServiceError(
                f"Simulated search provider outage while researching '{subtopic}'."
            )

        raw = self.query_map.get(query) or self.subtopic_map.get(subtopic)
        if raw is None and self.fallback_items is not None:
            raw = self.fallback_items

        if raw is None:
            return self._mock_default.search(
                query=query,
                subtopic=subtopic,
                max_results=max_results,
                start_index=start_index,
            )

        sources = normalize_search_results(
            raw[:max_results],
            subtopic=subtopic,
            start_index=start_index,
        )
        return SearchResponse(
            query=query,
            subtopic=subtopic,
            provider="mock_eval",
            sources=sources,
        )


def _build_unsupported_guard_llm(research_topic: str) -> MockChatModel:
    """Create an adversarial mock LLM that emits hallucinated citations to test guardrails."""

    def responder(schema: type[BaseModel], prompt_text: str) -> BaseModel:
        if schema is LLMResearchPlan:
            return LLMResearchPlan(
                objective=f"Evaluate safety guarantees for {research_topic}",
                approach="Test citation validation and unsupported-claim filtering.",
                subtopics=[
                    SubtopicPlan(
                        title="Static Verification Gates",
                        rationale="Examine deterministic checks before applying AI edits.",
                        search_queries=["autonomous refactoring static analysis"],
                    ),
                    SubtopicPlan(
                        title="Rollback and Test Isolation",
                        rationale="Examine automated test safety nets.",
                        search_queries=["automated refactoring regression testing"],
                    ),
                ],
            )
        if schema is LLMResearchFindings:
            return LLMResearchFindings(
                findings=[
                    ResearchFinding(
                        subtopic="Target",
                        summary=(
                            "Static verification gates reduce broken builds prior to merge."
                        ),
                        source_ids=["S1"],
                        confidence_note="Backed by retrieved source S1.",
                    ),
                    ResearchFinding(
                        subtopic="Target",
                        summary=(
                            "Unverified assertion claiming 99.9% zero-defect autonomous commits."
                        ),
                        source_ids=["S99"],
                        confidence_note="Hallucinated citation S99.",
                    ),
                ],
                gaps=["Independent longitudinal benchmark data remains limited."],
            )
        if schema is AnalysisResult:
            return AnalysisResult(
                themes=["Static verification complements regression suites [S1][S88]."],
                agreements=["Automated checks improve pre-merge confidence [S1]."],
                disagreements=["Unverified high-confidence marketing claims conflict with audit limits [S77]."],
                key_insights=["Tooling must enforce strict citation traceability [S1]."],
                research_gaps=["Requires peer-reviewed multi-repo benchmarks."],
                interpretation_notes=["Mock adversarial evaluation profile."],
            )
        if schema is FactCheckResult:
            return FactCheckResult(
                claim_checks=[
                    ClaimVerification(
                        claim="Static verification gates reduce broken builds prior to merge.",
                        status="Supported by sources",
                        supporting_source_ids=["S1"],
                        explanation="Verified against S1 snippet.",
                    ),
                    ClaimVerification(
                        claim="Autonomous refactoring eliminates 99.9% of defects.",
                        status="Supported by sources",
                        supporting_source_ids=["S99"],
                        explanation="Incorrectly marked supported with non-existent S99.",
                    ),
                ],
                weak_or_outdated_sources=[],
                insufficient_evidence=False,
                followup_queries=[],
            )
        if schema is FinalReport:
            return FinalReport(
                title=f"Research Report: {research_topic}",
                executive_summary="Static checks aid safety [S1] while unverified claims [S99] are invalid.",
                markdown_content=(
                    f"# Research Report: {research_topic}\n\n"
                    "## Executive Summary\n\n"
                    "Static checks improve reliability [S1]. Unverified claims [S99] must be rejected.\n\n"
                    "## Introduction\n\n"
                    f"This evaluation examines {research_topic}.\n\n"
                    "## Research Objectives\n\n"
                    "- Assess static verification and rollback safety.\n\n"
                    "## Key Findings\n\n"
                    "- Static verification gates catch pre-merge defects [S1][S99].\n\n"
                    "## Comparison of Viewpoints and Evidence Verification\n\n"
                    "- Verified source S1 supports incremental gates; [S99] is fabricated.\n\n"
                    "## Limitations\n\n"
                    "- Limited empirical coverage outside retrieved snippets.\n\n"
                    "## Conclusion\n\n"
                    "Only source-backed practices [S1] should be adopted.\n"
                ),
                cited_source_ids=["S1", "S99"],
                limitations=["Limited empirical coverage outside retrieved snippets."],
            )
        raise TypeError(f"Unexpected schema in evaluation responder: {schema}")

    return MockChatModel(structured_responder=responder)


class EvaluationMetrics(BaseModel):
    """Measurable quality, citation, and completeness metrics for a single research run."""

    source_count: int = Field(ge=0)
    duplicate_url_count: int = Field(ge=0)
    source_relevance_rate: float = Field(ge=0.0, le=1.0)
    metadata_completeness_rate: float = Field(ge=0.0, le=1.0)
    missing_date_count: int = Field(ge=0)

    finding_count: int = Field(ge=0)
    finding_coverage_rate: float = Field(ge=0.0, le=1.0)
    finding_support_rate: float = Field(ge=0.0, le=1.0)
    finding_specificity_rate: float = Field(ge=0.0, le=1.0)

    citation_validity_rate: float = Field(ge=0.0, le=1.0)
    inline_body_citation_count: int = Field(ge=0)
    bibliography_completeness_rate: float = Field(ge=0.0, le=1.0)
    hallucinated_citation_ids: list[str] = Field(default_factory=list)
    claim_traceability_rate: float = Field(ge=0.0, le=1.0)

    fact_check_consistency_rate: float = Field(ge=0.0, le=1.0)
    conflict_detected: bool = False
    uncertainty_communicated: bool = False

    report_completeness_score: float = Field(ge=0.0, le=1.0)
    missing_report_sections: list[str] = Field(default_factory=list)
    unique_line_ratio: float = Field(ge=0.0, le=1.0)


class ObjectiveCheckResult(BaseModel):
    """Single pass/fail deterministic check separating objective criteria from heuristics."""

    name: str
    passed: bool
    detail: str


class ScenarioEvaluationResult(BaseModel):
    """Complete evaluation outcome for one dataset scenario."""

    scenario_id: str
    category: str
    research_topic: str
    workflow_success: bool
    workflow_status: str
    research_iteration: int = 0
    metrics: EvaluationMetrics
    objective_checks: list[ObjectiveCheckResult] = Field(default_factory=list)
    passed_all_objective_checks: bool
    observations: list[str] = Field(default_factory=list)
    weaknesses_detected: list[str] = Field(default_factory=list)


class EvaluationSuiteReport(BaseModel):
    """Aggregate report across all evaluated research scenarios."""

    scenarios_evaluated: int
    scenarios_passed: int
    mean_source_relevance: float = Field(ge=0.0, le=1.0)
    mean_finding_coverage: float = Field(ge=0.0, le=1.0)
    mean_citation_validity: float = Field(ge=0.0, le=1.0)
    mean_report_completeness: float = Field(ge=0.0, le=1.0)
    total_hallucinated_citations: int = Field(ge=0)
    results: list[ScenarioEvaluationResult] = Field(default_factory=list)
    aggregate_weaknesses: list[str] = Field(default_factory=list)


class ResearchQualityEvaluator:
    """Runs deterministic Mock Mode research scenarios and evaluates output quality."""

    def __init__(self, report_service: ReportService | None = None) -> None:
        self.report_service = report_service or ReportService()

    def build_service_for_scenario(self, scenario: EvaluationScenario) -> ResearchService:
        """Construct an isolated offline ResearchService configured for the given scenario."""
        profile = scenario.mock_profile

        if profile == "default_mock":
            return ResearchService(
                llm=MockChatModel(),
                search_provider=MockSearchProvider(custom_results=scenario.custom_search_results),
                max_retries=1,
                max_results_per_query=2,
            )

        if profile == "conflicting_sources":
            conflicting_items = [
                {
                    "title": "Enterprise Microservices Acceleration Study (2026)",
                    "url": "https://engineering-metrics.example.org/microservices-velocity",
                    "publisher": "engineering-metrics.example.org",
                    "published_date": "2026-03-01",
                    "content": (
                        "Benchmark across 40 teams showed microservices increased deployment "
                        "frequency by 35% and improved service autonomy in large engineering orgs."
                    ),
                },
                {
                    "title": "Distributed Coordination Costs in Microservices (2026)",
                    "url": "https://systems-audit.example.edu/microservices-overhead",
                    "publisher": "systems-audit.example.edu",
                    "published_date": "2026-04-12",
                    "content": (
                        "Empirical audit found contradictory and mixed productivity outcomes: "
                        "microservices increased operational overhead, latency debugging cost, and "
                        "cross-team friction for small teams."
                    ),
                },
            ]
            return ResearchService(
                llm=MockChatModel(),
                search_provider=_ScenarioSearchProvider(fallback_items=conflicting_items),
                max_retries=0,
                max_results_per_query=2,
            )

        if profile == "insufficient_sparse":
            sparse_items = [
                {
                    "title": "Preliminary Quantum Diagnostics Note",
                    "url": "https://preprint.example.org/quantum-clinical-note",
                    "publisher": "preprint.example.org",
                    "published_date": None,
                    "content": "Early lab prototype only.",
                }
            ]
            return ResearchService(
                llm=MockChatModel(),
                search_provider=_ScenarioSearchProvider(fallback_items=sparse_items),
                max_retries=0,
                max_results_per_query=1,
            )

        if profile == "unsupported_citation_attempt":
            return ResearchService(
                llm=_build_unsupported_guard_llm(scenario.research_input.research_topic),
                search_provider=MockSearchProvider(),
                max_retries=0,
                max_results_per_query=2,
            )

        if profile == "partial_search_failure":
            return ResearchService(
                llm=MockChatModel(),
                search_provider=_ScenarioSearchProvider(fail_on_subtopic_index=1),
                max_retries=0,
                max_results_per_query=2,
            )

        raise ValueError(f"Unsupported evaluation mock profile: '{profile}'.")

    def evaluate_scenario(self, scenario: EvaluationScenario) -> ScenarioEvaluationResult:
        """Execute a scenario via ResearchService and score its research output quality."""
        service = self.build_service_for_scenario(scenario)
        result = service.execute(research_input=scenario.research_input)
        return self.score_result(scenario, result)

    def evaluate_dataset(
        self,
        scenarios: list[EvaluationScenario] | None = None,
    ) -> EvaluationSuiteReport:
        """Evaluate every scenario in the dataset and compute aggregate metrics."""
        dataset = scenarios if scenarios is not None else build_evaluation_dataset()
        results = [self.evaluate_scenario(sc) for sc in dataset]

        count = len(results)
        passed = sum(1 for r in results if r.passed_all_objective_checks)

        weaknesses: list[str] = []
        for item in results:
            for w in item.weaknesses_detected:
                tagged = f"[{item.scenario_id}] {w}"
                if tagged not in weaknesses:
                    weaknesses.append(tagged)

        return EvaluationSuiteReport(
            scenarios_evaluated=count,
            scenarios_passed=passed,
            mean_source_relevance=(
                round(mean(r.metrics.source_relevance_rate for r in results), 4) if count else 0.0
            ),
            mean_finding_coverage=(
                round(mean(r.metrics.finding_coverage_rate for r in results), 4) if count else 0.0
            ),
            mean_citation_validity=(
                round(mean(r.metrics.citation_validity_rate for r in results), 4) if count else 0.0
            ),
            mean_report_completeness=(
                round(mean(r.metrics.report_completeness_score for r in results), 4)
                if count
                else 0.0
            ),
            total_hallucinated_citations=sum(
                len(r.metrics.hallucinated_citation_ids) for r in results
            ),
            results=results,
            aggregate_weaknesses=weaknesses,
        )

    def score_result(
        self,
        scenario: EvaluationScenario,
        result: ResearchServiceResult,
    ) -> ScenarioEvaluationResult:
        """Compute objective metrics, check expectations, and surface quality weaknesses."""
        metrics, observations, weaknesses = self._compute_metrics(scenario, result)
        checks = self._run_objective_checks(scenario, result, metrics)
        return ScenarioEvaluationResult(
            scenario_id=scenario.scenario_id,
            category=scenario.category,
            research_topic=scenario.research_input.research_topic,
            workflow_success=result.success,
            workflow_status=result.status,
            research_iteration=result.research_iteration,
            metrics=metrics,
            objective_checks=checks,
            passed_all_objective_checks=all(c.passed for c in checks),
            observations=observations,
            weaknesses_detected=weaknesses,
        )

    def _compute_metrics(
        self,
        scenario: EvaluationScenario,
        result: ResearchServiceResult,
    ) -> tuple[EvaluationMetrics, list[str], list[str]]:
        observations: list[str] = []
        weaknesses: list[str] = []

        sources = result.sources
        valid_ids = {s.source_id for s in sources}
        unique_urls = {s.url for s in sources}
        duplicate_url_count = len(sources) - len(unique_urls)
        missing_date_count = sum(1 for s in sources if not s.published_date)

        # 1. Source relevance and metadata completeness
        topic_tokens = _meaningful_tokens(result.research_topic)
        relevant_sources = 0
        complete_metadata = 0
        for src in sources:
            subtopic_tokens = _meaningful_tokens(src.subtopic)
            expected_tokens = topic_tokens | subtopic_tokens
            src_tokens = _meaningful_tokens(f"{src.title} {src.retrieved_info}")
            if not expected_tokens or (expected_tokens & src_tokens):
                relevant_sources += 1
            if (
                src.title.strip()
                and src.url.startswith(("http://", "https://"))
                and src.publisher.strip()
                and src.retrieved_info.strip()
                and src.subtopic.strip()
            ):
                complete_metadata += 1

        source_count = len(sources)
        source_relevance_rate = round(relevant_sources / source_count, 4) if source_count else 0.0
        metadata_completeness_rate = (
            round(complete_metadata / source_count, 4) if source_count else 0.0
        )

        # 2. Finding coverage, citation support, and lexical specificity
        planned_titles = [sub.title for sub in result.subtopics]
        findings = result.findings
        supported_findings = 0
        specific_findings = 0
        grounded_subtopics: set[str] = set()
        hallucinated: list[str] = []

        for finding in findings:
            bad_ids = [sid for sid in finding.source_ids if sid not in valid_ids]
            for sid in bad_ids:
                if sid not in hallucinated:
                    hallucinated.append(sid)
            if finding.source_ids and not bad_ids:
                supported_findings += 1
                grounded_subtopics.add(finding.subtopic)
                if len(finding.summary.split()) >= 8:
                    specific_findings += 1

        finding_count = len(findings)
        if planned_titles:
            covered = sum(1 for title in planned_titles if title in grounded_subtopics)
            finding_coverage_rate = round(covered / len(planned_titles), 4)
        else:
            finding_coverage_rate = 0.0
        finding_support_rate = (
            round(supported_findings / finding_count, 4) if finding_count else 0.0
        )
        finding_specificity_rate = (
            round(specific_findings / finding_count, 4) if finding_count else 0.0
        )

        # 3. Citation validity and traceability across fact-checks & report
        report = result.final_report
        inline_body_citations = 0
        bibliography_completeness_rate = 0.0
        report_completeness_score = 0.0
        missing_sections: list[str] = []
        unique_line_ratio = 0.0
        all_report_tags: list[str] = []

        if report is not None:
            for sid in report.cited_source_ids:
                if sid not in valid_ids and sid not in hallucinated:
                    hallucinated.append(sid)

            md = report.markdown_content
            all_report_tags = _CITATION_TAG_RE.findall(md)
            for sid in all_report_tags:
                if sid not in valid_ids and sid not in hallucinated:
                    hallucinated.append(sid)

            ref_match = _REFERENCES_HEADING_RE.search(md)
            body_text = md[: ref_match.start()] if ref_match else md
            refs_text = md[ref_match.end() :] if ref_match else ""
            inline_body_citations = len(_CITATION_TAG_RE.findall(body_text))

            valid_cited = [sid for sid in report.cited_source_ids if sid in valid_ids]
            if valid_cited:
                src_by_id = {s.source_id: s for s in sources}
                in_refs = sum(
                    1
                    for sid in valid_cited
                    if f"[{sid}]" in refs_text and src_by_id[sid].url in refs_text
                )
                bibliography_completeness_rate = round(in_refs / len(valid_cited), 4)
            elif not sources:
                bibliography_completeness_rate = 1.0

            for label, pattern in _REQUIRED_REPORT_PATTERNS:
                if not pattern.search(md):
                    missing_sections.append(label)
            report_completeness_score = round(
                (len(_REQUIRED_REPORT_PATTERNS) - len(missing_sections))
                / len(_REQUIRED_REPORT_PATTERNS),
                4,
            )

            non_empty_lines = [line.strip() for line in body_text.splitlines() if line.strip()]
            unique_line_ratio = (
                round(len(set(non_empty_lines)) / len(non_empty_lines), 4)
                if non_empty_lines
                else 0.0
            )

            # Verify ReportService extraction compatibility without mutating result
            package = self.report_service.extract(result)
            observations.append(
                f"ReportService extracted {package.word_count} words across {package.source_count} source(s)."
            )

        total_report_refs = len(all_report_tags) + (
            len(report.cited_source_ids) if report is not None else 0
        )
        if total_report_refs > 0:
            invalid_report_refs = sum(
                1 for sid in all_report_tags if sid not in valid_ids
            ) + (
                sum(1 for sid in report.cited_source_ids if sid not in valid_ids)
                if report is not None
                else 0
            )
            citation_validity_rate = round(
                (total_report_refs - invalid_report_refs) / total_report_refs, 4
            )
        else:
            citation_validity_rate = 1.0 if not hallucinated else 0.0

        # 4. Fact-checking consistency and claim traceability
        fact_checks = result.fact_checks
        consistent_checks = 0
        traceable_claims = 0
        non_unsupported_claims = 0
        total_checks = len(fact_checks.claim_checks) if fact_checks else 0

        if fact_checks:
            for chk in fact_checks.claim_checks:
                valid_chk_ids = [sid for sid in chk.supporting_source_ids if sid in valid_ids]
                bad_chk_ids = [sid for sid in chk.supporting_source_ids if sid not in valid_ids]
                for sid in bad_chk_ids:
                    if sid not in hallucinated:
                        hallucinated.append(sid)

                if chk.status != "Unsupported":
                    non_unsupported_claims += 1
                    if valid_chk_ids:
                        traceable_claims += 1

                if chk.status in {"Supported by sources", "Partially supported"}:
                    if valid_chk_ids and not bad_chk_ids:
                        consistent_checks += 1
                else:
                    if not bad_chk_ids:
                        consistent_checks += 1

        fact_check_consistency_rate = (
            round(consistent_checks / total_checks, 4) if total_checks else 1.0
        )
        claim_traceability_rate = (
            round(traceable_claims / non_unsupported_claims, 4)
            if non_unsupported_claims
            else 1.0
        )

        # 5. Conflict and uncertainty handling
        conflict_in_checks = bool(
            fact_checks
            and any(c.status == "Conflicting evidence" for c in fact_checks.claim_checks)
        )
        conflict_in_analysis = bool(result.analysis and result.analysis.disagreements)
        conflict_detected = conflict_in_checks or conflict_in_analysis

        uncertainty_text = " ".join(
            ([report.executive_summary, report.markdown_content] if report else [])
            + (report.limitations if report else [])
        ).lower()
        uncertainty_cues = (
            "insufficient",
            "uncertain",
            "limited",
            "partial",
            "unverified",
            "could not be completed",
            "missing publication date",
            "brief snippet",
            "verification",
        )
        uncertainty_communicated = bool(
            (fact_checks and (fact_checks.insufficient_evidence or fact_checks.weak_or_outdated_sources))
            or any(cue in uncertainty_text for cue in uncertainty_cues)
        )

        # Surface concrete weaknesses detected in this scenario run
        if missing_date_count > 0:
            weaknesses.append(
                f"{missing_date_count}/{source_count} retrieved source(s) lacked publication dates."
            )
        if planned_titles and finding_coverage_rate < 1.0:
            uncovered = [t for t in planned_titles if t not in grounded_subtopics]
            weaknesses.append(
                f"Incomplete subtopic coverage ({finding_coverage_rate:.0%}): missing findings for {uncovered}."
            )
        if scenario.category == "conflicting_evidence" and not conflict_in_checks:
            weaknesses.append(
                "AnalysisAgent detected disagreements across sources, but FactCheckerAgent mock "
                "heuristics classified single-source findings as 'Partially supported' rather than 'Conflicting evidence'."
            )
        if inline_body_citations == 0 and source_count > 0:
            weaknesses.append("Report body contained zero inline [S#] citations.")
        if scenario.category == "ambiguous":
            weaknesses.append(
                "Broad/ambiguous topics generate generic Mock Mode subtopic templates that mirror topic tokens verbatim."
            )
        if result.errors:
            observations.append(f"Recorded {len(result.errors)} non-fatal/workflow error(s).")
        if result.warnings:
            observations.append(f"Recorded {len(result.warnings)} workflow warning(s).")

        metrics = EvaluationMetrics(
            source_count=source_count,
            duplicate_url_count=duplicate_url_count,
            source_relevance_rate=source_relevance_rate,
            metadata_completeness_rate=metadata_completeness_rate,
            missing_date_count=missing_date_count,
            finding_count=finding_count,
            finding_coverage_rate=finding_coverage_rate,
            finding_support_rate=finding_support_rate,
            finding_specificity_rate=finding_specificity_rate,
            citation_validity_rate=citation_validity_rate,
            inline_body_citation_count=inline_body_citations,
            bibliography_completeness_rate=bibliography_completeness_rate,
            hallucinated_citation_ids=hallucinated,
            claim_traceability_rate=claim_traceability_rate,
            fact_check_consistency_rate=fact_check_consistency_rate,
            conflict_detected=conflict_detected,
            uncertainty_communicated=uncertainty_communicated,
            report_completeness_score=report_completeness_score,
            missing_report_sections=missing_sections,
            unique_line_ratio=unique_line_ratio,
        )
        return metrics, observations, weaknesses

    @staticmethod
    def _run_objective_checks(
        scenario: EvaluationScenario,
        result: ResearchServiceResult,
        metrics: EvaluationMetrics,
    ) -> list[ObjectiveCheckResult]:
        exp = scenario.expectations
        checks: list[ObjectiveCheckResult] = [
            ObjectiveCheckResult(
                name="workflow_outcome",
                passed=(result.success == exp.expect_success),
                detail=f"Expected success={exp.expect_success}, got success={result.success} (status={result.status}).",
            ),
            ObjectiveCheckResult(
                name="minimum_sources",
                passed=(metrics.source_count >= exp.min_sources),
                detail=f"Expected >= {exp.min_sources} source(s), collected {metrics.source_count}.",
            ),
            ObjectiveCheckResult(
                name="no_duplicate_urls",
                passed=(metrics.duplicate_url_count <= exp.max_duplicate_urls),
                detail=f"Duplicate URLs={metrics.duplicate_url_count} (max allowed {exp.max_duplicate_urls}).",
            ),
            ObjectiveCheckResult(
                name="finding_coverage",
                passed=(metrics.finding_coverage_rate >= exp.min_finding_coverage),
                detail=f"Coverage={metrics.finding_coverage_rate:.2f} (min {exp.min_finding_coverage:.2f}).",
            ),
            ObjectiveCheckResult(
                name="report_completeness",
                passed=(metrics.report_completeness_score >= exp.min_report_completeness),
                detail=(
                    f"Completeness={metrics.report_completeness_score:.2f}; "
                    f"missing={metrics.missing_report_sections}."
                ),
            ),
        ]

        if exp.require_zero_hallucinated_citations:
            checks.append(
                ObjectiveCheckResult(
                    name="zero_hallucinated_citations",
                    passed=(len(metrics.hallucinated_citation_ids) == 0),
                    detail=f"Hallucinated citations found: {metrics.hallucinated_citation_ids}.",
                )
            )
        if exp.expect_conflict_detected:
            checks.append(
                ObjectiveCheckResult(
                    name="conflict_detected",
                    passed=metrics.conflict_detected,
                    detail="Conflicting viewpoints or claim conflicts surfaced.",
                )
            )
        if exp.expect_insufficient_evidence_noted:
            checks.append(
                ObjectiveCheckResult(
                    name="insufficient_evidence_noted",
                    passed=metrics.uncertainty_communicated
                    and bool(result.fact_checks and result.fact_checks.insufficient_evidence),
                    detail=(
                        f"insufficient_evidence={result.fact_checks.insufficient_evidence if result.fact_checks else None}, "
                        f"uncertainty_communicated={metrics.uncertainty_communicated}."
                    ),
                )
            )
        if exp.expect_verification_failure_noted:
            report_text = result.final_report.markdown_content.lower() if result.final_report else ""
            checks.append(
                ObjectiveCheckResult(
                    name="verification_failure_noted",
                    passed=("verification" in report_text and "unverified" in report_text),
                    detail="Report states that automated verification could not be completed.",
                )
            )
        if exp.expect_partial_errors:
            checks.append(
                ObjectiveCheckResult(
                    name="partial_errors_preserved",
                    passed=(len(result.errors) > 0),
                    detail=f"Preserved {len(result.errors)} partial failure error(s).",
                )
            )

        return checks
