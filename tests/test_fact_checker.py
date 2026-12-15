"""Unit tests for the Fact-Checking Agent."""

from __future__ import annotations

from agents.fact_checker import FactCheckerAgent, FactCheckerOutput
from agents.researcher import ResearchFinding
from graph.state import (
    AnalysisResult,
    ClaimVerification,
    FactCheckResult,
    create_initial_state,
)
from prompts.fact_checker_prompt import build_fact_checker_messages
from services.llm_provider import MockChatModel
from tools.source_extractor import SourceMetadata


def _sample_sources() -> list[SourceMetadata]:
    return [
        SourceMetadata(
            source_id="S1",
            title="Controlled Study on AI Code Completion",
            url="https://research.example.org/ai-code-study",
            publisher="research.example.org",
            published_date="2026-03-01",
            retrieved_info="Developers completed routine tasks faster using AI code completion tools.",
            subtopic="Productivity",
        ),
        SourceMetadata(
            source_id="S2",
            title="Critical Review of AI Review Overhead",
            url="https://engineering.example.edu/review-overhead",
            publisher="engineering.example.edu",
            published_date="2026-04-20",
            retrieved_info="Complex tasks showed mixed outcomes and higher verification overhead.",
            subtopic="Productivity",
        ),
        SourceMetadata(
            source_id="S3",
            title="Brief Blog Note",
            url="https://notes.example.com/brief",
            publisher="notes.example.com",
            published_date=None,
            retrieved_info="Short note on AI adoption.",
            subtopic="Adoption",
        ),
    ]


def test_fact_checker_prompt_separates_evidence_and_claims() -> None:
    """Prompt builder should wrap actual source text and claims in distinct untrusted tags."""
    sources = _sample_sources()[:2]
    findings = [
        ResearchFinding(
            subtopic="Productivity",
            summary="AI speeds up routine tasks.",
            source_ids=["S1"],
        )
    ]
    analysis = AnalysisResult(themes=["Productivity gains vary by complexity [S1][S2]."])

    messages = build_fact_checker_messages(
        research_topic="AI in Software Engineering",
        findings=findings,
        sources=sources,
        analysis=analysis,
    )

    assert messages[0][0] == "system"
    assert "never assume a claim is true" in messages[0][1].lower()
    assert "<source_evidence>" in messages[1][1]
    assert "<claims_to_verify>" in messages[1][1]
    assert "Developers completed routine tasks faster" in messages[1][1]


def test_mock_mode_distinguishes_supported_partial_conflicting_unsupported_and_research_needed() -> None:
    """Mock Mode verifier should inspect actual source content rather than trusting citations blindly."""
    sources = _sample_sources()[:2]
    findings = [
        # Directly matches S1 text with no conflict cues -> Supported by sources
        ResearchFinding(
            subtopic="Productivity",
            summary="Developers completed routine tasks faster using AI code completion.",
            source_ids=["S1"],
        ),
        # Cites S2 which mentions 'mixed' and 'overhead' -> Partially supported
        ResearchFinding(
            subtopic="Productivity",
            summary="Complex tasks showed higher verification overhead.",
            source_ids=["S2"],
        ),
        # Cites S1 and S2 where conflict cues appear -> Conflicting evidence
        ResearchFinding(
            subtopic="Productivity",
            summary="Routine tasks accelerated while complex tasks showed mixed outcomes.",
            source_ids=["S1", "S2"],
        ),
        # Cites unknown source S999 -> Unsupported
        ResearchFinding(
            subtopic="Workforce",
            summary="AI eliminated 90% of QA jobs.",
            source_ids=["S999"],
        ),
        # Cites S1, but S1 text does not match the claim at all -> Requires additional research
        ResearchFinding(
            subtopic="Security",
            summary="Quantum encryption completely blocks supply chain exploits.",
            source_ids=["S1"],
        ),
    ]

    agent = FactCheckerAgent(llm=MockChatModel())
    output = agent.run(
        findings=findings,
        sources=sources,
        research_topic="AI in Software Engineering",
    )

    assert isinstance(output, FactCheckerOutput)
    statuses = [c.status for c in output.fact_checks.claim_checks]
    assert statuses == [
        "Supported by sources",
        "Partially supported",
        "Conflicting evidence",
        "Unsupported",
        "Requires additional research",
    ]
    assert output.fact_checks.insufficient_evidence is True
    assert len(output.fact_checks.followup_queries) >= 1


def test_fact_checker_rejects_invalid_source_ids_and_downgrades_unsupported_claims() -> None:
    """Invalid source IDs must be stripped and supported claims without valid IDs downgraded."""

    def custom_verifier(_schema, _prompt):
        return FactCheckResult(
            claim_checks=[
                ClaimVerification(
                    claim="Valid claim backed by S1 and hallucinated S99.",
                    status="Supported by sources",
                    supporting_source_ids=["S1", "S99"],
                    explanation="S1 confirms routine speedups.",
                ),
                ClaimVerification(
                    claim="Claim falsely marked supported using only S404.",
                    status="Supported by sources",
                    supporting_source_ids=["S404"],
                    explanation="",
                ),
            ],
            weak_or_outdated_sources=[],
            insufficient_evidence=False,
            followup_queries=["  ai security benchmarks ", "AI security benchmarks", ""],
        )

    agent = FactCheckerAgent(llm=MockChatModel(structured_responder=custom_verifier))
    output = agent.run(
        findings=[
            ResearchFinding(subtopic="Productivity", summary="Test", source_ids=["S1"])
        ],
        sources=_sample_sources(),
        research_topic="AI Engineering",
    )

    checks = output.fact_checks.claim_checks
    assert checks[0].supporting_source_ids == ["S1"]
    assert checks[0].status == "Supported by sources"
    assert checks[1].supporting_source_ids == []
    assert checks[1].status == "Unsupported"
    assert checks[1].recommended_correction is not None
    assert output.fact_checks.followup_queries == ["ai security benchmarks"]
    assert any("S99" in w for w in output.warnings)
    assert any("S404" in w for w in output.warnings)
    assert any("Downgraded" in w for w in output.warnings)
    # S3 is undated and brief, so weak_or_outdated_sources should detect it
    assert any("S3" in item for item in output.fact_checks.weak_or_outdated_sources)


def test_fact_checker_handles_empty_inputs_without_calling_llm() -> None:
    """Empty sources or empty claims should return safe results and skip LLM calls."""

    class ExplodingLLM(MockChatModel):
        def with_structured_output(self, schema):
            raise AssertionError("LLM should not be called on empty inputs")

    agent = FactCheckerAgent(llm=ExplodingLLM())

    no_sources = agent.run(
        findings=[ResearchFinding(subtopic="Testing", summary="Claim", source_ids=["S1"])],
        sources=[],
        research_topic="AI Testing",
    )
    assert no_sources.fact_checks.insufficient_evidence is True
    assert no_sources.fact_checks.claim_checks[0].status == "Requires additional research"
    assert len(no_sources.fact_checks.followup_queries) == 1
    assert any("No retrieved sources" in w for w in no_sources.warnings)

    no_claims = agent.run(
        findings=[],
        sources=_sample_sources(),
        analysis=None,
        research_topic="AI Testing",
    )
    assert no_claims.fact_checks.insufficient_evidence is True
    assert no_claims.fact_checks.claim_checks == []
    assert any("No findings or analysis" in w for w in no_claims.warnings)


def test_fact_checker_handles_llm_failure_gracefully() -> None:
    """LLM failures should be recorded in errors with insufficient_evidence=True fallback."""

    def failing_llm(_schema, _prompt):
        raise RuntimeError("API timeout")

    agent = FactCheckerAgent(llm=MockChatModel(structured_responder=failing_llm))
    output = agent.run(
        findings=[ResearchFinding(subtopic="Productivity", summary="Claim", source_ids=["S1"])],
        sources=_sample_sources(),
        research_topic="AI Productivity",
    )

    assert len(output.errors) == 1
    assert "API timeout" in output.errors[0]
    assert output.fact_checks.insufficient_evidence is True
    assert len(output.fact_checks.followup_queries) >= 1


def test_fact_checker_run_on_state_updates_research_state() -> None:
    """run_on_state should populate fact_checks, routing flags, and stage metadata."""
    state = create_initial_state(research_topic="AI Software Engineering")
    state["sources"] = _sample_sources()[:2]
    state["findings"] = [
        ResearchFinding(
            subtopic="Productivity",
            summary="Developers completed routine tasks faster using AI code completion.",
            source_ids=["S1"],
        )
    ]

    agent = FactCheckerAgent(llm=MockChatModel())
    update = agent.run_on_state(state)

    assert isinstance(update["fact_checks"], FactCheckResult)
    assert isinstance(update["needs_additional_research"], bool)
    assert isinstance(update["additional_queries"], list)
    assert update["status"] == "fact_checking"
    assert update["current_stage"] == "fact_checker"
    assert update["stage_history"] == ["fact_checker"]
    assert update["errors"] == []
