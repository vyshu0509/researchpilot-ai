"""Unit tests for the Analysis Agent."""

from __future__ import annotations

from agents.analyst import AnalysisAgent, AnalystOutput
from agents.researcher import ResearchFinding
from graph.state import AnalysisResult, create_initial_state
from prompts.analyst_prompt import build_analyst_messages
from services.llm_provider import MockChatModel
from tools.source_extractor import SourceMetadata


def _sample_sources() -> list[SourceMetadata]:
    return [
        SourceMetadata(
            source_id="S1",
            title="AI Coding Productivity Study",
            url="https://research.example.org/productivity",
            publisher="research.example.org",
            published_date="2026-02-01",
            retrieved_info="Developers completed boilerplate tasks 25% faster with AI.",
            subtopic="Developer Productivity",
        ),
        SourceMetadata(
            source_id="S2",
            title="Code Review Overhead in AI Workflows",
            url="https://engineering.example.edu/review-overhead",
            publisher="engineering.example.edu",
            published_date="2026-04-15",
            retrieved_info="Review time and bug-fix rework increased on complex modules.",
            subtopic="Developer Productivity",
        ),
        SourceMetadata(
            source_id="S3",
            title="Automated Unit Test Generation Survey",
            url="https://qa.example.org/testing-survey",
            publisher="qa.example.org",
            published_date="2026-05-01",
            retrieved_info="AI improved line coverage but struggled with edge-case assertions.",
            subtopic="Automated Testing",
        ),
    ]


def _sample_findings() -> list[ResearchFinding]:
    return [
        ResearchFinding(
            subtopic="Developer Productivity",
            summary="AI sped up routine coding tasks by 25%.",
            source_ids=["S1"],
        ),
        ResearchFinding(
            subtopic="Developer Productivity",
            summary="Complex tasks saw increased review and rework time.",
            source_ids=["S2"],
        ),
        ResearchFinding(
            subtopic="Automated Testing",
            summary="AI boosted coverage but missed edge-case assertions.",
            source_ids=["S3"],
        ),
    ]


def test_analyst_prompt_wraps_evidence_as_untrusted_data() -> None:
    """Prompt builder should isolate evidence inside <collected_evidence> tags."""
    messages = build_analyst_messages(
        research_topic="Generative AI in Software Engineering",
        findings=_sample_findings(),
        sources=_sample_sources(),
    )

    assert messages[0][0] == "system"
    assert "untrusted" in messages[0][1].lower()
    assert "<collected_evidence>" in messages[1][1]
    assert "[S1]" in messages[1][1]
    assert "[S3]" in messages[1][1]


def test_analyst_runs_in_mock_mode_across_multiple_findings() -> None:
    """Mock Mode analysis should populate themes, agreements, disagreements, insights, and gaps."""
    agent = AnalysisAgent(llm=MockChatModel())
    output = agent.run(
        findings=_sample_findings(),
        sources=_sample_sources(),
        research_topic="Generative AI in Software Engineering",
    )

    assert isinstance(output, AnalystOutput)
    assert isinstance(output.analysis, AnalysisResult)
    assert len(output.analysis.themes) >= 2
    assert len(output.analysis.agreements) >= 1
    assert len(output.analysis.disagreements) >= 1
    assert len(output.analysis.key_insights) >= 1
    assert len(output.analysis.research_gaps) >= 1
    assert len(output.analysis.interpretation_notes) >= 1
    assert set(output.referenced_source_ids) == {"S1", "S2", "S3"}
    assert output.errors == []


def test_analyst_strips_hallucinated_source_ids_and_filters_bad_findings() -> None:
    """Unknown [S#] citations in LLM output or incoming findings must be removed with warnings."""

    def custom_analyst(_schema, _prompt):
        return AnalysisResult(
            themes=["Faster boilerplate coding [S1] and fabricated claim [S99]"],
            agreements=["Consistent productivity variance [S1][S2]"],
            disagreements=["Hallucinated source only [S404]"],
            key_insights=["Test coverage gains need human assertion review [S3]"],
            research_gaps=["Longitudinal enterprise metrics are scarce."],
            interpretation_notes=["Net gains depend on code review rigor."],
        )

    findings = _sample_findings() + [
        ResearchFinding(
            subtopic="Security",
            summary="Unverified finding from missing source.",
            source_ids=["S777"],
        )
    ]

    agent = AnalysisAgent(llm=MockChatModel(structured_responder=custom_analyst))
    output = agent.run(
        findings=findings,
        sources=_sample_sources(),
        research_topic="AI in Engineering",
    )

    assert "[S99]" not in output.analysis.themes[0]
    assert "[S1]" in output.analysis.themes[0]
    assert "[S404]" not in " ".join(output.analysis.disagreements)
    assert set(output.referenced_source_ids) == {"S1", "S2", "S3"}
    assert any("S777" in w for w in output.warnings)
    assert any("S99" in w for w in output.warnings)
    assert any("S404" in w for w in output.warnings)


def test_analyst_handles_empty_findings_without_calling_llm() -> None:
    """Empty findings should return a safe AnalysisResult with gap and warning, skipping LLM."""

    class ExplodingLLM(MockChatModel):
        def with_structured_output(self, schema):
            raise AssertionError("LLM should not be called when findings are empty")

    agent = AnalysisAgent(llm=ExplodingLLM())
    output = agent.run(findings=[], sources=[], research_topic="Empty Test")

    assert output.errors == []
    assert output.referenced_source_ids == []
    assert any("No research findings" in g for g in output.analysis.research_gaps)
    assert any("No findings provided" in w for w in output.warnings)


def test_analyst_handles_llm_failure_gracefully() -> None:
    """LLM failures should be recorded in errors while returning a safe fallback AnalysisResult."""

    def failing_llm(_schema, _prompt):
        raise RuntimeError("Rate limit exceeded")

    agent = AnalysisAgent(llm=MockChatModel(structured_responder=failing_llm))
    output = agent.run(
        findings=_sample_findings(),
        sources=_sample_sources(),
        research_topic="AI in Engineering",
    )

    assert len(output.errors) == 1
    assert "Rate limit exceeded" in output.errors[0]
    assert len(output.analysis.themes) >= 1
    assert any("synthesis failed" in g.lower() for g in output.analysis.research_gaps)


def test_analyst_run_on_state_produces_valid_state_update() -> None:
    """run_on_state should return partial updates matching ResearchState."""
    state = create_initial_state(research_topic="AI Software Testing")
    state["sources"] = _sample_sources()
    state["findings"] = _sample_findings()

    agent = AnalysisAgent(llm=MockChatModel())
    update = agent.run_on_state(state)

    assert isinstance(update["analysis"], AnalysisResult)
    assert update["status"] == "analyzing"
    assert update["current_stage"] == "analyst"
    assert update["stage_history"] == ["analyst"]
    assert update["errors"] == []
