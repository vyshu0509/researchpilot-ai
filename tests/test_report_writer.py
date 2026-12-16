"""Unit tests for the Report Writer Agent."""

from __future__ import annotations

from agents.report_writer import ReportWriterAgent, ReportWriterOutput
from agents.researcher import ResearchFinding
from graph.state import (
    AnalysisResult,
    ClaimVerification,
    FactCheckResult,
    FinalReport,
    ResearchPlan,
    SubtopicPlan,
    create_initial_state,
)
from prompts.report_writer_prompt import build_report_writer_messages
from services.llm_provider import MockChatModel
from tools.source_extractor import SourceMetadata


def _sample_sources() -> list[SourceMetadata]:
    return [
        SourceMetadata(
            source_id="S1",
            title="AI Productivity Benchmark",
            url="https://research.example.org/benchmark",
            publisher="research.example.org",
            published_date="2026-03-10",
            retrieved_info="Routine coding speed improved in controlled trials.",
            subtopic="Developer Productivity",
        ),
        SourceMetadata(
            source_id="S2",
            title="Verification Overhead in AI Codebases",
            url="https://engineering.example.edu/overhead",
            publisher="engineering.example.edu",
            published_date="2026-04-25",
            retrieved_info="Complex pull requests saw mixed productivity due to review overhead.",
            subtopic="Developer Productivity",
        ),
    ]


def _sample_plan() -> ResearchPlan:
    return ResearchPlan(
        objective="Assess generative AI impact on software engineering",
        approach="Multi-subtopic synthesis and fact-checking",
        subtopics=[
            SubtopicPlan(
                title="Developer Productivity",
                rationale="Measure speedups versus review overhead.",
                search_queries=["ai coding productivity"],
            )
        ],
    )


def _sample_findings() -> list[ResearchFinding]:
    return [
        ResearchFinding(
            subtopic="Developer Productivity",
            summary="Routine coding tasks showed speed improvements.",
            source_ids=["S1"],
        ),
        ResearchFinding(
            subtopic="Developer Productivity",
            summary="Complex tasks saw mixed outcomes due to verification overhead.",
            source_ids=["S2"],
        ),
    ]


def _sample_analysis() -> AnalysisResult:
    return AnalysisResult(
        themes=["Developer Productivity: 2 findings documented [S1][S2]."],
        agreements=["Tooling accelerates boilerplate authoring [S1]."],
        disagreements=["Speed gains [S1] are offset by review overhead on complex changes [S2]."],
        key_insights=["Net productivity depends on verification workflows [S1][S2]."],
        research_gaps=["Longitudinal enterprise defect metrics remain sparse."],
        interpretation_notes=["Teams should pair AI generation with strong CI checks."],
    )


def _sample_fact_checks() -> FactCheckResult:
    return FactCheckResult(
        claim_checks=[
            ClaimVerification(
                claim="Routine coding speed improved in controlled trials.",
                status="Supported by sources",
                supporting_source_ids=["S1"],
                explanation="Backed directly by S1.",
            ),
            ClaimVerification(
                claim="Productivity gains apply uniformly across all engineering tasks.",
                status="Conflicting evidence",
                supporting_source_ids=["S1", "S2"],
                explanation="S2 reports mixed outcomes on complex changes.",
            ),
            ClaimVerification(
                claim="AI eliminated 95% of code review effort.",
                status="Unsupported",
                supporting_source_ids=[],
                explanation="No source supports this claim.",
            ),
        ],
        weak_or_outdated_sources=[],
        insufficient_evidence=False,
    )


def test_report_writer_prompt_includes_all_context_blocks() -> None:
    """Prompt builder should organize plan, sources, findings, analysis, and fact-checks."""
    messages = build_report_writer_messages(
        research_topic="AI in Software Engineering",
        user_requirements="Include productivity and limitations",
        research_plan=_sample_plan(),
        findings=_sample_findings(),
        sources=_sample_sources(),
        analysis=_sample_analysis(),
        fact_checks=_sample_fact_checks(),
    )

    assert messages[0][0] == "system"
    assert "never present \"unsupported\"" in messages[0][1].lower()
    user_msg = messages[1][1]
    assert "<research_plan>" in user_msg
    assert "<sources>" in user_msg
    assert "<findings>" in user_msg
    assert "<analysis>" in user_msg
    assert "<fact_checks>" in user_msg
    assert "[S1]" in user_msg


def test_report_writer_generates_complete_structured_report_in_mock_mode() -> None:
    """Mock Mode report should contain all required headings, clickable URLs, and caveats."""
    agent = ReportWriterAgent(llm=MockChatModel())
    output = agent.run(
        research_topic="Generative AI in Software Engineering",
        user_requirements="Focus on productivity and trade-offs",
        research_plan=_sample_plan(),
        findings=_sample_findings(),
        sources=_sample_sources(),
        analysis=_sample_analysis(),
        fact_checks=_sample_fact_checks(),
    )

    assert isinstance(output, ReportWriterOutput)
    report = output.report
    assert isinstance(report, FinalReport)
    assert "Generative AI in Software Engineering" in report.title
    assert "2 retrieved source(s)" in report.executive_summary

    md = report.markdown_content
    for heading in [
        "## Executive Summary",
        "## Introduction",
        "## Research Objectives",
        "## Developer Productivity",
        "## Key Findings",
        "## Comparison of Viewpoints and Evidence Verification",
        "## Limitations",
        "## Conclusion",
        "## References",
    ]:
        assert heading in md

    assert "[Conflicting evidence]" in md
    assert "[Unsupported]" in md
    assert "[AI Productivity Benchmark](https://research.example.org/benchmark)" in md
    assert set(report.cited_source_ids) == {"S1", "S2"}
    assert output.errors == []


def test_report_writer_rejects_hallucinated_source_ids_and_fake_references() -> None:
    """Hallucinated [S#] tags and LLM-fabricated References URLs must be stripped/replaced."""

    def hallucinating_writer(_schema, _prompt):
        return FinalReport(
            title="AI Report [S999]",
            executive_summary="Summary citing valid [S1] and fake [S88].",
            markdown_content=(
                "# AI Report\n\n"
                "## Executive Summary\n\n"
                "Evidence shows speedups [S1] and fake metric [S88].\n\n"
                "## References\n\n"
                "- [S88] Fabricated Paper (https://fake.invalid/paper)"
            ),
            cited_source_ids=["S1", "S88", "S999"],
            limitations=["Sample size caveat [S77]."],
        )

    agent = ReportWriterAgent(llm=MockChatModel(structured_responder=hallucinating_writer))
    output = agent.run(
        research_topic="AI Engineering",
        findings=_sample_findings(),
        sources=_sample_sources(),
        fact_checks=_sample_fact_checks(),
    )

    report = output.report
    assert "[S999]" not in report.title
    assert "[S88]" not in report.executive_summary
    assert "[S88]" not in report.markdown_content
    assert "https://fake.invalid/paper" not in report.markdown_content
    assert "https://research.example.org/benchmark" in report.markdown_content
    assert report.cited_source_ids == ["S1"]
    assert "[S77]" not in " ".join(report.limitations)
    assert any("S88" in w for w in output.warnings)
    assert any("S999" in w for w in output.warnings)


def test_report_writer_handles_empty_inputs_without_calling_llm() -> None:
    """Empty sources and findings should skip LLM and return a transparent fallback report."""

    class ExplodingLLM(MockChatModel):
        def with_structured_output(self, schema):
            raise AssertionError("LLM should not be called when both sources and findings are empty")

    agent = ReportWriterAgent(llm=ExplodingLLM())
    output = agent.run(
        research_topic="Empty Topic",
        findings=[],
        sources=[],
    )

    assert output.errors == []
    assert output.report.cited_source_ids == []
    assert "no verified sources" in output.report.executive_summary.lower()
    assert any("no sources or findings" in w.lower() for w in output.warnings)


def test_report_writer_handles_llm_failure_with_verified_fallback() -> None:
    """If LLM fails, ReportWriterAgent should record the error and compile a structured fallback."""

    def failing_llm(_schema, _prompt):
        raise RuntimeError("Model overloaded")

    agent = ReportWriterAgent(llm=MockChatModel(structured_responder=failing_llm))
    output = agent.run(
        research_topic="AI Testing",
        research_plan=_sample_plan(),
        findings=_sample_findings(),
        sources=_sample_sources(),
        analysis=_sample_analysis(),
        fact_checks=_sample_fact_checks(),
    )

    assert len(output.errors) == 1
    assert "Model overloaded" in output.errors[0]
    assert "## References" in output.report.markdown_content
    assert set(output.report.cited_source_ids) == {"S1", "S2"}
    assert any("LLM error" in lim for lim in output.report.limitations)


def test_report_writer_run_on_state_updates_research_state() -> None:
    """run_on_state should populate final_report and mark workflow status completed."""
    state = create_initial_state(research_topic="Generative AI in Software Engineering")
    state["research_plan"] = _sample_plan()
    state["sources"] = _sample_sources()
    state["findings"] = _sample_findings()
    state["analysis"] = _sample_analysis()
    state["fact_checks"] = _sample_fact_checks()

    agent = ReportWriterAgent(llm=MockChatModel())
    update = agent.run_on_state(state)

    assert isinstance(update["final_report"], FinalReport)
    assert update["status"] == "completed"
    assert update["current_stage"] == "report_writer"
    assert update["stage_history"] == ["report_writer"]
    assert update["errors"] == []


def test_report_writer_avoids_verbatim_repeated_bullets_across_subtopics() -> None:
    """Identical finding bullets reused across subtopics should cross-reference rather than copy-paste verbatim."""
    sources = _sample_sources()[:1]
    plan = ResearchPlan(
        objective="Check non-repetition",
        subtopics=[
            SubtopicPlan(title="Subtopic A", search_queries=["q1"]),
            SubtopicPlan(title="Subtopic B", search_queries=["q2"]),
        ],
    )
    repeated = "AI tools reduced boilerplate coding time in controlled trials."
    findings = [
        ResearchFinding(subtopic="Subtopic A", summary=repeated, source_ids=["S1"]),
        ResearchFinding(subtopic="Subtopic B", summary=repeated, source_ids=["S1"]),
        ResearchFinding(
            subtopic="Subtopic B",
            summary="Distinct verification nuance from the same source.",
            source_ids=["S1"],
        ),
    ]

    output = ReportWriterAgent(llm=MockChatModel()).run(
        research_topic="AI Boilerplate",
        research_plan=plan,
        findings=findings,
        sources=sources,
    )

    md = output.report.markdown_content
    subtopics_part, key_findings_part = md.split("## Key Findings", maxsplit=1)
    assert subtopics_part.count(repeated) == 1
    assert key_findings_part.count(repeated) == 1
    assert "Corroborating evidence for **Subtopic B**" in subtopics_part
    assert "Distinct verification nuance from the same source. [S1]" in subtopics_part
