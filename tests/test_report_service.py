"""Unit tests for ReportService extraction, formatting, and file export."""

from __future__ import annotations

from pathlib import Path

import pytest

from graph.state import FinalReport
from services.llm_provider import MockChatModel
from services.report_service import (
    InvalidReportInputError,
    MissingReportError,
    ReportPackage,
    ReportService,
)
from services.research_service import ResearchService, ResearchServiceResult
from tools.source_extractor import SourceMetadata
from tools.web_search import MockSearchProvider


def _sample_service_result() -> ResearchServiceResult:
    service = ResearchService(
        llm=MockChatModel(),
        search_provider=MockSearchProvider(),
    )
    return service.execute(
        research_topic="AI in Software Testing",
        research_depth="Standard",
        max_subtopics=2,
        max_research_iterations=0,
    )


def test_extract_valid_report_from_service_result_and_does_not_mutate_input() -> None:
    """extract() should build ReportPackage from ResearchServiceResult without mutating it."""
    result = _sample_service_result()
    assert result.final_report is not None
    original_md = result.final_report.markdown_content
    original_cited = list(result.final_report.cited_source_ids)

    report_service = ReportService()
    package = report_service.extract(result)

    assert isinstance(package, ReportPackage)
    assert package.title == result.final_report.title
    assert package.research_topic == "AI in Software Testing"
    assert package.source_count == len(result.sources)
    assert package.word_count > 0
    assert package.cited_source_ids == original_cited
    assert result.final_report.markdown_content == original_md


def test_markdown_and_plain_text_formatting_preserve_citations_and_urls() -> None:
    """Markdown and plain-text outputs should preserve [S#] citations and reference URLs."""
    report = FinalReport(
        title="Software Testing Report",
        executive_summary="Automated testing improves speed [S1].",
        markdown_content=(
            "# Software Testing Report\n\n"
            "## Executive Summary\n\n"
            "**Key finding:** Automated testing improves speed [S1].\n"
        ),
        cited_source_ids=["S1"],
        limitations=["Mock data only."],
    )
    sources = [
        SourceMetadata(
            source_id="S1",
            title="Testing Survey 2026",
            url="https://research.example.org/testing-survey",
            publisher="research.example.org",
            published_date="2026-04-01",
            retrieved_info="Surveyed teams reported faster regression runs.",
            subtopic="Automated Testing",
        )
    ]

    report_service = ReportService()
    md_with_header = report_service.to_markdown(
        report,
        sources=sources,
        include_metadata_header=True,
    )
    plain = report_service.to_plain_text(report, sources=sources)

    assert "<!-- Topic:" in md_with_header
    assert "## References" in md_with_header
    assert "[Testing Survey 2026](https://research.example.org/testing-survey)" in md_with_header
    assert "original" not in report.markdown_content
    assert "## References" not in report.markdown_content  # Original FinalReport untouched

    assert "**Key finding:**" not in plain
    assert "Key finding: Automated testing improves speed [S1]." in plain
    assert "Testing Survey 2026 (https://research.example.org/testing-survey)" in plain


def test_export_markdown_and_text_files(tmp_path: Path) -> None:
    """export_markdown and export_text should write UTF-8 files with safe names."""
    result = _sample_service_result()
    report_service = ReportService()

    md_path = report_service.export_markdown(
        result,
        output_dir=tmp_path,
        filename="AI Testing: Summary? <v1>",
    )
    txt_path = report_service.export_text(
        result,
        output_dir=tmp_path,
    )

    assert md_path.exists()
    assert md_path.parent == tmp_path.resolve()
    assert md_path.suffix == ".md"
    assert "<" not in md_path.name and ":" not in md_path.name
    md_content = md_path.read_text(encoding="utf-8")
    assert "## Executive Summary" in md_content
    assert "## References" in md_content

    assert txt_path.exists()
    assert txt_path.parent == tmp_path.resolve()
    assert txt_path.suffix == ".txt"
    txt_content = txt_path.read_text(encoding="utf-8")
    assert "Executive Summary" in txt_content
    assert "[S1]" in txt_content


def test_sanitize_filename_prevents_path_traversal_and_invalid_chars() -> None:
    """sanitize_filename should neutralize traversal paths, unsafe chars, and handle blanks."""
    traversal = ReportService.sanitize_filename("../../etc/passwd", extension="md")
    assert ".." not in traversal
    assert "/" not in traversal and "\\" not in traversal
    assert traversal == "etc_passwd.md"

    assert (
        ReportService.sanitize_filename('Report: "AI/ML" * 2026?', extension="txt")
        == "Report_AI_ML_2026.txt"
    )
    assert ReportService.sanitize_filename("   ...   ", extension="md") == "research_report.md"

    with pytest.raises(InvalidReportInputError, match="Unsupported export format"):
        ReportService.sanitize_filename("report", extension="pdf")  # type: ignore[arg-type]


def test_missing_empty_and_invalid_inputs_raise_explicit_errors(tmp_path: Path) -> None:
    """Missing reports, blank content, and wrong input types should raise clear errors."""
    report_service = ReportService()

    failed_result = ResearchServiceResult(
        success=False,
        status="failed",
        research_topic="Failed Run",
        final_report=None,
        errors=["Workflow failed"],
    )
    with pytest.raises(MissingReportError, match="does not contain a completed FinalReport"):
        report_service.extract(failed_result)

    blank_report = FinalReport.model_construct(
        title="   ",
        executive_summary="Summary",
        markdown_content="   ",
        cited_source_ids=[],
        limitations=[],
    )
    with pytest.raises(MissingReportError, match="must not be empty"):
        report_service.to_markdown(blank_report)

    with pytest.raises(InvalidReportInputError, match="Expected ResearchServiceResult or FinalReport"):
        report_service.extract({"title": "Not a model"})  # type: ignore[arg-type]

    with pytest.raises(InvalidReportInputError, match="Unsupported export format"):
        report_service.export_report(_sample_service_result(), fmt="pdf", output_dir=tmp_path)  # type: ignore[arg-type]
