"""UI-independent service for extracting, formatting, and exporting research reports."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from graph.state import FinalReport
from services.research_service import ResearchServiceResult
from tools.source_extractor import SourceMetadata

ExportFormat = Literal["md", "txt"]

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_REFERENCES_HEADING_RE = re.compile(r"^##\s+References\b", re.IGNORECASE | re.MULTILINE)


class ReportServiceError(Exception):
    """Base exception for ReportService errors."""


class MissingReportError(ReportServiceError):
    """Raised when a research result has no FinalReport or has empty content."""


class InvalidReportInputError(ReportServiceError):
    """Raised when an invalid input object, format, or filename is provided."""


class ReportPackage(BaseModel):
    """Extracted report content and summary metadata for UI rendering or export."""

    title: str
    executive_summary: str
    markdown_content: str
    plain_text_content: str
    cited_source_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    sources: list[SourceMetadata] = Field(default_factory=list)
    research_topic: str = ""
    research_depth: str = "Standard"
    generated_at: str
    word_count: int = Field(ge=0)
    source_count: int = Field(ge=0)


class ReportService:
    """Extracts, formats (Markdown/TXT), and safely exports completed research reports."""

    def extract(
        self,
        source: ResearchServiceResult | FinalReport,
        sources: list[SourceMetadata] | None = None,
    ) -> ReportPackage:
        """Extract report content and metadata without mutating the input object."""
        report, resolved_sources, topic, depth = self._unwrap_source(source, sources)
        markdown_text = self._prepare_markdown(report, resolved_sources)
        plain_text = self._markdown_to_plain_text(markdown_text)

        return ReportPackage(
            title=report.title.strip(),
            executive_summary=report.executive_summary.strip(),
            markdown_content=markdown_text,
            plain_text_content=plain_text,
            cited_source_ids=list(report.cited_source_ids),
            limitations=list(report.limitations),
            sources=list(resolved_sources),
            research_topic=topic,
            research_depth=depth,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            word_count=len(plain_text.split()),
            source_count=len(resolved_sources),
        )

    def to_markdown(
        self,
        source: ResearchServiceResult | FinalReport,
        sources: list[SourceMetadata] | None = None,
        include_metadata_header: bool = False,
    ) -> str:
        """Return formatted Markdown for the report, optionally with a metadata header."""
        package = self.extract(source, sources=sources)
        if not include_metadata_header:
            return package.markdown_content.rstrip() + "\n"

        cited = ", ".join(package.cited_source_ids) if package.cited_source_ids else "None"
        header_lines = [
            f"<!-- Topic: {package.research_topic or package.title} | "
            f"Depth: {package.research_depth} | "
            f"Cited Sources: {cited} | "
            f"Generated: {package.generated_at} -->",
            "",
        ]
        return "\n".join(header_lines) + package.markdown_content.rstrip() + "\n"

    def to_plain_text(
        self,
        source: ResearchServiceResult | FinalReport,
        sources: list[SourceMetadata] | None = None,
    ) -> str:
        """Return readable plain-text representation preserving citations and reference URLs."""
        package = self.extract(source, sources=sources)
        return package.plain_text_content.rstrip() + "\n"

    @staticmethod
    def sanitize_filename(
        name: str,
        extension: ExportFormat = "md",
        max_length: int = 80,
    ) -> str:
        """Convert an arbitrary title or filename into a safe filesystem filename."""
        ext = extension.lower().lstrip(".")
        if ext not in {"md", "txt"}:
            raise InvalidReportInputError(f"Unsupported export format: '{extension}'.")

        raw_name = str(name or "").strip().replace("..", "_")
        for suffix in (".md", ".markdown", ".txt"):
            if raw_name.lower().endswith(suffix):
                raw_name = raw_name[: -len(suffix)]
                break

        slug = _UNSAFE_FILENAME_RE.sub("_", raw_name)
        slug = re.sub(r"_+", "_", slug).strip("._-")
        if not slug:
            slug = "research_report"

        slug = slug[:max_length].rstrip("._-") or "research_report"
        return f"{slug}.{ext}"

    def export_report(
        self,
        source: ResearchServiceResult | FinalReport,
        fmt: ExportFormat = "md",
        output_dir: Path | str = Path("generated_reports"),
        filename: str | None = None,
        sources: list[SourceMetadata] | None = None,
        include_metadata_header: bool = False,
    ) -> Path:
        """Write formatted report (.md or .txt) to output_dir using a sanitized filename."""
        if fmt not in {"md", "txt"}:
            raise InvalidReportInputError(f"Unsupported export format: '{fmt}'.")

        package = self.extract(source, sources=sources)
        base_name = filename if filename is not None else (package.research_topic or package.title)
        safe_name = self.sanitize_filename(base_name, extension=fmt)

        target_dir = Path(output_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = (target_dir / safe_name).resolve()

        if target_path.parent != target_dir:
            raise InvalidReportInputError("Invalid export path outside target directory.")

        content = (
            self.to_markdown(
                source,
                sources=sources,
                include_metadata_header=include_metadata_header,
            )
            if fmt == "md"
            else self.to_plain_text(source, sources=sources)
        )
        target_path.write_text(content, encoding="utf-8")
        return target_path

    def export_markdown(
        self,
        source: ResearchServiceResult | FinalReport,
        output_dir: Path | str = Path("generated_reports"),
        filename: str | None = None,
        sources: list[SourceMetadata] | None = None,
        include_metadata_header: bool = False,
    ) -> Path:
        """Export the report as a Markdown (.md) file."""
        return self.export_report(
            source=source,
            fmt="md",
            output_dir=output_dir,
            filename=filename,
            sources=sources,
            include_metadata_header=include_metadata_header,
        )

    def export_text(
        self,
        source: ResearchServiceResult | FinalReport,
        output_dir: Path | str = Path("generated_reports"),
        filename: str | None = None,
        sources: list[SourceMetadata] | None = None,
    ) -> Path:
        """Export the report as a plain-text (.txt) file."""
        return self.export_report(
            source=source,
            fmt="txt",
            output_dir=output_dir,
            filename=filename,
            sources=sources,
        )

    @staticmethod
    def _unwrap_source(
        source: Any,
        sources: list[SourceMetadata] | None,
    ) -> tuple[FinalReport, list[SourceMetadata], str, str]:
        """Validate input type and extract FinalReport plus associated source metadata."""
        if isinstance(source, ResearchServiceResult):
            if source.final_report is None:
                raise MissingReportError(
                    "ResearchServiceResult does not contain a completed FinalReport."
                )
            report = source.final_report
            resolved_sources = list(sources if sources is not None else source.sources)
            topic = source.research_topic
            depth = source.research_depth
        elif isinstance(source, FinalReport):
            report = source
            resolved_sources = list(sources or [])
            topic = ""
            depth = "Standard"
        else:
            raise InvalidReportInputError(
                "Expected ResearchServiceResult or FinalReport, "
                f"got {type(source).__name__}."
            )

        if not report.title.strip() or not report.markdown_content.strip():
            raise MissingReportError("FinalReport title and markdown_content must not be empty.")

        return report, resolved_sources, topic, depth

    @staticmethod
    def _prepare_markdown(
        report: FinalReport,
        sources: list[SourceMetadata],
    ) -> str:
        """Ensure Markdown includes a References section when sources exist, without mutating input."""
        markdown = report.markdown_content.strip()
        if sources and not _REFERENCES_HEADING_RE.search(markdown):
            ref_lines = ["", "## References", ""]
            for src in sources:
                published = src.published_date or "Date unknown"
                ref_lines.append(
                    f"- **[{src.source_id}]** [{src.title}]({src.url}) — {src.publisher} ({published})"
                )
            markdown = markdown + "\n" + "\n".join(ref_lines)
        return markdown

    @staticmethod
    def _markdown_to_plain_text(markdown: str) -> str:
        """Convert Markdown syntax to readable plain text while preserving URLs and [S#] citations."""
        text = _MD_LINK_RE.sub(r"\1 (\2)", markdown)

        def format_heading(match: re.Match[str]) -> str:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1:
                return f"{heading}\n{'=' * len(heading)}"
            if level == 2:
                return f"{heading}\n{'-' * len(heading)}"
            return heading.upper()

        text = _HEADING_RE.sub(format_heading, text)
        text = _BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)
        text = _INLINE_CODE_RE.sub(r"\1", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
