"""Research Agent implementation for querying search tools and extracting grounded findings."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from prompts.researcher_prompt import build_researcher_messages
from services.llm_provider import MockChatModel, get_llm
from tools.source_extractor import SourceMetadata
from tools.web_search import SearchError, SearchProvider, get_search_provider


class ResearchFinding(BaseModel):
    """A single factual finding backed by one or more retrieved Source IDs."""

    subtopic: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)
    confidence_note: str | None = Field(default=None)


class LLMResearchFindings(BaseModel):
    """Structured output schema filled by the LLM during source synthesis."""

    findings: list[ResearchFinding] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class ResearchOutput(BaseModel):
    """Complete structured output returned by the Research Agent."""

    subtopic: str
    queries_executed: list[str] = Field(default_factory=list)
    sources: list[SourceMetadata] = Field(default_factory=list)
    findings: list[ResearchFinding] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ResearchAgent:
    """Executes web searches for a subtopic and extracts source-grounded findings."""

    def __init__(
        self,
        llm: Any | None = None,
        search_provider: SearchProvider | None = None,
    ) -> None:
        self.llm = llm if llm is not None else get_llm()
        self.search_provider = (
            search_provider if search_provider is not None else get_search_provider()
        )

    def run(
        self,
        subtopic: str,
        queries: list[str],
        max_results_per_query: int = 3,
        start_source_index: int = 1,
    ) -> ResearchOutput:
        """Search the web for the given queries and synthesize validated findings."""
        clean_subtopic = subtopic.strip()
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_subtopic:
            raise ValueError("subtopic must not be empty.")
        if not clean_queries:
            raise ValueError("queries must contain at least one non-empty search query.")

        collected_sources: list[SourceMetadata] = []
        seen_urls: set[str] = set()
        errors: list[str] = []
        next_index = start_source_index

        for query in clean_queries:
            try:
                response = self.search_provider.search(
                    query=query,
                    subtopic=clean_subtopic,
                    max_results=max_results_per_query,
                    start_index=next_index,
                )
            except SearchError as exc:
                errors.append(f"Search failed for query '{query}': {exc}")
                continue

            for src in response.sources:
                if src.url in seen_urls:
                    continue
                seen_urls.add(src.url)
                reassigned = src.model_copy(update={"source_id": f"S{next_index}"})
                collected_sources.append(reassigned)
                next_index += 1

        if not collected_sources:
            gaps = [f"No sources were retrieved for subtopic '{clean_subtopic}'."]
            return ResearchOutput(
                subtopic=clean_subtopic,
                queries_executed=clean_queries,
                sources=[],
                findings=[],
                gaps=gaps,
                errors=errors,
            )

        raw_synthesis, llm_errors = self._synthesize(clean_subtopic, clean_queries, collected_sources)
        errors.extend(llm_errors)

        valid_ids = {src.source_id for src in collected_sources}
        validated_findings: list[ResearchFinding] = []
        gaps = list(raw_synthesis.gaps)

        for finding in raw_synthesis.findings:
            filtered_ids = [sid for sid in finding.source_ids if sid in valid_ids]
            if not filtered_ids:
                errors.append(
                    "Discarded finding referencing unknown source IDs: "
                    f"{finding.source_ids}"
                )
                continue
            validated_findings.append(
                finding.model_copy(
                    update={"subtopic": clean_subtopic, "source_ids": filtered_ids}
                )
            )

        return ResearchOutput(
            subtopic=clean_subtopic,
            queries_executed=clean_queries,
            sources=collected_sources,
            findings=validated_findings,
            gaps=gaps,
            errors=errors,
        )

    def _synthesize(
        self,
        subtopic: str,
        queries: list[str],
        sources: list[SourceMetadata],
    ) -> tuple[LLMResearchFindings, list[str]]:
        """Invoke the LLM (or default mock synthesis) to turn sources into findings."""
        if isinstance(self.llm, MockChatModel) and self.llm.structured_responder is None:
            return self._build_mock_findings(subtopic, sources), []

        messages = build_researcher_messages(subtopic=subtopic, queries=queries, sources=sources)
        try:
            structured_llm = self.llm.with_structured_output(LLMResearchFindings)
            result = structured_llm.invoke(messages)
            if isinstance(result, LLMResearchFindings):
                return result, []
            return LLMResearchFindings.model_validate(result), []
        except Exception as exc:
            return (
                LLMResearchFindings(
                    findings=[],
                    gaps=[f"Synthesis failed for '{subtopic}'; raw sources were preserved."],
                ),
                [f"LLM synthesis failed for subtopic '{subtopic}': {exc}"],
            )

    @staticmethod
    def _build_mock_findings(
        subtopic: str,
        sources: list[SourceMetadata],
    ) -> LLMResearchFindings:
        """Create deterministic source-grounded findings when running in default Mock Mode."""
        findings = [
            ResearchFinding(
                subtopic=subtopic,
                summary=(
                    f"Based on {src.publisher} ({src.title}), {src.retrieved_info}"
                ),
                source_ids=[src.source_id],
                confidence_note="Mock synthesis derived directly from retrieved mock source.",
            )
            for src in sources
        ]
        return LLMResearchFindings(
            findings=findings,
            gaps=[f"Mock Mode active: verify '{subtopic}' against live web sources when ready."],
        )
