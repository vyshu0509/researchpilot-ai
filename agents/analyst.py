"""Analysis Agent for synthesizing findings, patterns, agreements, and conflicts."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from agents.researcher import ResearchFinding
from graph.state import AnalysisResult, ResearchState
from prompts.analyst_prompt import build_analyst_messages
from services.llm_provider import MockChatModel, get_llm
from tools.source_extractor import SourceMetadata

_CITATION_TAG_RE = re.compile(r"\[(S\d+)\]")


class AnalystOutput(BaseModel):
    """Structured wrapper returned by AnalysisAgent.run()."""

    analysis: AnalysisResult
    referenced_source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class AnalysisAgent:
    """Synthesizes collected findings and sources into a structured AnalysisResult."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm if llm is not None else get_llm()

    def run(
        self,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
        research_topic: str = "",
    ) -> AnalystOutput:
        """Analyze findings and sources, preserving valid Source ID traceability."""
        valid_source_ids = {src.source_id for src in sources}
        warnings: list[str] = []

        if not findings:
            warnings.append("No findings provided for analysis; skipped LLM call.")
            gap_msg = (
                "No research findings were available to analyze."
                if not sources
                else "Sources were retrieved, but no synthesized findings were provided."
            )
            return AnalystOutput(
                analysis=AnalysisResult(
                    research_gaps=[gap_msg],
                    interpretation_notes=[
                        "Insufficient synthesized findings to draw analytical conclusions."
                    ],
                ),
                referenced_source_ids=[],
                warnings=warnings,
                errors=[],
            )

        clean_findings, finding_warnings = self._filter_valid_findings(findings, valid_source_ids)
        warnings.extend(finding_warnings)

        if not clean_findings:
            warnings.append("All incoming findings referenced unknown source IDs.")
            return AnalystOutput(
                analysis=AnalysisResult(
                    research_gaps=["No findings with valid source citations remained for analysis."],
                ),
                referenced_source_ids=[],
                warnings=warnings,
                errors=[],
            )

        raw_analysis, llm_errors = self._synthesize_analysis(
            research_topic=research_topic.strip() or "Research Synthesis",
            findings=clean_findings,
            sources=sources,
        )

        sanitized_analysis, referenced_ids, citation_warnings = self._validate_citations(
            analysis=raw_analysis,
            valid_source_ids=valid_source_ids,
        )
        warnings.extend(citation_warnings)

        return AnalystOutput(
            analysis=sanitized_analysis,
            referenced_source_ids=referenced_ids,
            warnings=warnings,
            errors=llm_errors,
        )

    def run_on_state(self, state: ResearchState) -> dict[str, Any]:
        """Run analysis on shared ResearchState and return a partial state update dict."""
        output = self.run(
            findings=list(state.get("findings") or []),
            sources=list(state.get("sources") or []),
            research_topic=state.get("research_topic", ""),
        )
        return {
            "analysis": output.analysis,
            "status": "analyzing",
            "current_stage": "analyst",
            "stage_history": ["analyst"],
            "warnings": output.warnings,
            "errors": output.errors,
        }

    def _synthesize_analysis(
        self,
        research_topic: str,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
    ) -> tuple[AnalysisResult, list[str]]:
        """Invoke the LLM (or default mock synthesis) to produce an AnalysisResult."""
        if isinstance(self.llm, MockChatModel) and self.llm.structured_responder is None:
            return self._build_mock_analysis(research_topic, findings, sources), []

        messages = build_analyst_messages(
            research_topic=research_topic,
            findings=findings,
            sources=sources,
        )
        try:
            structured_llm = self.llm.with_structured_output(AnalysisResult)
            result = structured_llm.invoke(messages)
            if isinstance(result, AnalysisResult):
                return result, []
            return AnalysisResult.model_validate(result), []
        except Exception as exc:
            fallback = AnalysisResult(
                themes=[f"Collected evidence spans {len({f.subtopic for f in findings})} subtopic(s)."],
                research_gaps=[
                    "Automated LLM synthesis failed; manual review of collected findings is required."
                ],
                interpretation_notes=[
                    "No analytical interpretation generated due to synthesis error."
                ],
            )
            return fallback, [f"Analysis LLM call failed: {exc}"]

    @staticmethod
    def _filter_valid_findings(
        findings: list[ResearchFinding],
        valid_source_ids: set[str],
    ) -> tuple[list[ResearchFinding], list[str]]:
        """Keep only findings whose cited source IDs exist in the provided sources."""
        if not valid_source_ids:
            return [], ["No valid sources provided to verify finding citations."]

        kept: list[ResearchFinding] = []
        warnings: list[str] = []
        for finding in findings:
            valid_ids = [sid for sid in finding.source_ids if sid in valid_source_ids]
            dropped = [sid for sid in finding.source_ids if sid not in valid_source_ids]
            if dropped:
                warnings.append(
                    f"Removed unverified source ID(s) {dropped} from finding in '{finding.subtopic}'."
                )
            if valid_ids:
                kept.append(finding.model_copy(update={"source_ids": valid_ids}))
        return kept, warnings

    @staticmethod
    def _validate_citations(
        analysis: AnalysisResult,
        valid_source_ids: set[str],
    ) -> tuple[AnalysisResult, list[str], list[str]]:
        """Strip any hallucinated [S#] tags from AnalysisResult and track valid cited IDs."""
        referenced: list[str] = []
        warnings: list[str] = []
        unknown_seen: set[str] = set()

        def clean_list(items: list[str]) -> list[str]:
            cleaned_items: list[str] = []
            for text in items:
                stripped = text.strip()
                if not stripped:
                    continue

                def replace_tag(match: re.Match[str]) -> str:
                    sid = match.group(1)
                    if sid in valid_source_ids:
                        if sid not in referenced:
                            referenced.append(sid)
                        return f"[{sid}]"
                    if sid not in unknown_seen:
                        unknown_seen.add(sid)
                        warnings.append(
                            f"Stripped unverified citation [{sid}] from analysis output."
                        )
                    return ""

                updated = _CITATION_TAG_RE.sub(replace_tag, stripped)
                updated = re.sub(r"\s{2,}", " ", updated).strip()
                if updated:
                    cleaned_items.append(updated)
            return cleaned_items

        sanitized = AnalysisResult(
            themes=clean_list(analysis.themes),
            agreements=clean_list(analysis.agreements),
            disagreements=clean_list(analysis.disagreements),
            key_insights=clean_list(analysis.key_insights),
            research_gaps=clean_list(analysis.research_gaps),
            interpretation_notes=clean_list(analysis.interpretation_notes),
        )
        return sanitized, referenced, warnings

    @staticmethod
    def _build_mock_analysis(
        research_topic: str,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
    ) -> AnalysisResult:
        """Build deterministic, source-grounded analysis when running in Mock Mode."""
        by_subtopic: dict[str, list[ResearchFinding]] = defaultdict(list)
        for finding in findings:
            by_subtopic[finding.subtopic].append(finding)

        themes: list[str] = []
        agreements: list[str] = []
        disagreements: list[str] = []
        key_insights: list[str] = []

        for subtopic, items in by_subtopic.items():
            sub_ids: list[str] = []
            for item in items:
                for sid in item.source_ids:
                    if sid not in sub_ids:
                        sub_ids.append(sid)
            cite_str = "".join(f"[{sid}]" for sid in sub_ids)
            themes.append(f"{subtopic}: {len(items)} finding(s) documented {cite_str}.")

            if len(sub_ids) >= 2:
                agreements.append(
                    f"Multiple sources in {subtopic} identify measurable workflow changes [{sub_ids[0]}][{sub_ids[1]}]."
                )
                disagreements.append(
                    f"Sources in {subtopic} balance reported gains [{sub_ids[0]}] against verification overhead and methodological limits [{sub_ids[1]}]."
                )
            elif sub_ids:
                key_insights.append(
                    f"Single-source evidence available for {subtopic} [{sub_ids[0]}]; corroboration needed."
                )

        all_ids = [src.source_id for src in sources]
        if all_ids:
            lead_cite = "".join(f"[{sid}]" for sid in all_ids[:3])
            key_insights.append(
                f"Evidence across {len(by_subtopic)} subtopic(s) for '{research_topic}' highlights both adoption benefits and operational constraints {lead_cite}."
            )

        research_gaps = [
            f"Mock Mode synthesis across {len(sources)} source(s); verify longitudinal empirical data in live mode."
        ]
        interpretation_notes = [
            "Analytical interpretation: benefits appear context-dependent and closely tied to human verification practices."
        ]

        return AnalysisResult(
            themes=themes,
            agreements=agreements,
            disagreements=disagreements,
            key_insights=key_insights,
            research_gaps=research_gaps,
            interpretation_notes=interpretation_notes,
        )
