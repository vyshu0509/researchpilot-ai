"""Report Writer Agent for producing verified, structured Markdown research reports."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from agents.researcher import ResearchFinding
from graph.state import (
    AnalysisResult,
    FactCheckResult,
    FinalReport,
    ResearchPlan,
    ResearchState,
)
from prompts.report_writer_prompt import build_report_writer_messages
from services.llm_provider import MockChatModel, get_llm
from tools.source_extractor import SourceMetadata

_CITATION_TAG_RE = re.compile(r"\[(S\d+)\]")
_REFERENCES_SECTION_RE = re.compile(r"\n##\s+References\b[\s\S]*$", re.IGNORECASE)


class ReportWriterOutput(BaseModel):
    """Structured wrapper returned by ReportWriterAgent.run()."""

    report: FinalReport
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ReportWriterAgent:
    """Synthesizes research plan, findings, analysis, and fact-checks into a FinalReport."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm if llm is not None else get_llm()

    def run(
        self,
        research_topic: str,
        user_requirements: str = "",
        research_plan: ResearchPlan | None = None,
        findings: list[ResearchFinding] | None = None,
        sources: list[SourceMetadata] | None = None,
        analysis: AnalysisResult | None = None,
        fact_checks: FactCheckResult | None = None,
        fact_check_failed: bool = False,
    ) -> ReportWriterOutput:
        """Generate a citation-verified FinalReport from collected workflow artifacts."""
        clean_topic = research_topic.strip() or "Research Report"
        clean_reqs = user_requirements.strip()
        source_list = list(sources or [])
        finding_list = list(findings or [])
        warnings: list[str] = []

        if not source_list and not finding_list:
            warnings.append(
                "No sources or findings provided to ReportWriterAgent; generated minimal fallback report."
            )
            fallback = self._build_empty_input_report(
                research_topic=clean_topic,
                user_requirements=clean_reqs,
                research_plan=research_plan,
                analysis=analysis,
                fact_checks=fact_checks,
            )
            return ReportWriterOutput(report=fallback, warnings=warnings, errors=[])

        raw_report, llm_errors = self._generate_report(
            research_topic=clean_topic,
            user_requirements=clean_reqs,
            research_plan=research_plan,
            findings=finding_list,
            sources=source_list,
            analysis=analysis,
            fact_checks=fact_checks,
            fact_check_failed=fact_check_failed,
        )

        finalized, citation_warnings = self._validate_and_finalize_report(
            raw_report=raw_report,
            sources=source_list,
            fact_checks=fact_checks,
            fact_check_failed=fact_check_failed,
        )
        warnings.extend(citation_warnings)

        return ReportWriterOutput(
            report=finalized,
            warnings=warnings,
            errors=llm_errors,
        )

    def run_on_state(self, state: ResearchState) -> dict[str, Any]:
        """Generate FinalReport from shared ResearchState and return a partial state update dict."""
        output = self.run(
            research_topic=state.get("research_topic", ""),
            user_requirements=state.get("user_requirements", ""),
            research_plan=state.get("research_plan"),
            findings=list(state.get("findings") or []),
            sources=list(state.get("sources") or []),
            analysis=state.get("analysis"),
            fact_checks=state.get("fact_checks"),
            fact_check_failed=bool(state.get("fact_check_failed", False)),
        )
        return {
            "final_report": output.report,
            "status": "completed",
            "current_stage": "report_writer",
            "stage_history": ["report_writer"],
            "warnings": output.warnings,
            "errors": output.errors,
        }

    def _generate_report(
        self,
        research_topic: str,
        user_requirements: str,
        research_plan: ResearchPlan | None,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
        analysis: AnalysisResult | None,
        fact_checks: FactCheckResult | None,
        fact_check_failed: bool = False,
    ) -> tuple[FinalReport, list[str]]:
        """Invoke the LLM (or deterministic Mock Mode writer) to draft FinalReport."""
        if isinstance(self.llm, MockChatModel) and self.llm.structured_responder is None:
            return (
                self._build_structured_report(
                    research_topic=research_topic,
                    user_requirements=user_requirements,
                    research_plan=research_plan,
                    findings=findings,
                    sources=sources,
                    analysis=analysis,
                    fact_checks=fact_checks,
                    fact_check_failed=fact_check_failed,
                ),
                [],
            )

        messages = build_report_writer_messages(
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_plan=research_plan,
            findings=findings,
            sources=sources,
            analysis=analysis,
            fact_checks=fact_checks,
            fact_check_failed=fact_check_failed,
        )
        try:
            structured_llm = self.llm.with_structured_output(FinalReport)
            result = structured_llm.invoke(messages)
            if isinstance(result, FinalReport):
                return result, []
            return FinalReport.model_validate(result), []
        except Exception as exc:
            fallback = self._build_structured_report(
                research_topic=research_topic,
                user_requirements=user_requirements,
                research_plan=research_plan,
                findings=findings,
                sources=sources,
                analysis=analysis,
                fact_checks=fact_checks,
                fact_check_failed=fact_check_failed,
                extra_limitation=(
                    "Automated narrative drafting encountered an LLM error; "
                    "a structured fallback report was compiled directly from verified evidence."
                ),
            )
            return fallback, [f"Report Writer LLM call failed: {exc}"]

    def _validate_and_finalize_report(
        self,
        raw_report: FinalReport,
        sources: list[SourceMetadata],
        fact_checks: FactCheckResult | None,
        fact_check_failed: bool = False,
    ) -> tuple[FinalReport, list[str]]:
        """Strip unverified [S#] citations and rebuild References strictly from real sources."""
        valid_ids = {src.source_id for src in sources}
        warnings: list[str] = []
        unknown_seen: set[str] = set()
        cited_in_text: list[str] = []

        def clean_citations(text: str) -> str:
            def replace_tag(match: re.Match[str]) -> str:
                sid = match.group(1)
                if sid in valid_ids:
                    if sid not in cited_in_text:
                        cited_in_text.append(sid)
                    return f"[{sid}]"
                if sid not in unknown_seen:
                    unknown_seen.add(sid)
                    warnings.append(
                        f"Removed hallucinated citation [{sid}] from generated report."
                    )
                return ""

            updated = _CITATION_TAG_RE.sub(replace_tag, text)
            return re.sub(r"[ \t]{2,}", " ", updated).strip()

        clean_title = clean_citations(raw_report.title) or "Research Report"
        clean_summary = clean_citations(raw_report.executive_summary)
        # Strip any LLM-authored References section so only verified URLs appear in Bibliography.
        body_without_refs = _REFERENCES_SECTION_RE.sub("", raw_report.markdown_content).rstrip()
        clean_body = clean_citations(body_without_refs)
        clean_limitations = [
            cleaned
            for item in raw_report.limitations
            if (cleaned := clean_citations(item))
        ]

        if fact_check_failed:
            verification_note = (
                "Automated fact verification could not be completed due to an execution error; "
                "claims remain unverified by the Fact-Checking Agent."
            )
            if not any("fact verification could not be completed" in lim.lower() for lim in clean_limitations):
                clean_limitations.append(verification_note)
        elif fact_checks and fact_checks.insufficient_evidence:
            evidence_note = (
                "Fact-checking flagged insufficient evidence for one or more claims; "
                "additional verification is recommended."
            )
            if not any("insufficient evidence" in lim.lower() for lim in clean_limitations):
                clean_limitations.append(evidence_note)

        # Validate explicit cited_source_ids list and merge with valid citations used in prose.
        final_cited_ids: list[str] = list(cited_in_text)
        for sid in raw_report.cited_source_ids:
            if sid in valid_ids:
                if sid not in final_cited_ids:
                    final_cited_ids.append(sid)
            elif sid not in unknown_seen:
                unknown_seen.add(sid)
                warnings.append(
                    f"Removed non-existent source ID '{sid}' from cited_source_ids."
                )

        references_md = self._render_references_markdown(sources)
        final_markdown = f"{clean_body}\n\n{references_md}".strip()

        return (
            FinalReport(
                title=clean_title,
                executive_summary=clean_summary,
                markdown_content=final_markdown,
                cited_source_ids=final_cited_ids,
                limitations=clean_limitations,
            ),
            warnings,
        )

    @staticmethod
    def _render_references_markdown(sources: list[SourceMetadata]) -> str:
        """Render a deterministic Markdown References section using only real SourceMetadata."""
        if not sources:
            return "## References\n\nNo verified web sources were retrieved for this report."

        lines = ["## References", ""]
        for src in sources:
            published = src.published_date or "Date unknown"
            lines.append(
                f"- **[{src.source_id}]** [{src.title}]({src.url}) — {src.publisher} ({published})"
            )
        return "\n".join(lines)

    def _build_empty_input_report(
        self,
        research_topic: str,
        user_requirements: str,
        research_plan: ResearchPlan | None,
        analysis: AnalysisResult | None,
        fact_checks: FactCheckResult | None,
    ) -> FinalReport:
        """Create a transparent report when no sources or findings were collected."""
        return self._build_structured_report(
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_plan=research_plan,
            findings=[],
            sources=[],
            analysis=analysis,
            fact_checks=fact_checks,
            extra_limitation="No web sources or research findings were available to substantiate claims.",
        )

    def _build_structured_report(
        self,
        research_topic: str,
        user_requirements: str,
        research_plan: ResearchPlan | None,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
        analysis: AnalysisResult | None,
        fact_checks: FactCheckResult | None,
        extra_limitation: str | None = None,
        fact_check_failed: bool = False,
    ) -> FinalReport:
        """Deterministically assemble a complete, verifiable Markdown report."""
        title = f"Research Report: {research_topic}"
        valid_ids = {s.source_id for s in sources}

        findings_by_subtopic: dict[str, list[ResearchFinding]] = defaultdict(list)
        for f in findings:
            findings_by_subtopic[f.subtopic].append(f)

        supported_count = 0
        partial_count = 0
        conflict_count = 0
        unsupported_count = 0
        if fact_checks:
            for chk in fact_checks.claim_checks:
                if chk.status == "Supported by sources":
                    supported_count += 1
                elif chk.status == "Partially supported":
                    partial_count += 1
                elif chk.status == "Conflicting evidence":
                    conflict_count += 1
                elif chk.status in {"Unsupported", "Requires additional research"}:
                    unsupported_count += 1

        if sources:
            lead_cites = "".join(f"[{s.source_id}]" for s in sources[:3])
            executive_summary = (
                f"This report synthesizes evidence on '{research_topic}' across "
                f"{len(sources)} retrieved source(s) and {len(findings)} finding(s) {lead_cites}. "
            )
            if fact_check_failed:
                executive_summary += (
                    "Automated fact verification could not be completed due to an execution error; "
                    "collected claims remain unverified."
                )
            elif fact_checks and fact_checks.claim_checks:
                executive_summary += (
                    f"Verification classified {supported_count} claim(s) as supported, "
                    f"{partial_count} as partially supported, {conflict_count} with conflicting evidence, "
                    f"and {unsupported_count} as unsupported or requiring further research."
                )
        else:
            executive_summary = (
                f"Investigation of '{research_topic}' could not substantiate factual claims "
                "because no verified sources or findings were retrieved."
            )

        sections: list[str] = [
            f"# {title}",
            "",
            "## Executive Summary",
            "",
            executive_summary,
            "",
            "## Introduction",
            "",
            f"This report investigates **{research_topic}** using multi-agent web research, "
            "thematic synthesis, and claim-level evidence verification.",
        ]
        if user_requirements:
            sections.extend(["", f"**Scope and Requirements:** {user_requirements}"])

        sections.extend(["", "## Research Objectives", ""])
        if research_plan is not None:
            sections.append(f"- **Primary Objective:** {research_plan.objective}")
            if research_plan.approach:
                sections.append(f"- **Methodological Approach:** {research_plan.approach}")
            for sub in research_plan.subtopics:
                rationale = f" — {sub.rationale}" if sub.rationale else ""
                sections.append(f"- **Subtopic:** {sub.title}{rationale}")
        else:
            sections.append(f"- Investigate key evidence, trade-offs, and limitations for {research_topic}.")

        # Subtopic sections
        ordered_subtopics: list[str] = []
        if research_plan is not None:
            ordered_subtopics.extend(sub.title for sub in research_plan.subtopics)
        for sub_name in findings_by_subtopic:
            if sub_name not in ordered_subtopics:
                ordered_subtopics.append(sub_name)

        if ordered_subtopics:
            rendered_bullets: set[tuple[str, tuple[str, ...]]] = set()
            for sub_name in ordered_subtopics:
                sections.extend(["", f"## {sub_name}", ""])
                sub_findings = findings_by_subtopic.get(sub_name, [])
                if not sub_findings:
                    sections.append(
                        f"No verified findings were collected for **{sub_name}**."
                    )
                    continue
                for item in sub_findings:
                    valid_cites = [sid for sid in item.source_ids if sid in valid_ids]
                    cites = "".join(f"[{sid}]" for sid in valid_cites)
                    bullet_key = (
                        " ".join(item.summary.split()).casefold(),
                        tuple(sorted(set(valid_cites))),
                    )
                    if bullet_key in rendered_bullets:
                        if cites:
                            sections.append(
                                f"- Corroborating evidence for **{sub_name}** draws on shared "
                                f"source(s) {cites} already synthesized in an earlier section."
                            )
                        continue
                    rendered_bullets.add(bullet_key)
                    cite_suffix = f" {cites}" if cites else ""
                    sections.append(f"- {item.summary}{cite_suffix}")

        # Key Findings
        sections.extend(["", "## Key Findings", ""])
        if analysis and analysis.key_insights:
            for insight in analysis.key_insights:
                sections.append(f"- {insight}")
        elif findings:
            seen_key_findings: set[tuple[str, tuple[str, ...]]] = set()
            for item in findings:
                valid_cites = [sid for sid in item.source_ids if sid in valid_ids]
                kf_key = (
                    " ".join(item.summary.split()).casefold(),
                    tuple(sorted(set(valid_cites))),
                )
                if kf_key in seen_key_findings:
                    continue
                seen_key_findings.add(kf_key)
                cites = "".join(f"[{sid}]" for sid in valid_cites)
                cite_suffix = f" {cites}" if cites else ""
                sections.append(f"- **{item.subtopic}:** {item.summary}{cite_suffix}")
        else:
            sections.append("- No verified key findings were available.")

        # Comparison of Viewpoints & Evidence Verification
        sections.extend(["", "## Comparison of Viewpoints and Evidence Verification", ""])
        if analysis and analysis.agreements:
            sections.append("### Areas of Agreement")
            sections.extend(f"- {item}" for item in analysis.agreements)
            sections.append("")
        if analysis and analysis.disagreements:
            sections.append("### Conflicting Viewpoints and Trade-offs")
            sections.extend(f"- {item}" for item in analysis.disagreements)
            sections.append("")

        if fact_check_failed:
            sections.append("### Claim Verification Status")
            sections.append(
                "- **[Verification incomplete]** Automated fact verification could not be completed "
                "due to an execution error; collected claims remain unverified and must not be treated as confirmed."
            )
        elif fact_checks and fact_checks.claim_checks:
            sections.append("### Claim Verification Status")
            for chk in fact_checks.claim_checks:
                cites = "".join(
                    f"[{sid}]" for sid in chk.supporting_source_ids if sid in valid_ids
                )
                cite_part = f" {cites}" if cites else " (No verified sources)"
                note_part = f" — {chk.explanation}" if chk.explanation else ""
                sections.append(f"- **[{chk.status}]** {chk.claim}{cite_part}{note_part}")
        elif not (analysis and (analysis.agreements or analysis.disagreements)):
            sections.append(
                "No comparative viewpoint or claim verification records were provided."
            )

        # Limitations
        limitations: list[str] = []
        if extra_limitation:
            limitations.append(extra_limitation)
        if fact_check_failed:
            limitations.append(
                "Automated fact verification could not be completed due to an execution error; "
                "claims were not verified by the Fact-Checking Agent."
            )
        if analysis:
            limitations.extend(analysis.research_gaps)
        if fact_checks:
            if fact_checks.weak_or_outdated_sources:
                limitations.append(
                    "Weak or undated sources flagged: "
                    + "; ".join(fact_checks.weak_or_outdated_sources)
                )
            if fact_checks.insufficient_evidence:
                limitations.append(
                    "Fact-checking identified insufficient evidence for complete verification."
                )
        if not limitations:
            limitations.append(
                "Findings reflect only the retrieved sources at run time and do not guarantee completeness."
            )

        sections.extend(["", "## Limitations", ""])
        sections.extend(f"- {lim}" for lim in limitations)

        # Conclusion
        sections.extend(["", "## Conclusion", ""])
        if sources:
            sections.append(
                f"Available evidence on **{research_topic}** demonstrates both documented capabilities "
                "and practical constraints. Decision-makers should weigh verified findings against the "
                "conflicting viewpoints and evidence gaps noted above."
            )
        else:
            sections.append(
                f"Additional primary research is required before drawing conclusions on **{research_topic}**."
            )

        markdown_body = "\n".join(sections).strip()
        references_md = self._render_references_markdown(sources)
        full_markdown = f"{markdown_body}\n\n{references_md}".strip()

        cited_ids = [s.source_id for s in sources if f"[{s.source_id}]" in full_markdown]

        return FinalReport(
            title=title,
            executive_summary=executive_summary,
            markdown_content=full_markdown,
            cited_source_ids=cited_ids,
            limitations=limitations,
        )
