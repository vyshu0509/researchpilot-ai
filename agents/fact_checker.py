"""Fact-Checking Agent for verifying claims directly against retrieved source evidence."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from agents.researcher import ResearchFinding
from graph.state import AnalysisResult, ClaimVerification, FactCheckResult, ResearchState
from prompts.fact_checker_prompt import build_fact_checker_messages
from services.llm_provider import MockChatModel, get_llm
from tools.source_extractor import SourceMetadata

_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_CITATION_TAG_RE = re.compile(r"\[(S\d+)\]")
_CAVEAT_CUES = {"mixed", "however", "overhead", "limits", "risk"}
_CONTRADICTION_CUES = {
    "contradict",
    "contradictory",
    "contradicts",
    "disagree",
    "disagrees",
    "conflicting",
    "refute",
    "refutes",
    "contrary",
}
_CONFLICT_CUES = _CAVEAT_CUES | _CONTRADICTION_CUES


class FactCheckerOutput(BaseModel):
    """Structured wrapper returned by FactCheckerAgent.run()."""

    fact_checks: FactCheckResult
    verified_source_ids: list[str] = Field(default_factory=list)
    verification_failed: bool = Field(default=False)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class FactCheckerAgent:
    """Audits factual claims against retrieved source text and flags evidence gaps."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm if llm is not None else get_llm()

    def run(
        self,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
        analysis: AnalysisResult | None = None,
        research_topic: str = "",
    ) -> FactCheckerOutput:
        """Verify claims against retrieved sources and return validated FactCheckResult."""
        clean_topic = research_topic.strip() or "Research Topic"
        warnings: list[str] = []

        if not sources:
            warnings.append("No retrieved sources available for fact-checking; skipped LLM call.")
            followup = [f"{clean_topic} primary sources and empirical evidence"]
            return FactCheckerOutput(
                fact_checks=FactCheckResult(
                    claim_checks=[
                        ClaimVerification(
                            claim=f"Key claims regarding {clean_topic}",
                            status="Requires additional research",
                            supporting_source_ids=[],
                            explanation="No source texts were available to verify any claims.",
                            recommended_correction="Retrieve primary sources before making factual claims.",
                        )
                    ],
                    insufficient_evidence=True,
                    followup_queries=followup,
                ),
                verified_source_ids=[],
                warnings=warnings,
                errors=[],
            )

        if not findings and (
            analysis is None
            or not (analysis.themes or analysis.agreements or analysis.disagreements or analysis.key_insights)
        ):
            warnings.append("No findings or analysis claims provided for fact-checking; skipped LLM call.")
            return FactCheckerOutput(
                fact_checks=FactCheckResult(
                    claim_checks=[],
                    weak_or_outdated_sources=self._detect_weak_sources(sources),
                    insufficient_evidence=True,
                    followup_queries=[f"{clean_topic} empirical findings"],
                ),
                verified_source_ids=[],
                warnings=warnings,
                errors=[],
            )

        raw_result, llm_errors, verification_failed = self._verify_claims(
            research_topic=clean_topic,
            findings=findings,
            sources=sources,
            analysis=analysis,
        )

        if verification_failed:
            warnings.append(
                "Automated fact verification could not be completed due to an LLM error; "
                "claims remain unverified."
            )
            return FactCheckerOutput(
                fact_checks=raw_result,
                verified_source_ids=[],
                verification_failed=True,
                warnings=warnings,
                errors=llm_errors,
            )

        validated_result, verified_ids, post_warnings = self._enforce_evidence_rules(
            raw=raw_result,
            sources=sources,
            research_topic=clean_topic,
        )
        warnings.extend(post_warnings)

        return FactCheckerOutput(
            fact_checks=validated_result,
            verified_source_ids=verified_ids,
            verification_failed=False,
            warnings=warnings,
            errors=llm_errors,
        )

    def run_on_state(self, state: ResearchState) -> dict[str, Any]:
        """Run fact-checking on shared ResearchState and return a partial state update dict."""
        output = self.run(
            findings=list(state.get("findings") or []),
            sources=list(state.get("sources") or []),
            analysis=state.get("analysis"),
            research_topic=state.get("research_topic", ""),
        )
        return {
            "fact_checks": output.fact_checks,
            "fact_check_failed": output.verification_failed,
            "needs_additional_research": (
                False
                if output.verification_failed
                else output.fact_checks.insufficient_evidence
            ),
            "additional_queries": (
                [] if output.verification_failed else output.fact_checks.followup_queries
            ),
            "status": "fact_checking",
            "current_stage": "fact_checker",
            "stage_history": ["fact_checker"],
            "warnings": output.warnings,
            "errors": output.errors,
        }

    def _verify_claims(
        self,
        research_topic: str,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
        analysis: AnalysisResult | None,
    ) -> tuple[FactCheckResult, list[str], bool]:
        """Invoke the LLM (or deterministic Mock Mode verifier) to audit claims."""
        if isinstance(self.llm, MockChatModel) and self.llm.structured_responder is None:
            return (
                self._build_mock_fact_check(
                    research_topic,
                    findings,
                    sources,
                    analysis=analysis,
                ),
                [],
                False,
            )

        messages = build_fact_checker_messages(
            research_topic=research_topic,
            findings=findings,
            sources=sources,
            analysis=analysis,
        )
        try:
            structured_llm = self.llm.with_structured_output(FactCheckResult)
            result = structured_llm.invoke(messages)
            if isinstance(result, FactCheckResult):
                return result, [], False
            return FactCheckResult.model_validate(result), [], False
        except Exception as exc:
            return (
                FactCheckResult(
                    claim_checks=[],
                    weak_or_outdated_sources=self._detect_weak_sources(sources),
                    insufficient_evidence=False,
                    followup_queries=[],
                ),
                [f"Fact-checker LLM call failed: {exc}"],
                True,
            )

    def _enforce_evidence_rules(
        self,
        raw: FactCheckResult,
        sources: list[SourceMetadata],
        research_topic: str,
    ) -> tuple[FactCheckResult, list[str], list[str]]:
        """Reject invalid Source IDs and prevent unsupported claims from passing as supported."""
        valid_ids = {src.source_id for src in sources}
        warnings: list[str] = []
        verified_ids: list[str] = []
        cleaned_checks: list[ClaimVerification] = []

        for check in raw.claim_checks:
            kept_ids: list[str] = []
            rejected_ids: list[str] = []
            for sid in check.supporting_source_ids:
                if sid in valid_ids:
                    if sid not in kept_ids:
                        kept_ids.append(sid)
                    if sid not in verified_ids:
                        verified_ids.append(sid)
                else:
                    rejected_ids.append(sid)

            if rejected_ids:
                warnings.append(
                    f"Rejected invalid source ID(s) {rejected_ids} for claim '{check.claim[:60]}'."
                )

            status = check.status
            explanation = check.explanation.strip()
            correction = check.recommended_correction

            # Never treat a claim with zero valid supporting sources as supported or conflicting.
            if status in {"Supported by sources", "Partially supported", "Conflicting evidence"} and not kept_ids:
                status = "Unsupported"
                warnings.append(
                    f"Downgraded claim '{check.claim[:60]}' to 'Unsupported' due to missing valid source IDs."
                )
                if not correction:
                    correction = "Locate valid retrieved evidence or remove unsupported assertion."
                if not explanation:
                    explanation = "No valid retrieved source IDs backed this claim."

            cleaned_checks.append(
                check.model_copy(
                    update={
                        "status": status,
                        "supporting_source_ids": kept_ids,
                        "explanation": explanation,
                        "recommended_correction": correction,
                    }
                )
            )

        weak_sources = list(dict.fromkeys(raw.weak_or_outdated_sources or self._detect_weak_sources(sources)))
        followup_queries = self._deduplicate_queries(raw.followup_queries)

        needs_more = raw.insufficient_evidence or any(
            c.status == "Requires additional research" for c in cleaned_checks
        )
        if not cleaned_checks or all(
            c.status in {"Unsupported", "Requires additional research"} for c in cleaned_checks
        ):
            needs_more = True

        if needs_more and not followup_queries:
            followup_queries = [f"{research_topic} primary empirical evidence"]

        return (
            FactCheckResult(
                claim_checks=cleaned_checks,
                weak_or_outdated_sources=weak_sources,
                insufficient_evidence=needs_more,
                followup_queries=followup_queries,
            ),
            verified_ids,
            warnings,
        )

    @staticmethod
    def _detect_weak_sources(sources: list[SourceMetadata]) -> list[str]:
        """Flag sources missing publication dates or containing very brief snippets."""
        weak: list[str] = []
        for src in sources:
            reasons: list[str] = []
            if not src.published_date:
                reasons.append("missing publication date")
            if len(src.retrieved_info) < 40:
                reasons.append("very brief snippet")
            if reasons:
                weak.append(f"[{src.source_id}] {src.publisher} ({', '.join(reasons)})")
        return weak

    @staticmethod
    def _deduplicate_queries(queries: list[str]) -> list[str]:
        """Strip blank strings and deduplicate follow-up queries case-insensitively."""
        seen: set[str] = set()
        cleaned: list[str] = []
        for q in queries:
            trimmed = q.strip()
            if not trimmed:
                continue
            key = trimmed.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(trimmed)
        return cleaned

    def _build_mock_fact_check(
        self,
        research_topic: str,
        findings: list[ResearchFinding],
        sources: list[SourceMetadata],
        analysis: AnalysisResult | None = None,
    ) -> FactCheckResult:
        """Audit claims against retrieved source snippets deterministically in Mock Mode."""
        source_map = {src.source_id: src for src in sources}
        sources_by_subtopic: dict[str, list[SourceMetadata]] = {}
        for src in sources:
            sources_by_subtopic.setdefault(src.subtopic, []).append(src)

        checks: list[ClaimVerification] = []
        followup_queries: list[str] = []

        for finding in findings:
            valid_cited = [sid for sid in finding.source_ids if sid in source_map]
            if not valid_cited:
                checks.append(
                    ClaimVerification(
                        claim=finding.summary,
                        status="Unsupported",
                        supporting_source_ids=[],
                        explanation="Cited source IDs were not found in retrieved sources.",
                        recommended_correction="Remove claim or retrieve supporting sources.",
                    )
                )
                followup_queries.append(f"{research_topic} {finding.subtopic} evidence")
                continue

            claim_tokens = set(_TOKEN_RE.findall(finding.summary.lower()))
            matched_ids: list[str] = []
            has_conflict_cue = False
            has_contradiction_cue = False

            for sid in valid_cited:
                src_text = f"{source_map[sid].title} {source_map[sid].retrieved_info}".lower()
                src_tokens = set(_TOKEN_RE.findall(src_text))
                overlap = claim_tokens & src_tokens
                if overlap:
                    matched_ids.append(sid)
                if any(cue in src_text for cue in _CONFLICT_CUES):
                    has_conflict_cue = True
                if any(cue in src_text for cue in _CONTRADICTION_CUES):
                    has_contradiction_cue = True

            # Detect cross-source contradiction within the same subtopic when findings cite 1 source each.
            cross_source_conflict_ids: list[str] = []
            if matched_ids and has_contradiction_cue and len(valid_cited) == 1:
                sub_sources = sources_by_subtopic.get(finding.subtopic, [])
                for other_src in sub_sources:
                    if other_src.source_id in matched_ids:
                        continue
                    other_text = f"{other_src.title} {other_src.retrieved_info}".lower()
                    if not any(cue in other_text for cue in _CONTRADICTION_CUES):
                        cross_source_conflict_ids = [other_src.source_id, matched_ids[0]]
                        break

            if not matched_ids:
                checks.append(
                    ClaimVerification(
                        claim=finding.summary,
                        status="Requires additional research",
                        supporting_source_ids=valid_cited,
                        explanation="Cited source text lacks direct lexical evidence for this claim.",
                        recommended_correction="Search for primary documentation directly addressing this claim.",
                    )
                )
                followup_queries.append(f"{research_topic} {finding.subtopic} verification")
            elif cross_source_conflict_ids:
                checks.append(
                    ClaimVerification(
                        claim=finding.summary,
                        status="Conflicting evidence",
                        supporting_source_ids=cross_source_conflict_ids,
                        explanation=(
                            "Retrieved sources within the same subtopic report explicitly "
                            "contradictory outcomes."
                        ),
                        recommended_correction="Present contrasting evidence and methodological differences side by side.",
                    )
                )
            elif has_conflict_cue and len(valid_cited) >= 2:
                checks.append(
                    ClaimVerification(
                        claim=finding.summary,
                        status="Conflicting evidence",
                        supporting_source_ids=matched_ids,
                        explanation="Sources present contrasting or mixed outcomes on this claim.",
                        recommended_correction="Present both viewpoints and methodological limits.",
                    )
                )
            elif has_conflict_cue or len(matched_ids) < len(valid_cited):
                checks.append(
                    ClaimVerification(
                        claim=finding.summary,
                        status="Partially supported",
                        supporting_source_ids=matched_ids,
                        explanation="Retrieved snippet supports part of the claim while noting caveats or limits.",
                        recommended_correction="Qualify scope and note caveats explicitly.",
                    )
                )
            else:
                checks.append(
                    ClaimVerification(
                        claim=finding.summary,
                        status="Supported by sources",
                        supporting_source_ids=matched_ids,
                        explanation="Retrieved source content aligns with the claim.",
                    )
                )

        # Audit analysis-level cross-source disagreements when cited sources show explicit contradiction cues.
        if analysis is not None and analysis.disagreements:
            existing_conflict_sets = {
                tuple(sorted(c.supporting_source_ids))
                for c in checks
                if c.status == "Conflicting evidence"
            }
            for item in analysis.disagreements:
                cited = [sid for sid in _CITATION_TAG_RE.findall(item) if sid in source_map]
                unique_cited = list(dict.fromkeys(cited))
                if len(unique_cited) < 2:
                    continue
                if tuple(sorted(unique_cited)) in existing_conflict_sets:
                    continue
                cited_texts = [
                    f"{source_map[sid].title} {source_map[sid].retrieved_info}".lower()
                    for sid in unique_cited
                ]
                if any(any(cue in txt for cue in _CONTRADICTION_CUES) for txt in cited_texts):
                    checks.append(
                        ClaimVerification(
                            claim=item,
                            status="Conflicting evidence",
                            supporting_source_ids=unique_cited,
                            explanation="Cross-source disagreement backed by explicitly contradicting source evidence.",
                            recommended_correction="Present both viewpoints with scope qualifiers.",
                        )
                    )
                    existing_conflict_sets.add(tuple(sorted(unique_cited)))

        insufficient = len(sources) < 2 or any(
            c.status in {"Unsupported", "Requires additional research"} for c in checks
        )
        if insufficient and not followup_queries:
            followup_queries.append(f"{research_topic} independent verification studies")

        return FactCheckResult(
            claim_checks=checks,
            weak_or_outdated_sources=self._detect_weak_sources(sources),
            insufficient_evidence=insufficient,
            followup_queries=self._deduplicate_queries(followup_queries),
        )
