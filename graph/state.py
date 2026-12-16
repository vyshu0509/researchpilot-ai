"""Shared typed state definitions and Pydantic schemas for the LangGraph workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator

from agents.researcher import ResearchFinding, ResearchOutput
from tools.source_extractor import SourceMetadata

ResearchDepth = Literal["Basic", "Standard", "Detailed"]

WorkflowStatus = Literal[
    "pending",
    "planning",
    "researching",
    "analyzing",
    "fact_checking",
    "writing",
    "completed",
    "failed",
]

EvidenceStatus = Literal[
    "Supported by sources",
    "Partially supported",
    "Conflicting evidence",
    "Unsupported",
    "Requires additional research",
]


def _merge_unique_strings(existing: list[str], incoming: list[str]) -> list[str]:
    """LangGraph reducer that appends strings while preserving order and uniqueness."""
    merged = list(existing)
    seen = set(existing)
    for item in incoming:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def _merge_sources(
    existing: list[SourceMetadata],
    incoming: list[SourceMetadata],
) -> list[SourceMetadata]:
    """LangGraph reducer that merges sources without duplicating identical URLs."""
    merged = list(existing)
    seen_urls = {src.url for src in existing}
    for src in incoming:
        if src.url not in seen_urls:
            seen_urls.add(src.url)
            merged.append(src)
    return merged


def _merge_findings(
    existing: list[ResearchFinding],
    incoming: list[ResearchFinding],
) -> list[ResearchFinding]:
    """Merge findings while preserving distinct subtopics/perspectives and dropping redundant repeats."""
    merged = list(existing)
    seen_summary_sources = {
        (" ".join(item.summary.split()).casefold(), tuple(sorted(set(item.source_ids))))
        for item in existing
    }
    seen_exact = {
        (
            item.subtopic.strip().casefold(),
            " ".join(item.summary.split()).casefold(),
            tuple(sorted(set(item.source_ids))),
        )
        for item in existing
    }
    for item in incoming:
        sub_key = item.subtopic.strip().casefold()
        norm_summary = " ".join(item.summary.split()).casefold()
        src_key = tuple(sorted(set(item.source_ids)))
        exact_key = (sub_key, norm_summary, src_key)
        summary_src_key = (norm_summary, src_key)

        if exact_key in seen_exact:
            continue
        if sub_key.startswith("follow-up verification") and summary_src_key in seen_summary_sources:
            continue

        seen_exact.add(exact_key)
        seen_summary_sources.add(summary_src_key)
        merged.append(item)
    return merged


class SubtopicPlan(BaseModel):
    """A single planned research subtopic with its targeted search queries."""

    title: str = Field(min_length=1)
    rationale: str = Field(default="")
    search_queries: list[str] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Subtopic title cannot be empty.")
        return cleaned


class ResearchPlan(BaseModel):
    """Structured research plan created by the Coordinator and Planner."""

    objective: str = Field(min_length=1)
    approach: str = Field(default="")
    subtopics: list[SubtopicPlan] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """Structured synthesis of collected research findings."""

    themes: list[str] = Field(default_factory=list)
    agreements: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    key_insights: list[str] = Field(default_factory=list)
    research_gaps: list[str] = Field(default_factory=list)
    interpretation_notes: list[str] = Field(default_factory=list)


class ClaimVerification(BaseModel):
    """Fact-checking verdict for a single factual claim."""

    claim: str = Field(min_length=1)
    status: EvidenceStatus
    supporting_source_ids: list[str] = Field(default_factory=list)
    explanation: str = Field(default="")
    recommended_correction: str | None = Field(default=None)


class FactCheckResult(BaseModel):
    """Structured output produced by the Fact-Checking Agent."""

    claim_checks: list[ClaimVerification] = Field(default_factory=list)
    weak_or_outdated_sources: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = Field(default=False)
    followup_queries: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    """Final Markdown research report and verified citation metadata."""

    title: str = Field(min_length=1)
    executive_summary: str = Field(min_length=1)
    markdown_content: str = Field(min_length=1)
    cited_source_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ResearchInput(BaseModel):
    """Validated user inputs used to initialize a workflow run."""

    research_topic: str = Field(min_length=3, max_length=500)
    user_requirements: str = Field(default="", max_length=2000)
    research_depth: ResearchDepth = Field(default="Standard")
    max_subtopics: int = Field(default=4, ge=1, le=7)
    max_research_iterations: int = Field(default=1, ge=0, le=3)

    @field_validator("research_topic")
    @classmethod
    def validate_topic(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("research_topic must contain at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("user_requirements")
    @classmethod
    def clean_requirements(cls, value: str) -> str:
        return value.strip()


class ResearchState(TypedDict):
    """Shared typed state passed between all nodes in the LangGraph workflow."""

    # Input and configuration
    research_topic: str
    user_requirements: str
    research_depth: ResearchDepth
    max_subtopics: int
    max_research_iterations: int

    # Planning
    research_plan: ResearchPlan | None
    subtopics: list[SubtopicPlan]
    search_queries: Annotated[list[str], _merge_unique_strings]

    # Research outputs (reducers allow parallel ResearchAgent nodes to merge cleanly)
    research_outputs: Annotated[list[ResearchOutput], operator.add]
    sources: Annotated[list[SourceMetadata], _merge_sources]
    findings: Annotated[list[ResearchFinding], _merge_findings]

    # Analysis and verification
    analysis: AnalysisResult | None
    fact_checks: FactCheckResult | None
    fact_check_failed: bool
    research_iteration: int
    needs_additional_research: bool
    additional_queries: list[str]

    # Execution status, diagnostics, and final report
    status: WorkflowStatus
    current_stage: str
    stage_history: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    final_report: FinalReport | None


def create_initial_state(
    research_topic: str,
    user_requirements: str = "",
    research_depth: ResearchDepth = "Standard",
    max_subtopics: int = 4,
    max_research_iterations: int = 1,
) -> ResearchState:
    """Validate inputs with Pydantic and build a clean initial ResearchState."""
    validated = ResearchInput(
        research_topic=research_topic,
        user_requirements=user_requirements,
        research_depth=research_depth,
        max_subtopics=max_subtopics,
        max_research_iterations=max_research_iterations,
    )

    return ResearchState(
        research_topic=validated.research_topic,
        user_requirements=validated.user_requirements,
        research_depth=validated.research_depth,
        max_subtopics=validated.max_subtopics,
        max_research_iterations=validated.max_research_iterations,
        research_plan=None,
        subtopics=[],
        search_queries=[],
        research_outputs=[],
        sources=[],
        findings=[],
        analysis=None,
        fact_checks=None,
        fact_check_failed=False,
        research_iteration=0,
        needs_additional_research=False,
        additional_queries=[],
        status="pending",
        current_stage="initialized",
        stage_history=["initialized"],
        errors=[],
        warnings=[],
        final_report=None,
    )
