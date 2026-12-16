"""Research Planner Agent for decomposing topics into subtopics and search queries."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from graph.state import ResearchDepth, ResearchPlan, SubtopicPlan
from prompts.planner_prompt import build_planner_messages
from services.llm_provider import MockChatModel, get_llm

_DEPTH_QUERY_TARGETS: dict[ResearchDepth, int] = {
    "Basic": 1,
    "Standard": 2,
    "Detailed": 3,
}


class LLMResearchPlan(BaseModel):
    """Structured output schema filled by the LLM during planning."""

    objective: str = Field(min_length=1)
    approach: str = Field(default="")
    subtopics: list[SubtopicPlan] = Field(default_factory=list)


class PlannerOutput(BaseModel):
    """Validated output returned by ResearchPlannerAgent.run()."""

    plan: ResearchPlan
    subtopics: list[SubtopicPlan] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ResearchPlannerAgent:
    """Breaks a research topic into non-overlapping subtopics and targeted queries."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm if llm is not None else get_llm()

    def run(
        self,
        research_topic: str,
        user_requirements: str = "",
        research_depth: ResearchDepth = "Standard",
        max_subtopics: int = 4,
        objective_hint: str = "",
    ) -> PlannerOutput:
        """Create a deduplicated, bounded ResearchPlan for the given topic."""
        clean_topic = research_topic.strip()
        if len(clean_topic) < 3:
            raise ValueError("research_topic must contain at least 3 non-whitespace characters.")
        if not 1 <= max_subtopics <= 7:
            raise ValueError("max_subtopics must be between 1 and 7.")
        if research_depth not in _DEPTH_QUERY_TARGETS:
            raise ValueError(f"Unsupported research_depth: '{research_depth}'.")

        clean_requirements = user_requirements.strip()
        raw_plan, llm_errors = self._generate_plan(
            research_topic=clean_topic,
            user_requirements=clean_requirements,
            research_depth=research_depth,
            max_subtopics=max_subtopics,
            objective_hint=objective_hint,
        )

        warnings: list[str] = []
        errors = list(llm_errors)

        normalized_subtopics, dedup_warnings = self._normalize_subtopics(
            topic=clean_topic,
            raw_subtopics=raw_plan.subtopics,
            max_subtopics=max_subtopics,
        )
        warnings.extend(dedup_warnings)

        if not normalized_subtopics:
            warnings.append("Planner produced no usable subtopics; using fallback topic branch.")
            normalized_subtopics = [
                SubtopicPlan(
                    title=f"Core Overview of {clean_topic}",
                    rationale="Fallback subtopic ensuring baseline coverage.",
                    search_queries=[f"{clean_topic} overview and evidence"],
                )
            ]

        all_queries: list[str] = []
        for sub in normalized_subtopics:
            all_queries.extend(sub.search_queries)

        plan = ResearchPlan(
            objective=raw_plan.objective.strip() or f"Investigate {clean_topic}",
            approach=raw_plan.approach.strip()
            or f"{research_depth} multi-angle literature and web synthesis.",
            subtopics=normalized_subtopics,
        )

        return PlannerOutput(
            plan=plan,
            subtopics=normalized_subtopics,
            search_queries=all_queries,
            warnings=warnings,
            errors=errors,
        )

    def _generate_plan(
        self,
        research_topic: str,
        user_requirements: str,
        research_depth: ResearchDepth,
        max_subtopics: int,
        objective_hint: str,
    ) -> tuple[LLMResearchPlan, list[str]]:
        """Invoke the LLM (or default mock planner) to produce an initial plan."""
        if isinstance(self.llm, MockChatModel) and self.llm.structured_responder is None:
            return (
                self._build_mock_plan(
                    research_topic=research_topic,
                    user_requirements=user_requirements,
                    research_depth=research_depth,
                    max_subtopics=max_subtopics,
                    objective_hint=objective_hint,
                ),
                [],
            )

        messages = build_planner_messages(
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_depth=research_depth,
            max_subtopics=max_subtopics,
            objective_hint=objective_hint,
        )
        try:
            structured_llm = self.llm.with_structured_output(LLMResearchPlan)
            result = structured_llm.invoke(messages)
            if isinstance(result, LLMResearchPlan):
                return result, []
            return LLMResearchPlan.model_validate(result), []
        except Exception as exc:
            return (
                LLMResearchPlan(
                    objective=f"Investigate {research_topic}",
                    approach=f"Fallback {research_depth} plan after planning error.",
                    subtopics=[],
                ),
                [f"Planner LLM call failed: {exc}"],
            )

    @staticmethod
    def _normalize_subtopics(
        topic: str,
        raw_subtopics: list[SubtopicPlan],
        max_subtopics: int,
    ) -> tuple[list[SubtopicPlan], list[str]]:
        """Deduplicate subtopics and search queries, and cap to max_subtopics."""
        kept: list[SubtopicPlan] = []
        warnings: list[str] = []
        seen_titles: set[str] = set()
        seen_queries: set[str] = set()

        for sub in raw_subtopics:
            title_key = sub.title.strip().lower()
            if title_key in seen_titles:
                warnings.append(f"Removed duplicate subtopic: '{sub.title}'.")
                continue

            unique_queries: list[str] = []
            for q in sub.search_queries:
                cleaned_q = q.strip()
                if not cleaned_q:
                    continue
                q_key = cleaned_q.lower()
                if q_key in seen_queries:
                    continue
                seen_queries.add(q_key)
                unique_queries.append(cleaned_q)

            if not unique_queries:
                fallback_q = f"{topic} {sub.title.strip()}"
                if fallback_q.lower() not in seen_queries:
                    seen_queries.add(fallback_q.lower())
                    unique_queries.append(fallback_q)
                    warnings.append(
                        f"Added fallback search query for subtopic '{sub.title}'."
                    )

            seen_titles.add(title_key)
            kept.append(
                sub.model_copy(
                    update={
                        "title": sub.title.strip(),
                        "rationale": sub.rationale.strip(),
                        "search_queries": unique_queries,
                    }
                )
            )
            if len(kept) >= max_subtopics:
                if len(raw_subtopics) > max_subtopics:
                    warnings.append(
                        f"Capped subtopics to max_subtopics={max_subtopics}."
                    )
                break

        return kept, warnings

    @staticmethod
    def _build_mock_plan(
        research_topic: str,
        user_requirements: str,
        research_depth: ResearchDepth,
        max_subtopics: int,
        objective_hint: str,
    ) -> LLMResearchPlan:
        """Build a deterministic multi-angle plan when running in default Mock Mode."""
        queries_per_subtopic = _DEPTH_QUERY_TARGETS[research_depth]
        req_suffix = f" ({user_requirements})" if user_requirements else ""

        candidate_angles = [
            (
                "Core Adoption and Current Landscape",
                "Establishes baseline adoption, tooling, and real-world usage.",
                [
                    f"{research_topic} current landscape and adoption",
                    f"{research_topic} industry survey empirical data",
                    f"{research_topic} primary technical documentation",
                ],
            ),
            (
                "Measurable Impact and Productivity",
                "Examines quantitative outcomes and workflow efficiency claims.",
                [
                    f"{research_topic} productivity impact studies",
                    f"{research_topic} benchmarks and case studies",
                    f"{research_topic} controlled trials metrics",
                ],
            ),
            (
                "Quality, Verification, and Technical Trade-offs",
                "Evaluates reliability, error rates, and operational overhead.",
                [
                    f"{research_topic} reliability and quality risks",
                    f"{research_topic} verification overhead limitations",
                    f"{research_topic} failure modes analysis",
                ],
            ),
            (
                "Workforce, Skills, and Organizational Shifts",
                "Captures employment trends, role changes, and skill demands.",
                [
                    f"{research_topic} employment trends workforce impact",
                    f"{research_topic} developer role skill shifts",
                    f"{research_topic} labor market research report",
                ],
            ),
            (
                "Limitations, Governance, and Future Outlook",
                "Identifies open challenges, policy constraints, and emerging opportunities.",
                [
                    f"{research_topic} limitations challenges governance",
                    f"{research_topic} future opportunities outlook",
                    f"{research_topic} long-term research gaps",
                ],
            ),
            (
                "Cost, Scalability, and Infrastructure",
                "Assesses operational costs and scaling bottlenecks.",
                [
                    f"{research_topic} cost and scalability trade-offs",
                    f"{research_topic} enterprise deployment challenges",
                    f"{research_topic} infrastructure requirements",
                ],
            ),
            (
                "Security, Privacy, and Compliance",
                "Reviews security risks, IP concerns, and regulatory compliance.",
                [
                    f"{research_topic} security and privacy risks",
                    f"{research_topic} compliance governance standards",
                    f"{research_topic} vulnerability empirical studies",
                ],
            ),
        ]

        subtopics = [
            SubtopicPlan(
                title=title,
                rationale=rationale,
                search_queries=queries[:queries_per_subtopic],
            )
            for title, rationale, queries in candidate_angles[:max_subtopics]
        ]

        is_broad_query = len(research_topic.split()) <= 3 and not user_requirements.strip()
        approach = (
            f"Frame explicit scope for a broad topic and decompose into {len(subtopics)} "
            f"non-overlapping subtopics at {research_depth} depth."
            if is_broad_query
            else f"Decompose into {len(subtopics)} non-overlapping subtopics at {research_depth} depth."
        )

        return LLMResearchPlan(
            objective=objective_hint.strip()
            or f"Conduct a {research_depth.lower()} investigation of {research_topic}{req_suffix}.",
            approach=approach,
            subtopics=subtopics,
        )
