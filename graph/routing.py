"""Deterministic conditional routing functions for the LangGraph research workflow."""

from __future__ import annotations

from typing import Literal

from graph.state import ResearchState

ROUTE_PLANNER = "planner"
ROUTE_RESEARCH = "research"
ROUTE_ADDITIONAL_RESEARCH = "additional_research"
ROUTE_ANALYST = "analyst"
ROUTE_FACT_CHECKER = "fact_checker"
ROUTE_REPORT_WRITER = "report_writer"
ROUTE_ERROR_END = "error_end"
ROUTE_END = "end"

RouteTarget = Literal[
    "planner",
    "research",
    "additional_research",
    "analyst",
    "fact_checker",
    "report_writer",
    "error_end",
    "end",
]


def _has_usable_subtopics(state: ResearchState) -> bool:
    """Return True if either research_plan or subtopics contains at least one query."""
    plan = state.get("research_plan")
    subtopics = plan.subtopics if plan is not None else (state.get("subtopics") or [])
    for sub in subtopics:
        if sub.title.strip() and any(q.strip() for q in sub.search_queries):
            return True
    return False


def _extract_followup_queries(state: ResearchState) -> list[str]:
    """Collect non-empty follow-up queries from state or FactCheckResult."""
    raw_queries = list(state.get("additional_queries") or [])
    fact_checks = state.get("fact_checks")
    if not raw_queries and fact_checks is not None:
        raw_queries = list(fact_checks.followup_queries)
    return [q.strip() for q in raw_queries if q and q.strip()]


def route_after_start(state: ResearchState) -> Literal["planner", "error_end"]:
    """Validate initial ResearchState before entering the planning stage."""
    if not isinstance(state, dict):
        return ROUTE_ERROR_END
    if state.get("status") == "failed":
        return ROUTE_ERROR_END

    topic = str(state.get("research_topic", "")).strip()
    if len(topic) < 3:
        return ROUTE_ERROR_END

    if int(state.get("max_subtopics", 0)) < 1:
        return ROUTE_ERROR_END
    if int(state.get("max_research_iterations", -1)) < 0:
        return ROUTE_ERROR_END

    return ROUTE_PLANNER


def route_after_planning(state: ResearchState) -> Literal["research", "error_end"]:
    """Route to research execution if planning produced at least one usable subtopic."""
    if state.get("status") == "failed":
        return ROUTE_ERROR_END
    if not _has_usable_subtopics(state):
        return ROUTE_ERROR_END
    return ROUTE_RESEARCH


def route_after_research(
    state: ResearchState,
) -> Literal["analyst", "report_writer", "error_end"]:
    """Route to analysis after research, or degrade/terminate gracefully on empty or failed runs."""
    sources = state.get("sources") or []
    findings = state.get("findings") or []

    if state.get("status") == "failed" and not sources and not findings:
        return ROUTE_ERROR_END

    if not sources and not findings:
        return ROUTE_REPORT_WRITER

    if not findings:
        return ROUTE_REPORT_WRITER

    return ROUTE_ANALYST


def route_after_analysis(
    state: ResearchState,
) -> Literal["fact_checker", "report_writer", "error_end"]:
    """Route to fact-checking when evidence exists, or skip straight to report fallback."""
    if state.get("status") == "failed":
        return ROUTE_ERROR_END

    sources = state.get("sources") or []
    findings = state.get("findings") or []
    if not sources and not findings:
        return ROUTE_REPORT_WRITER

    if state.get("analysis") is None and not findings:
        return ROUTE_REPORT_WRITER

    return ROUTE_FACT_CHECKER


def route_after_fact_check(
    state: ResearchState,
) -> Literal["additional_research", "report_writer", "error_end"]:
    """Route to bounded additional research if evidence is insufficient, else to report writing."""
    if state.get("status") == "failed":
        return ROUTE_ERROR_END

    # Do not trigger extra search loops when the fact-checker itself failed to run.
    if state.get("fact_check_failed", False):
        return ROUTE_REPORT_WRITER

    fact_checks = state.get("fact_checks")
    needs_more = bool(state.get("needs_additional_research", False)) or (
        fact_checks is not None and fact_checks.insufficient_evidence
    )
    if not needs_more:
        return ROUTE_REPORT_WRITER

    current_iteration = int(state.get("research_iteration", 0))
    max_iterations = int(state.get("max_research_iterations", 1))
    if current_iteration >= max_iterations:
        return ROUTE_REPORT_WRITER

    if not _extract_followup_queries(state):
        return ROUTE_REPORT_WRITER

    return ROUTE_ADDITIONAL_RESEARCH


def route_after_report(state: ResearchState) -> Literal["end", "error_end"]:
    """Verify a FinalReport exists and the workflow did not end in failure."""
    if state.get("status") == "failed":
        return ROUTE_ERROR_END
    if state.get("final_report") is None:
        return ROUTE_ERROR_END
    return ROUTE_END


def next_workflow_step(state: ResearchState) -> RouteTarget:
    """Determine the next route from the current_stage stored in ResearchState."""
    stage = state.get("current_stage", "initialized")
    if stage == "initialized":
        return route_after_start(state)
    if stage == "planner":
        return route_after_planning(state)
    if stage in {"coordinator_research", "additional_research"}:
        return route_after_research(state)
    if stage == "analyst":
        return route_after_analysis(state)
    if stage == "fact_checker":
        return route_after_fact_check(state)
    if stage == "report_writer":
        return route_after_report(state)
    return ROUTE_ERROR_END
