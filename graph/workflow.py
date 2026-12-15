"""LangGraph StateGraph workflow connecting all six ResearchPilot AI agents."""

from __future__ import annotations

from typing import Any, Iterator

from langgraph.graph import END, START, StateGraph

from agents.analyst import AnalysisAgent
from agents.coordinator import CoordinatorAgent
from agents.fact_checker import FactCheckerAgent
from agents.planner import ResearchPlannerAgent
from agents.report_writer import ReportWriterAgent
from agents.researcher import ResearchAgent
from graph.routing import (
    ROUTE_ADDITIONAL_RESEARCH,
    ROUTE_ANALYST,
    ROUTE_END,
    ROUTE_ERROR_END,
    ROUTE_FACT_CHECKER,
    ROUTE_PLANNER,
    ROUTE_REPORT_WRITER,
    ROUTE_RESEARCH,
    route_after_analysis,
    route_after_fact_check,
    route_after_planning,
    route_after_report,
    route_after_research,
    route_after_start,
)
from graph.state import (
    ResearchDepth,
    ResearchInput,
    ResearchPlan,
    ResearchState,
    SubtopicPlan,
    create_initial_state,
)
from services.llm_provider import get_llm
from tools.web_search import SearchProvider, get_search_provider


def build_research_workflow(
    llm: Any | None = None,
    search_provider: SearchProvider | None = None,
    planner: ResearchPlannerAgent | None = None,
    coordinator: CoordinatorAgent | None = None,
    research_agent: ResearchAgent | None = None,
    analyst: AnalysisAgent | None = None,
    fact_checker: FactCheckerAgent | None = None,
    report_writer: ReportWriterAgent | None = None,
    max_retries: int = 1,
    max_results_per_query: int = 3,
):
    """Build and compile the multi-agent LangGraph research workflow."""
    resolved_llm = llm if llm is not None else get_llm()
    resolved_search = (
        search_provider if search_provider is not None else get_search_provider()
    )

    planner_agent = planner or ResearchPlannerAgent(llm=resolved_llm)
    worker_agent = research_agent or ResearchAgent(
        llm=resolved_llm,
        search_provider=resolved_search,
    )
    coordinator_agent = coordinator or CoordinatorAgent(
        research_agent=worker_agent,
        max_retries=max_retries,
        max_results_per_query=max_results_per_query,
    )
    analyst_agent = analyst or AnalysisAgent(llm=resolved_llm)
    fact_checker_agent = fact_checker or FactCheckerAgent(llm=resolved_llm)
    writer_agent = report_writer or ReportWriterAgent(llm=resolved_llm)

    def planner_node(state: ResearchState) -> dict[str, Any]:
        try:
            output = planner_agent.run(
                research_topic=state["research_topic"],
                user_requirements=state.get("user_requirements", ""),
                research_depth=state.get("research_depth", "Standard"),
                max_subtopics=state.get("max_subtopics", 4),
            )
            return {
                "research_plan": output.plan,
                "subtopics": output.subtopics,
                "search_queries": output.search_queries,
                "status": "planning",
                "current_stage": "planner",
                "stage_history": ["planner"],
                "warnings": output.warnings,
                "errors": output.errors,
            }
        except Exception as exc:
            return {
                "status": "failed",
                "current_stage": "planner",
                "stage_history": ["planner"],
                "errors": [f"Planner node failed: {exc}"],
            }

    def research_node(state: ResearchState) -> dict[str, Any]:
        try:
            return coordinator_agent.run_on_state(state)
        except Exception as exc:
            return {
                "status": "failed",
                "current_stage": "coordinator_research",
                "stage_history": ["coordinator_research"],
                "errors": [f"Research coordinator node failed: {exc}"],
            }

    def analyst_node(state: ResearchState) -> dict[str, Any]:
        try:
            return analyst_agent.run_on_state(state)
        except Exception as exc:
            return {
                "status": "failed",
                "current_stage": "analyst",
                "stage_history": ["analyst"],
                "errors": [f"Analysis node failed: {exc}"],
            }

    def fact_checker_node(state: ResearchState) -> dict[str, Any]:
        try:
            return fact_checker_agent.run_on_state(state)
        except Exception as exc:
            return {
                "status": "failed",
                "current_stage": "fact_checker",
                "stage_history": ["fact_checker"],
                "errors": [f"Fact-checker node failed: {exc}"],
            }

    def additional_research_node(state: ResearchState) -> dict[str, Any]:
        next_iteration = int(state.get("research_iteration", 0)) + 1
        queries = [q.strip() for q in (state.get("additional_queries") or []) if q and q.strip()]
        if not queries and state.get("fact_checks") is not None:
            queries = [
                q.strip()
                for q in state["fact_checks"].followup_queries
                if q and q.strip()
            ]

        if not queries:
            return {
                "research_iteration": next_iteration,
                "needs_additional_research": False,
                "additional_queries": [],
                "current_stage": "additional_research",
                "stage_history": ["additional_research"],
                "warnings": ["Additional research skipped: no follow-up queries provided."],
            }

        followup_plan = ResearchPlan(
            objective=f"Targeted follow-up verification for {state['research_topic']}",
            approach="Address evidence gaps identified by fact-checking.",
            subtopics=[
                SubtopicPlan(
                    title=f"Follow-up Verification Round {next_iteration}",
                    rationale="Verify claims marked insufficient or requiring additional research.",
                    search_queries=queries,
                )
            ],
        )

        try:
            existing_sources = list(state.get("sources") or [])
            result = coordinator_agent.execute_plan(
                plan=followup_plan,
                existing_sources=existing_sources,
            )
            update = coordinator_agent.build_state_update(
                result=result,
                has_existing_sources=bool(existing_sources),
            )
            update["search_queries"] = queries
            update["research_iteration"] = next_iteration
            update["needs_additional_research"] = False
            update["additional_queries"] = []
            update["current_stage"] = "additional_research"
            update["stage_history"] = ["additional_research"]
            return update
        except Exception as exc:
            return {
                "research_iteration": next_iteration,
                "needs_additional_research": False,
                "additional_queries": [],
                "status": "failed",
                "current_stage": "additional_research",
                "stage_history": ["additional_research"],
                "errors": [f"Additional research node failed: {exc}"],
            }

    def report_writer_node(state: ResearchState) -> dict[str, Any]:
        try:
            return writer_agent.run_on_state(state)
        except Exception as exc:
            return {
                "status": "failed",
                "current_stage": "report_writer",
                "stage_history": ["report_writer"],
                "errors": [f"Report writer node failed: {exc}"],
            }

    def error_end_node(state: ResearchState) -> dict[str, Any]:
        existing_errors = state.get("errors") or []
        extra_errors: list[str] = []
        if not existing_errors:
            extra_errors.append(
                f"Workflow terminated gracefully at stage '{state.get('current_stage', 'unknown')}'."
            )
        return {
            "status": "failed",
            "current_stage": "error_end",
            "stage_history": ["error_end"],
            "errors": extra_errors,
        }

    builder = StateGraph(ResearchState)
    builder.add_node(ROUTE_PLANNER, planner_node)
    builder.add_node(ROUTE_RESEARCH, research_node)
    builder.add_node(ROUTE_ANALYST, analyst_node)
    builder.add_node(ROUTE_FACT_CHECKER, fact_checker_node)
    builder.add_node(ROUTE_ADDITIONAL_RESEARCH, additional_research_node)
    builder.add_node(ROUTE_REPORT_WRITER, report_writer_node)
    builder.add_node(ROUTE_ERROR_END, error_end_node)

    builder.add_conditional_edges(
        START,
        route_after_start,
        {
            ROUTE_PLANNER: ROUTE_PLANNER,
            ROUTE_ERROR_END: ROUTE_ERROR_END,
        },
    )
    builder.add_conditional_edges(
        ROUTE_PLANNER,
        route_after_planning,
        {
            ROUTE_RESEARCH: ROUTE_RESEARCH,
            ROUTE_ERROR_END: ROUTE_ERROR_END,
        },
    )
    builder.add_conditional_edges(
        ROUTE_RESEARCH,
        route_after_research,
        {
            ROUTE_ANALYST: ROUTE_ANALYST,
            ROUTE_REPORT_WRITER: ROUTE_REPORT_WRITER,
            ROUTE_ERROR_END: ROUTE_ERROR_END,
        },
    )
    builder.add_conditional_edges(
        ROUTE_ANALYST,
        route_after_analysis,
        {
            ROUTE_FACT_CHECKER: ROUTE_FACT_CHECKER,
            ROUTE_REPORT_WRITER: ROUTE_REPORT_WRITER,
            ROUTE_ERROR_END: ROUTE_ERROR_END,
        },
    )
    builder.add_conditional_edges(
        ROUTE_FACT_CHECKER,
        route_after_fact_check,
        {
            ROUTE_ADDITIONAL_RESEARCH: ROUTE_ADDITIONAL_RESEARCH,
            ROUTE_REPORT_WRITER: ROUTE_REPORT_WRITER,
            ROUTE_ERROR_END: ROUTE_ERROR_END,
        },
    )
    builder.add_conditional_edges(
        ROUTE_ADDITIONAL_RESEARCH,
        route_after_research,
        {
            ROUTE_ANALYST: ROUTE_ANALYST,
            ROUTE_REPORT_WRITER: ROUTE_REPORT_WRITER,
            ROUTE_ERROR_END: ROUTE_ERROR_END,
        },
    )
    builder.add_conditional_edges(
        ROUTE_REPORT_WRITER,
        route_after_report,
        {
            ROUTE_END: END,
            ROUTE_ERROR_END: ROUTE_ERROR_END,
        },
    )
    builder.add_edge(ROUTE_ERROR_END, END)

    return builder.compile()


def _prepare_state(
    research_input: ResearchInput | None = None,
    research_topic: str | None = None,
    user_requirements: str = "",
    research_depth: ResearchDepth = "Standard",
    max_subtopics: int = 4,
    max_research_iterations: int = 1,
) -> ResearchState:
    """Validate inputs and construct initial ResearchState."""
    if research_input is not None:
        return create_initial_state(
            research_topic=research_input.research_topic,
            user_requirements=research_input.user_requirements,
            research_depth=research_input.research_depth,
            max_subtopics=research_input.max_subtopics,
            max_research_iterations=research_input.max_research_iterations,
        )
    if research_topic is None:
        raise ValueError("Provide either research_input or research_topic.")
    return create_initial_state(
        research_topic=research_topic,
        user_requirements=user_requirements,
        research_depth=research_depth,
        max_subtopics=max_subtopics,
        max_research_iterations=max_research_iterations,
    )


def run_research(
    research_input: ResearchInput | None = None,
    *,
    research_topic: str | None = None,
    user_requirements: str = "",
    research_depth: ResearchDepth = "Standard",
    max_subtopics: int = 4,
    max_research_iterations: int = 1,
    workflow: Any | None = None,
) -> ResearchState:
    """Validate input, run the compiled LangGraph workflow, and return the final state."""
    initial_state = _prepare_state(
        research_input=research_input,
        research_topic=research_topic,
        user_requirements=user_requirements,
        research_depth=research_depth,
        max_subtopics=max_subtopics,
        max_research_iterations=max_research_iterations,
    )
    compiled = workflow if workflow is not None else build_research_workflow()
    return compiled.invoke(initial_state)


def stream_research(
    research_input: ResearchInput | None = None,
    *,
    research_topic: str | None = None,
    user_requirements: str = "",
    research_depth: ResearchDepth = "Standard",
    max_subtopics: int = 4,
    max_research_iterations: int = 1,
    workflow: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream real node-by-node state updates from the compiled LangGraph workflow."""
    initial_state = _prepare_state(
        research_input=research_input,
        research_topic=research_topic,
        user_requirements=user_requirements,
        research_depth=research_depth,
        max_subtopics=max_subtopics,
        max_research_iterations=max_research_iterations,
    )
    compiled = workflow if workflow is not None else build_research_workflow()
    yield from compiled.stream(initial_state, stream_mode="updates")
