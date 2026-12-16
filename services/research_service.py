"""Application service coordinating multi-agent research runs for UI and CLI callers."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Callable, Iterator

from pydantic import BaseModel, Field

from agents.researcher import ResearchFinding
from graph.state import (
    AnalysisResult,
    FactCheckResult,
    FinalReport,
    ResearchDepth,
    ResearchInput,
    ResearchPlan,
    ResearchState,
    SubtopicPlan,
    WorkflowStatus,
    _merge_findings,
    _merge_sources,
    _merge_unique_strings,
    create_initial_state,
)
from graph.workflow import build_research_workflow, run_research, stream_research
from services.llm_provider import LLMConfig, LLMProviderError, MockChatModel
from tools.source_extractor import SourceMetadata
from tools.web_search import MockSearchProvider, SearchConfig, SearchError, SearchProvider

_STAGE_LABELS: dict[str, str] = {
    "planner": "Planning research",
    "research": "Searching sources",
    "analyst": "Analysing findings",
    "fact_checker": "Fact-checking claims",
    "additional_research": "Conducting additional research",
    "report_writer": "Writing the report",
    "error_end": "Terminating after error",
}

_LIST_APPEND_FIELDS = {
    "research_outputs",
    "stage_history",
    "errors",
    "warnings",
}


class ResearchProgressEvent(BaseModel):
    """Real-time progress event emitted as each LangGraph workflow node finishes."""

    node: str
    stage_label: str
    status: str
    update: dict[str, Any] = Field(default_factory=dict)


class ResearchServiceResult(BaseModel):
    """Structured research output returned by ResearchService for UI presentation."""

    success: bool
    status: WorkflowStatus
    research_topic: str
    user_requirements: str = ""
    research_depth: ResearchDepth = "Standard"
    max_subtopics: int = Field(default=4, ge=1, le=7)
    max_research_iterations: int = Field(default=1, ge=0, le=3)
    mock_mode: bool = True
    research_plan: ResearchPlan | None = None
    subtopics: list[SubtopicPlan] = Field(default_factory=list)
    sources: list[SourceMetadata] = Field(default_factory=list)
    findings: list[ResearchFinding] = Field(default_factory=list)
    analysis: AnalysisResult | None = None
    fact_checks: FactCheckResult | None = None
    final_report: FinalReport | None = None
    stage_history: list[str] = Field(default_factory=list)
    research_iteration: int = 0
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @classmethod
    def from_state(
        cls,
        state: ResearchState,
        mock_mode: bool = True,
    ) -> "ResearchServiceResult":
        """Build a ResearchServiceResult from a completed or failed ResearchState."""
        status = state["status"]
        final_report = state.get("final_report")
        success = status == "completed" and final_report is not None
        return cls(
            success=success,
            status=status,
            research_topic=state["research_topic"],
            user_requirements=state.get("user_requirements", ""),
            research_depth=state.get("research_depth", "Standard"),
            max_subtopics=int(state.get("max_subtopics", 4)),
            max_research_iterations=int(state.get("max_research_iterations", 1)),
            mock_mode=mock_mode,
            research_plan=state.get("research_plan"),
            subtopics=list(state.get("subtopics") or []),
            sources=list(state.get("sources") or []),
            findings=list(state.get("findings") or []),
            analysis=state.get("analysis"),
            fact_checks=state.get("fact_checks"),
            final_report=final_report,
            stage_history=list(state.get("stage_history") or []),
            research_iteration=int(state.get("research_iteration", 0)),
            warnings=list(state.get("warnings") or []),
            errors=list(state.get("errors") or []),
        )


def _apply_state_update(state: ResearchState, update: dict[str, Any]) -> None:
    """Apply a LangGraph node update onto an accumulated ResearchState copy."""
    for key, value in update.items():
        if key == "sources":
            state["sources"] = _merge_sources(state["sources"], list(value))
        elif key == "findings":
            state["findings"] = _merge_findings(state["findings"], list(value))
        elif key == "search_queries":
            state["search_queries"] = _merge_unique_strings(
                state["search_queries"], list(value)
            )
        elif key in _LIST_APPEND_FIELDS:
            state[key] = list(state[key]) + list(value)  # type: ignore[literal-required]
        else:
            state[key] = value  # type: ignore[literal-required]


class ResearchService:
    """Clean, UI-agnostic facade over the multi-agent LangGraph research workflow."""

    def __init__(
        self,
        llm: Any | None = None,
        search_provider: SearchProvider | None = None,
        workflow: Any | None = None,
        max_retries: int = 1,
        max_results_per_query: int = 3,
    ) -> None:
        self.llm = llm
        self.search_provider = search_provider
        self._workflow = workflow
        self.max_retries = max_retries
        self.max_results_per_query = max_results_per_query
        self._compiled_cache: tuple[tuple[Any, ...], Any] | None = None

    @staticmethod
    def validate_input(
        research_topic: str,
        user_requirements: str = "",
        research_depth: ResearchDepth = "Standard",
        max_subtopics: int = 4,
        max_research_iterations: int = 1,
    ) -> ResearchInput:
        """Validate user inputs using the shared ResearchInput Pydantic model."""
        return ResearchInput(
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_depth=research_depth,
            max_subtopics=max_subtopics,
            max_research_iterations=max_research_iterations,
        )

    @staticmethod
    def is_mock_mode() -> bool:
        """Return True when either LLM or Search configuration is running in Mock Mode."""
        return LLMConfig.from_env().mock_mode or SearchConfig.from_env().mock_mode

    @staticmethod
    def _fingerprint_secret(value: str | None) -> str | None:
        """Return a deterministic SHA-256 digest so raw secrets are never retained in cache keys."""
        if value is None:
            return None
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def _resolve_workflow(self) -> Any:
        """Return an injected workflow or compile/reuse one using configured providers."""
        if self._workflow is not None:
            return self._workflow
        env_sig = (
            os.getenv("MOCK_MODE"),
            os.getenv("LLM_PROVIDER"),
            os.getenv("GEMINI_MODEL"),
            self._fingerprint_secret(os.getenv("GOOGLE_API_KEY")),
            self._fingerprint_secret(os.getenv("GEMINI_API_KEY")),
            os.getenv("SEARCH_PROVIDER"),
            self._fingerprint_secret(os.getenv("TAVILY_API_KEY")),
        )
        cache_key = (
            id(build_research_workflow),
            id(self.llm) if self.llm is not None else None,
            id(self.search_provider) if self.search_provider is not None else None,
            self.max_retries,
            self.max_results_per_query,
            env_sig,
        )
        if self._compiled_cache is not None and self._compiled_cache[0] == cache_key:
            return self._compiled_cache[1]
        compiled = build_research_workflow(
            llm=self.llm,
            search_provider=self.search_provider,
            max_retries=self.max_retries,
            max_results_per_query=self.max_results_per_query,
        )
        self._compiled_cache = (cache_key, compiled)
        return compiled

    @staticmethod
    def _build_error_progress_event(message: str) -> ResearchProgressEvent:
        """Build a terminal failed progress event matching the error_end workflow contract."""
        return ResearchProgressEvent(
            node="error_end",
            stage_label=_STAGE_LABELS["error_end"],
            status="failed",
            update={
                "status": "failed",
                "current_stage": "error_end",
                "stage_history": ["error_end"],
                "errors": [message],
            },
        )

    def stream_progress(
        self,
        research_input: ResearchInput | None = None,
        *,
        research_topic: str | None = None,
        user_requirements: str = "",
        research_depth: ResearchDepth = "Standard",
        max_subtopics: int = 4,
        max_research_iterations: int = 1,
    ) -> Iterator[ResearchProgressEvent]:
        """Yield real progress events from stream_research() as workflow nodes finish.

        Error-handling contract:
        - Input validation errors (`ValidationError` / `ValueError`) raise before streaming.
        - Expected configuration and workflow initialization failures (`LLMProviderError`,
          `SearchError`, and initialization-time `ValueError`, `RuntimeError`, or `OSError`)
          yield a terminal `ResearchProgressEvent` with `node="error_end"`,
          `status="failed"`, and `update["errors"]` populated, then stop.
        - Unexpected programming errors (such as `TypeError`, `AttributeError`, or `KeyError`)
          are never silently swallowed and propagate to the caller.
        """
        validated = self._coerce_input(
            research_input=research_input,
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_depth=research_depth,
            max_subtopics=max_subtopics,
            max_research_iterations=max_research_iterations,
        )
        try:
            compiled = self._resolve_workflow()
            if compiled is None or not hasattr(compiled, "stream"):
                raise RuntimeError("Workflow initialization did not return a streamable graph.")
        except (LLMProviderError, SearchError, ValueError, RuntimeError, OSError) as exc:
            yield self._build_error_progress_event(f"Research initialization failed: {exc}")
            return

        try:
            for event in stream_research(research_input=validated, workflow=compiled):
                for node_name, update in event.items():
                    yield ResearchProgressEvent(
                        node=node_name,
                        stage_label=_STAGE_LABELS.get(
                            node_name, node_name.replace("_", " ").title()
                        ),
                        status=str(update.get("status", "running")),
                        update=dict(update),
                    )
        except (LLMProviderError, SearchError) as exc:
            yield self._build_error_progress_event(f"Research execution failed: {exc}")

    def _detect_mock_mode(self) -> bool:
        """Return True when either LLM or Search uses Mock Mode."""
        llm_mock = (
            isinstance(self.llm, MockChatModel)
            if self.llm is not None
            else LLMConfig.from_env().mock_mode
        )
        search_mock = (
            isinstance(self.search_provider, MockSearchProvider)
            if self.search_provider is not None
            else SearchConfig.from_env().mock_mode
        )
        return llm_mock or search_mock

    def execute(
        self,
        research_input: ResearchInput | None = None,
        *,
        research_topic: str | None = None,
        user_requirements: str = "",
        research_depth: ResearchDepth = "Standard",
        max_subtopics: int = 4,
        max_research_iterations: int = 1,
        on_progress: Callable[[ResearchProgressEvent], None] | None = None,
    ) -> ResearchServiceResult:
        """Validate inputs, run the LangGraph workflow, and return structured results."""
        validated = self._coerce_input(
            research_input=research_input,
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_depth=research_depth,
            max_subtopics=max_subtopics,
            max_research_iterations=max_research_iterations,
        )
        mock_active = self._detect_mock_mode()

        try:
            compiled = self._resolve_workflow()
            if on_progress is None:
                final_state = run_research(research_input=validated, workflow=compiled)
                return ResearchServiceResult.from_state(final_state, mock_mode=mock_active)

            accumulated = create_initial_state(
                research_topic=validated.research_topic,
                user_requirements=validated.user_requirements,
                research_depth=validated.research_depth,
                max_subtopics=validated.max_subtopics,
                max_research_iterations=validated.max_research_iterations,
            )
            for event in stream_research(research_input=validated, workflow=compiled):
                for node_name, update in event.items():
                    _apply_state_update(accumulated, update)
                    on_progress(
                        ResearchProgressEvent(
                            node=node_name,
                            stage_label=_STAGE_LABELS.get(
                                node_name, node_name.replace("_", " ").title()
                            ),
                            status=str(update.get("status", accumulated["status"])),
                            update=dict(update),
                        )
                    )
            return ResearchServiceResult.from_state(accumulated, mock_mode=mock_active)

        except (LLMProviderError, SearchError, Exception) as exc:
            return ResearchServiceResult(
                success=False,
                status="failed",
                research_topic=validated.research_topic,
                user_requirements=validated.user_requirements,
                research_depth=validated.research_depth,
                max_subtopics=validated.max_subtopics,
                max_research_iterations=validated.max_research_iterations,
                mock_mode=mock_active,
                errors=[f"Research execution failed: {exc}"],
            )

    def _coerce_input(
        self,
        research_input: ResearchInput | None,
        research_topic: str | None,
        user_requirements: str,
        research_depth: ResearchDepth,
        max_subtopics: int,
        max_research_iterations: int,
    ) -> ResearchInput:
        """Return a validated ResearchInput from either an object or keyword arguments."""
        if research_input is not None:
            return ResearchInput.model_validate(research_input)
        if research_topic is None:
            raise ValueError("Provide either research_input or research_topic.")
        return self.validate_input(
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_depth=research_depth,
            max_subtopics=max_subtopics,
            max_research_iterations=max_research_iterations,
        )
