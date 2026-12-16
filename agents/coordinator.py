"""Coordinator Agent for orchestrating subtopic research tasks and updating shared state."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.researcher import ResearchAgent, ResearchFinding, ResearchOutput
from graph.state import ResearchPlan, ResearchState, SubtopicPlan
from tools.source_extractor import SourceMetadata

TaskStatus = Literal["pending", "running", "completed", "failed"]


class ResearchTask(BaseModel):
    """Tracks execution state for a single subtopic research assignment."""

    task_id: str = Field(min_length=2)
    subtopic: str = Field(min_length=1)
    queries: list[str] = Field(default_factory=list)
    status: TaskStatus = Field(default="pending")
    attempts: int = Field(default=0, ge=0)
    error: str | None = Field(default=None)
    output: ResearchOutput | None = Field(default=None)


class CoordinatorResult(BaseModel):
    """Aggregated outcome from executing all subtopic research tasks."""

    tasks: list[ResearchTask] = Field(default_factory=list)
    research_outputs: list[ResearchOutput] = Field(default_factory=list)
    sources: list[SourceMetadata] = Field(default_factory=list)
    findings: list[ResearchFinding] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    completed_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)


class CoordinatorAgent:
    """Distributes planned subtopics to ResearchAgent, handles retries, and consolidates outputs."""

    def __init__(
        self,
        research_agent: ResearchAgent | None = None,
        max_retries: int = 1,
        max_results_per_query: int = 3,
    ) -> None:
        if max_retries < 0 or max_retries > 3:
            raise ValueError("max_retries must be between 0 and 3.")
        if max_results_per_query < 1 or max_results_per_query > 10:
            raise ValueError("max_results_per_query must be between 1 and 10.")

        self.research_agent = (
            research_agent if research_agent is not None else ResearchAgent()
        )
        self.max_retries = max_retries
        self.max_results_per_query = max_results_per_query

    def create_tasks(self, plan: ResearchPlan) -> list[ResearchTask]:
        """Build pending ResearchTask objects from a ResearchPlan."""
        tasks: list[ResearchTask] = []
        for idx, subtopic in enumerate(plan.subtopics, start=1):
            clean_queries = [q.strip() for q in subtopic.search_queries if q and q.strip()]
            tasks.append(
                ResearchTask(
                    task_id=f"T{idx}",
                    subtopic=subtopic.title,
                    queries=clean_queries,
                    status="pending",
                )
            )
        return tasks

    def execute_plan(
        self,
        plan: ResearchPlan,
        existing_sources: list[SourceMetadata] | None = None,
    ) -> CoordinatorResult:
        """Create and run tasks for every subtopic with isolated failures and controlled retries."""
        if not plan.subtopics:
            return CoordinatorResult(
                warnings=["Research plan contains no subtopics; no research tasks executed."]
            )

        tasks = self.create_tasks(plan)
        raw_outputs: list[ResearchOutput] = []
        errors: list[str] = []
        warnings: list[str] = []

        # Reserve unique starting source indices so subtopics do not clash before consolidation.
        next_source_index = len(existing_sources or []) + 1

        for task in tasks:
            if not task.queries:
                task.status = "failed"
                task.error = f"Task {task.task_id} ('{task.subtopic}') has no search queries."
                errors.append(task.error)
                continue

            completed_output = self._run_task_with_retries(
                task=task,
                start_source_index=next_source_index,
            )
            if completed_output is not None:
                raw_outputs.append(completed_output)
                next_source_index += len(completed_output.sources)
                for err in completed_output.errors:
                    warnings.append(f"[{task.task_id} - {task.subtopic}] {err}")
            elif task.error:
                errors.append(task.error)

        canonical_outputs, canonical_sources, canonical_findings = self._consolidate_outputs(
            raw_outputs=raw_outputs,
            existing_sources=existing_sources or [],
        )

        completed_count = sum(1 for t in tasks if t.status == "completed")
        failed_count = sum(1 for t in tasks if t.status == "failed")

        return CoordinatorResult(
            tasks=tasks,
            research_outputs=canonical_outputs,
            sources=canonical_sources,
            findings=canonical_findings,
            errors=errors,
            warnings=warnings,
            completed_count=completed_count,
            failed_count=failed_count,
        )

    def run_on_state(self, state: ResearchState) -> dict[str, Any]:
        """Execute coordinated research from ResearchState and return a state update dict."""
        plan = state.get("research_plan")
        if plan is None:
            subtopics: list[SubtopicPlan] = state.get("subtopics") or []
            plan = ResearchPlan(
                objective=f"Investigate {state['research_topic']}",
                subtopics=subtopics,
            )

        existing_sources = list(state.get("sources") or [])
        result = self.execute_plan(plan=plan, existing_sources=existing_sources)
        return self.build_state_update(result=result, has_existing_sources=bool(existing_sources))

    @staticmethod
    def build_state_update(
        result: CoordinatorResult,
        has_existing_sources: bool = False,
    ) -> dict[str, Any]:
        """Convert a CoordinatorResult into a partial update compatible with ResearchState."""
        has_any_sources = bool(result.sources) or has_existing_sources
        all_tasks_failed = (result.failed_count > 0 or bool(result.errors)) and not has_any_sources
        status = "failed" if all_tasks_failed else "researching"
        warnings = list(result.warnings)
        if not has_any_sources and not all_tasks_failed and not warnings:
            warnings.append("No web sources were retrieved across planned subtopics.")

        return {
            "research_outputs": result.research_outputs,
            "sources": result.sources,
            "findings": result.findings,
            "status": status,
            "current_stage": "coordinator_research",
            "stage_history": ["coordinator_research"],
            "errors": result.errors,
            "warnings": warnings,
        }

    def _run_task_with_retries(
        self,
        task: ResearchTask,
        start_source_index: int,
    ) -> ResearchOutput | None:
        """Execute a single ResearchTask with up to self.max_retries retries on failure."""
        max_attempts = 1 + self.max_retries
        last_error: str | None = None

        for attempt in range(1, max_attempts + 1):
            task.status = "running"
            task.attempts = attempt
            try:
                output = self.research_agent.run(
                    subtopic=task.subtopic,
                    queries=task.queries,
                    max_results_per_query=self.max_results_per_query,
                    start_source_index=start_source_index,
                )
            except Exception as exc:
                last_error = f"Task {task.task_id} ('{task.subtopic}') raised error on attempt {attempt}: {exc}"
                continue

            # If all searches failed and returned zero sources, retry before marking failed.
            if not output.sources and output.errors:
                last_error = (
                    f"Task {task.task_id} ('{task.subtopic}') retrieved no sources on attempt "
                    f"{attempt}: {'; '.join(output.errors)}"
                )
                continue

            task.status = "completed"
            task.error = None
            task.output = output
            return output

        task.status = "failed"
        task.error = last_error or f"Task {task.task_id} ('{task.subtopic}') failed."
        task.output = None
        return None

    @staticmethod
    def _consolidate_outputs(
        raw_outputs: list[ResearchOutput],
        existing_sources: list[SourceMetadata],
    ) -> tuple[list[ResearchOutput], list[SourceMetadata], list[ResearchFinding]]:
        """Deduplicate URLs globally and remap Source IDs so citations remain 100% traceable."""
        url_to_canonical_id: dict[str, str] = {
            src.url: src.source_id for src in existing_sources
        }
        next_index = len(existing_sources) + 1
        new_sources: list[SourceMetadata] = []
        canonical_outputs: list[ResearchOutput] = []
        canonical_findings: list[ResearchFinding] = []

        for output in raw_outputs:
            local_to_canonical: dict[str, str] = {}
            remapped_sources: list[SourceMetadata] = []

            for src in output.sources:
                canonical_id = url_to_canonical_id.get(src.url)
                if canonical_id is None:
                    canonical_id = f"S{next_index}"
                    next_index += 1
                    url_to_canonical_id[src.url] = canonical_id
                    updated_src = src.model_copy(update={"source_id": canonical_id})
                    new_sources.append(updated_src)
                else:
                    updated_src = src.model_copy(update={"source_id": canonical_id})

                local_to_canonical[src.source_id] = canonical_id
                remapped_sources.append(updated_src)

            remapped_findings: list[ResearchFinding] = []
            seen_in_subtopic: dict[tuple[str, str], ResearchFinding] = {}
            for finding in output.findings:
                mapped_ids: list[str] = []
                for sid in finding.source_ids:
                    mapped_id = local_to_canonical.get(sid)
                    if mapped_id and mapped_id not in mapped_ids:
                        mapped_ids.append(mapped_id)
                if mapped_ids:
                    norm_summary = " ".join(finding.summary.split()).casefold()
                    dedup_key = (finding.subtopic.strip().casefold(), norm_summary)
                    existing_item = seen_in_subtopic.get(dedup_key)
                    if existing_item is not None:
                        combined_ids = list(dict.fromkeys(existing_item.source_ids + mapped_ids))
                        updated_existing = existing_item.model_copy(
                            update={"source_ids": combined_ids}
                        )
                        seen_in_subtopic[dedup_key] = updated_existing
                        idx = remapped_findings.index(existing_item)
                        remapped_findings[idx] = updated_existing
                    else:
                        remapped = finding.model_copy(update={"source_ids": mapped_ids})
                        seen_in_subtopic[dedup_key] = remapped
                        remapped_findings.append(remapped)

            canonical_findings.extend(remapped_findings)

            canonical_outputs.append(
                output.model_copy(
                    update={
                        "sources": remapped_sources,
                        "findings": remapped_findings,
                    }
                )
            )

        return canonical_outputs, new_sources, canonical_findings
