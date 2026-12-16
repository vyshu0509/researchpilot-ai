"""Streamlit web dashboard for ResearchPilot AI multi-agent research, verification, and history."""

from __future__ import annotations

import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from agents.researcher import ResearchFinding
from database.connection import DatabaseError
from database.repository import (
    DuplicateSessionError,
    RepositoryError,
    RepositoryValidationError,
    ResearchRepository,
    SessionSummary,
)
from graph.state import AnalysisResult, FactCheckResult, ResearchInput
from services.report_service import ReportPackage, ReportService, ReportServiceError
from services.research_service import (
    ResearchProgressEvent,
    ResearchService,
    ResearchServiceResult,
)
from tools.source_extractor import SourceMetadata

load_dotenv()

DEPTH_OPTIONS = ["Basic", "Standard", "Detailed"]
HISTORY_PAGE_SIZE = 5

_WORKFLOW_STAGE_LABELS: dict[str, str] = {
    "initialized": "Session initialized",
    "planner": "Planning research (Planner Agent)",
    "coordinator_research": "Searching sources & extracting findings (Coordinator & Research Agents)",
    "analyst": "Analysing findings (Analysis Agent)",
    "fact_checker": "Fact-checking claims (Fact-Checking Agent)",
    "additional_research": "Conducting additional research (Follow-up Verification)",
    "report_writer": "Writing the final report (Report Writer Agent)",
    "error_end": "Terminated after workflow error",
}


def is_mock_mode() -> bool:
    """Return True when MOCK_MODE is enabled in environment variables."""
    return os.getenv("MOCK_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}


def get_research_service() -> ResearchService:
    """Construct the ResearchService instance used by the UI."""
    return ResearchService()


def get_report_service() -> ReportService:
    """Construct the ReportService instance used by the UI."""
    return ReportService()


def get_repository() -> ResearchRepository:
    """Construct the SQLite ResearchRepository instance used by the UI."""
    return ResearchRepository()


def _init_session_state() -> None:
    """Ensure required Streamlit session_state keys exist across reruns."""
    defaults: dict[str, Any] = {
        "latest_result": None,
        "progress_events": [],
        "last_error": None,
        "persistence_error": None,
        "active_session_id": None,
        "saved_session_ids": set(),
        "history_page": 0,
        "confirm_delete_session_id": None,
        "history_notice": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _inject_styles() -> None:
    """Apply clean dark-navy and neutral SaaS dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b1320;
            color: #e6edf7;
        }
        div[data-testid="stMetric"] {
            background-color: #121d31;
            border: 1px solid #24344d;
            border-radius: 10px;
            padding: 12px 16px;
        }
        div[data-testid="stForm"] {
            background-color: #111b2d;
            border: 1px solid #24344d;
            border-radius: 12px;
            padding: 20px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_validation_error(exc: ValidationError) -> str:
    """Turn Pydantic ValidationError details into a concise user-friendly message."""
    messages: list[str] = []
    for err in exc.errors():
        field = ".".join(str(loc) for loc in err.get("loc", []))
        msg = err.get("msg", "Invalid input")
        if field == "research_topic":
            messages.append("Research topic must contain at least 3 non-whitespace characters.")
        else:
            messages.append(f"{field}: {msg}" if field else msg)
    return " ".join(messages)


def _render_status_bar() -> None:
    """Display active execution mode and configured providers without exposing secrets."""
    mock_enabled = is_mock_mode()
    llm_provider = os.getenv("LLM_PROVIDER", "google_genai")
    search_provider = os.getenv("SEARCH_PROVIDER", "tavily")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Execution Mode", "Mock Mode" if mock_enabled else "Live API Mode")
    with col2:
        st.metric("LLM Provider", llm_provider)
    with col3:
        st.metric("Search Provider", search_provider)


def _persist_session(
    repository: ResearchRepository | None,
    result: ResearchServiceResult,
    session_id: str,
    created_at: str,
    finished_at: str,
    research_input: ResearchInput,
) -> None:
    """Save a completed or failed execution once without discarding UI results on error."""
    if session_id in st.session_state["saved_session_ids"]:
        return

    if repository is None:
        st.session_state["persistence_error"] = (
            "Database is unavailable; the research result is shown below for this session only."
        )
        return

    try:
        repository.save_session(
            result=result,
            session_id=session_id,
            created_at=created_at,
            finished_at=finished_at,
            research_input=research_input,
        )
        saved_ids = set(st.session_state["saved_session_ids"])
        saved_ids.add(session_id)
        st.session_state["saved_session_ids"] = saved_ids
        st.session_state["persistence_error"] = None
    except DuplicateSessionError as exc:
        st.session_state["persistence_error"] = (
            f"Session already exists in history ({exc}); displayed result was not overwritten."
        )
    except RepositoryValidationError as exc:
        st.session_state["persistence_error"] = (
            f"Could not save session due to repository validation: {exc}"
        )
    except RepositoryError as exc:
        st.session_state["persistence_error"] = (
            f"Could not save research session in repository: {exc}"
        )
    except DatabaseError as exc:
        st.session_state["persistence_error"] = (
            f"Could not save research session to database: {exc}"
        )


def _render_research_form(
    research_service: ResearchService,
    repository: ResearchRepository | None,
) -> None:
    """Render the research input form, validate inputs, execute workflow, and save session."""
    st.subheader("Start New Research")

    with st.form("research_input_form", clear_on_submit=False):
        research_topic = st.text_area(
            "Research Topic",
            placeholder=(
                "e.g., Impact of generative AI on software engineering, including "
                "productivity, software testing, employment trends, and limitations."
            ),
            height=110,
            key="input_research_topic",
        )
        user_requirements = st.text_area(
            "Additional Instructions (Optional)",
            placeholder="Optional scope, focus areas, or comparison angles.",
            height=70,
            key="input_user_requirements",
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            research_depth = st.selectbox(
                "Research Depth",
                options=DEPTH_OPTIONS,
                index=1,
                key="input_research_depth",
            )
        with col2:
            max_subtopics = st.slider(
                "Maximum Subtopics",
                min_value=1,
                max_value=7,
                value=4,
                key="input_max_subtopics",
            )
        with col3:
            max_iterations = st.slider(
                "Max Additional Research Iterations",
                min_value=0,
                max_value=3,
                value=1,
                key="input_max_iterations",
            )

        submitted = st.form_submit_button("Start Research", type="primary")

    if not submitted:
        return

    st.session_state["last_error"] = None
    st.session_state["persistence_error"] = None
    st.session_state["history_notice"] = None
    st.session_state["progress_events"] = []

    try:
        validated_input = research_service.validate_input(
            research_topic=research_topic,
            user_requirements=user_requirements,
            research_depth=research_depth,  # type: ignore[arg-type]
            max_subtopics=int(max_subtopics),
            max_research_iterations=int(max_iterations),
        )
    except ValidationError as exc:
        st.session_state["last_error"] = _format_validation_error(exc)
        st.error(st.session_state["last_error"])
        return

    run_session_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    recorded_events: list[dict[str, Any]] = []

    with st.status("Running multi-agent research workflow...", expanded=True) as status_box:
        def handle_progress(event: ResearchProgressEvent) -> None:
            recorded_events.append(
                {
                    "node": event.node,
                    "stage_label": event.stage_label,
                    "status": event.status,
                }
            )
            st.write(f"Completed stage: **{event.stage_label}** (`{event.status}`)")

        result = research_service.execute(
            research_input=validated_input,
            on_progress=handle_progress,
        )
        final_label = (
            "Research workflow completed."
            if result.success
            else "Research workflow finished with errors."
        )
        status_box.update(
            label=final_label,
            state="complete" if result.success else "error",
        )

    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st.session_state["progress_events"] = recorded_events
    st.session_state["latest_result"] = result
    st.session_state["active_session_id"] = run_session_id
    st.session_state["history_page"] = 0
    st.session_state["confirm_delete_session_id"] = None

    _persist_session(
        repository=repository,
        result=result,
        session_id=run_session_id,
        created_at=started_at,
        finished_at=finished_at,
        research_input=validated_input,
    )


def _render_executive_summary_and_downloads(
    result: ResearchServiceResult,
    package: ReportPackage | None,
    report_service: ReportService,
) -> None:
    """Display report title, executive summary, metrics, and .md/.txt download actions."""
    if package is None:
        st.subheader(f"Research Results: {result.research_topic}")
        st.info("No executive summary or formatted report is available for this run.")
        return

    st.subheader(package.title)
    st.caption(f"Topic: {package.research_topic or result.research_topic}")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Research Depth", package.research_depth)
    with m2:
        st.metric("Sources Collected", str(package.source_count))
    with m3:
        st.metric("Report Words", str(package.word_count))
    with m4:
        st.metric("Cited Sources", str(len(package.cited_source_ids)))

    st.markdown("**Executive Summary**")
    st.write(package.executive_summary)

    base_name = package.research_topic or package.title
    md_text = package.markdown_content.rstrip() + "\n"
    txt_text = package.plain_text_content.rstrip() + "\n"
    md_filename = report_service.sanitize_filename(base_name, extension="md")
    txt_filename = report_service.sanitize_filename(base_name, extension="txt")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Markdown (.md)",
            data=md_text,
            file_name=md_filename,
            mime="text/markdown",
            key="download_markdown_btn",
        )
    with dl2:
        st.download_button(
            label="Download Plain Text (.txt)",
            data=txt_text,
            file_name=txt_filename,
            mime="text/plain",
            key="download_text_btn",
        )


def _render_complete_report_tab(package: ReportPackage | None) -> None:
    """Render the full Markdown report preserving citations and reference links."""
    if package is None:
        st.info("No complete report was generated for this run.")
        return
    st.markdown(package.markdown_content)


def _render_findings_tab(findings: list[ResearchFinding]) -> None:
    """Render research findings grouped by subtopic with citation IDs."""
    if not findings:
        st.info("No research findings were collected for this run.")
        return

    grouped: dict[str, list[ResearchFinding]] = defaultdict(list)
    for item in findings:
        grouped[item.subtopic].append(item)

    for subtopic, items in grouped.items():
        with st.expander(f"{subtopic} ({len(items)} finding(s))", expanded=True):
            for idx, finding in enumerate(items, start=1):
                cites = ", ".join(f"[{sid}]" for sid in finding.source_ids) or "None"
                st.markdown(f"**{idx}.** {finding.summary}  \n*Citations:* {cites}")
                if finding.confidence_note:
                    st.caption(finding.confidence_note)


def _render_sources_tab(sources: list[SourceMetadata]) -> None:
    """Render collected sources with ID, title, domain, URL, and publication metadata."""
    if not sources:
        st.info("No sources were collected for this run.")
        return

    for src in sources:
        published = src.published_date or "Unknown date"
        with st.expander(f"[{src.source_id}] {src.title} ({src.publisher})", expanded=False):
            st.markdown(
                f"- **Source ID:** `{src.source_id}`\n"
                f"- **Title:** {src.title}\n"
                f"- **Domain:** `{src.publisher}`\n"
                f"- **Published:** {published}\n"
                f"- **Subtopic:** {src.subtopic}\n"
                f"- **URL:** [{src.url}]({src.url})"
            )
            st.caption(src.retrieved_info)


def _render_bullet_section(heading: str, items: list[str]) -> None:
    """Render a labeled bullet list or an empty-state note."""
    st.markdown(f"**{heading}**")
    if not items:
        st.caption("None identified.")
        return
    for item in items:
        st.markdown(f"- {item}")


def _render_analysis_tab(analysis: AnalysisResult | None) -> None:
    """Render identified themes, agreements, disagreements, insights, and research gaps."""
    if analysis is None:
        st.info("No analysis output was generated for this run.")
        return

    _render_bullet_section("Identified Themes", analysis.themes)
    col_a, col_b = st.columns(2)
    with col_a:
        _render_bullet_section("Agreements Between Sources", analysis.agreements)
    with col_b:
        _render_bullet_section("Disagreements & Conflicting Evidence", analysis.disagreements)

    _render_bullet_section("Key Insights", analysis.key_insights)
    _render_bullet_section("Research Gaps", analysis.research_gaps)
    if analysis.interpretation_notes:
        _render_bullet_section("Analytical Interpretation Notes", analysis.interpretation_notes)


def _render_fact_checking_tab(
    fact_checks: FactCheckResult | None,
    research_iteration: int,
) -> None:
    """Render claim verification statuses, supporting IDs, and follow-up details."""
    if fact_checks is None:
        st.info("No fact-checking results were generated for this run.")
        return

    st.caption(
        f"Additional research rounds completed: {research_iteration} | "
        f"Insufficient evidence flagged: {'Yes' if fact_checks.insufficient_evidence else 'No'}"
    )

    if fact_checks.followup_queries:
        _render_bullet_section("Follow-up Research Queries", fact_checks.followup_queries)

    if fact_checks.weak_or_outdated_sources:
        _render_bullet_section(
            "Weak or Undated Sources Flagged",
            fact_checks.weak_or_outdated_sources,
        )

    st.markdown("**Claim Verifications**")
    if not fact_checks.claim_checks:
        st.info("No individual claims were audited.")
        return

    for check in fact_checks.claim_checks:
        cites = ", ".join(f"[{sid}]" for sid in check.supporting_source_ids) or "None"
        st.markdown(
            f"- **[{check.status}]** {check.claim}  \n"
            f"  *Supporting Source IDs:* {cites}"
        )
        if check.explanation:
            st.caption(check.explanation)
        if check.recommended_correction:
            st.caption(f"Recommended note: {check.recommended_correction}")


def _render_partial_failed_details(result: ResearchServiceResult) -> None:
    """Render any partial artifacts captured on a failed session."""
    if not (result.sources or result.findings or result.research_plan):
        return

    with st.expander("Partial Results Captured Before Failure", expanded=False):
        if result.research_plan is not None:
            st.markdown(f"**Planned Objective:** {result.research_plan.objective}")
        if result.sources:
            _render_sources_tab(result.sources)
        if result.findings:
            _render_findings_tab(result.findings)


def _render_empty_onboarding() -> None:
    """Display concise onboarding instructions when no research session is active."""
    with st.container(border=True):
        st.markdown("**Welcome to ResearchPilot AI**")
        st.markdown(
            "ResearchPilot AI coordinates specialized LangGraph agents—**Planner**, **Coordinator**, "
            "**Researcher**, **Analyst**, **Fact-Checker**, and **Report Writer**—to break down a "
            "topic, collect web evidence, audit factual claims against sources, and synthesize a "
            "citation-verified report.\n\n"
            "1. **Enter a research topic** above and choose your depth, subtopic count, and "
            "additional-research budget.\n"
            "2. Click **Start Research** to watch live LangGraph stages execute (or reopen any "
            "saved run from the **Research History** sidebar).\n"
            "3. Inspect the structured report, findings, sources, analysis, claim verification "
            "verdicts, and workflow trace, then export as **Markdown (.md)** or **Plain Text (.txt)**."
        )


def _render_workflow_trace(result: ResearchServiceResult) -> None:
    """Display actual persisted LangGraph stage history and iteration metadata."""
    stage_history = list(result.stage_history or [])
    with st.expander("Workflow Execution Trace", expanded=False):
        st.caption(
            f"Final status: `{result.status}` | "
            f"Additional research rounds completed: {result.research_iteration} "
            f"(max configured: {result.max_research_iterations}) | "
            f"Stages recorded: {len(stage_history)}"
        )
        if not stage_history:
            st.info("No workflow stage history was recorded for this session.")
            return

        lines = []
        for idx, stage in enumerate(stage_history, start=1):
            label = _WORKFLOW_STAGE_LABELS.get(stage, stage.replace("_", " ").title())
            lines.append(f"{idx}. **{label}** (`{stage}`)")
        st.markdown("\n".join(lines))


def _render_results_dashboard(report_service: ReportService) -> None:
    """Render the full Research Results Dashboard from session state."""
    persistence_error: str | None = st.session_state.get("persistence_error")
    result: ResearchServiceResult | None = st.session_state.get("latest_result")

    if persistence_error:
        st.warning(persistence_error)

    if result is None:
        _render_empty_onboarding()
        return

    st.divider()
    if not result.success:
        error_text = "; ".join(result.errors) or "Research execution failed."
        st.error(f"Research failed: {error_text}")
        _render_workflow_trace(result)
        _render_partial_failed_details(result)
        return

    st.success(
        f"Research completed for '{result.research_topic}' "
        f"({len(result.sources)} source(s), {len(result.findings)} finding(s))."
    )
    _render_workflow_trace(result)

    if result.warnings:
        with st.expander(f"Warnings ({len(result.warnings)})", expanded=False):
            for warn in result.warnings:
                st.warning(warn)

    if result.errors:
        with st.expander(
            f"Non-fatal Errors / Partial Failures ({len(result.errors)})",
            expanded=True,
        ):
            for err in result.errors:
                st.error(err)

    package: ReportPackage | None = None
    try:
        package = report_service.extract(result)
    except ReportServiceError as exc:
        st.warning(f"Report formatting notice: {exc}")

    _render_executive_summary_and_downloads(result, package, report_service)

    tab_report, tab_findings, tab_sources, tab_analysis, tab_fact_check = st.tabs(
        [
            "Complete Report",
            "Research Findings",
            "Sources",
            "Analysis",
            "Fact Checking",
        ]
    )
    with tab_report:
        _render_complete_report_tab(package)
    with tab_findings:
        _render_findings_tab(result.findings)
    with tab_sources:
        _render_sources_tab(result.sources)
    with tab_analysis:
        _render_analysis_tab(result.analysis)
    with tab_fact_check:
        _render_fact_checking_tab(result.fact_checks, result.research_iteration)


def _format_session_timestamp(raw_ts: str) -> str:
    """Format an ISO timestamp concisely for sidebar history display."""
    return raw_ts[:19].replace("T", " ")


def _render_history_item(
    summary: SessionSummary,
    repository: ResearchRepository,
) -> None:
    """Render a single saved session entry with Open and confirmed Delete actions."""
    is_active = summary.session_id == st.session_state.get("active_session_id")
    badge = "Completed" if summary.success else f"Failed ({summary.status})"
    active_tag = " [Active]" if is_active else ""

    with st.container(border=True):
        st.markdown(f"**{summary.research_topic}**{active_tag}")
        st.caption(
            f"{_format_session_timestamp(summary.created_at)} | "
            f"{badge} | {summary.research_depth} | "
            f"{summary.source_count} source(s)"
        )

        col_open, col_del = st.columns(2)
        with col_open:
            if st.button("Open", key=f"open_session_{summary.session_id}"):
                try:
                    loaded = repository.get_session(summary.session_id)
                except DatabaseError as exc:
                    st.session_state["history_notice"] = (
                        f"Could not load session: {exc}"
                    )
                    st.rerun()
                if loaded is None:
                    st.session_state["history_notice"] = (
                        "That session could not be found. It may have been deleted."
                    )
                else:
                    st.session_state["latest_result"] = loaded
                    st.session_state["active_session_id"] = summary.session_id
                    st.session_state["persistence_error"] = None
                    st.session_state["history_notice"] = None
                    st.session_state["confirm_delete_session_id"] = None
                st.rerun()

        with col_del:
            if st.button("Delete", key=f"delete_session_{summary.session_id}"):
                st.session_state["confirm_delete_session_id"] = summary.session_id
                st.session_state["history_notice"] = None
                st.rerun()

        if st.session_state.get("confirm_delete_session_id") == summary.session_id:
            st.warning("Confirm permanent deletion of this session?")
            c_yes, c_no = st.columns(2)
            with c_yes:
                if st.button(
                    "Confirm Delete",
                    key=f"confirm_delete_{summary.session_id}",
                ):
                    try:
                        deleted = repository.delete_session(summary.session_id)
                    except DatabaseError as exc:
                        st.session_state["history_notice"] = (
                            f"Could not delete session: {exc}"
                        )
                        st.rerun()

                    if not deleted:
                        st.session_state["history_notice"] = (
                            "Session was already missing or deleted."
                        )
                    else:
                        st.session_state["history_notice"] = "Session deleted."

                    if st.session_state.get("active_session_id") == summary.session_id:
                        st.session_state["active_session_id"] = None
                        st.session_state["latest_result"] = None
                    st.session_state["confirm_delete_session_id"] = None
                    st.rerun()

            with c_no:
                if st.button("Cancel", key=f"cancel_delete_{summary.session_id}"):
                    st.session_state["confirm_delete_session_id"] = None
                    st.rerun()


def _render_research_history(repository: ResearchRepository | None) -> None:
    """Render paginated SQLite Research History in the sidebar."""
    with st.sidebar:
        st.header("Research History")

        notice: str | None = st.session_state.get("history_notice")
        if notice:
            st.info(notice)

        if repository is None:
            st.error("Research history is unavailable because the database could not be initialized.")
            return

        page = max(0, int(st.session_state.get("history_page", 0)))
        try:
            rows = repository.list_sessions(
                limit=HISTORY_PAGE_SIZE + 1,
                offset=page * HISTORY_PAGE_SIZE,
            )
            if not rows and page > 0:
                page = max(0, page - 1)
                st.session_state["history_page"] = page
                rows = repository.list_sessions(
                    limit=HISTORY_PAGE_SIZE + 1,
                    offset=page * HISTORY_PAGE_SIZE,
                )
        except DatabaseError as exc:
            st.error(f"Could not load research history: {exc}")
            return

        if not rows:
            st.info("No saved research sessions yet. Run a topic to save history.")
            return

        has_next = len(rows) > HISTORY_PAGE_SIZE
        visible = rows[:HISTORY_PAGE_SIZE]

        for summary in visible:
            _render_history_item(summary, repository)

        if page > 0 or has_next:
            p_prev, p_next = st.columns(2)
            with p_prev:
                if st.button("Previous", disabled=(page == 0), key="history_prev_btn"):
                    st.session_state["history_page"] = page - 1
                    st.session_state["confirm_delete_session_id"] = None
                    st.rerun()
            with p_next:
                if st.button("Next", disabled=(not has_next), key="history_next_btn"):
                    st.session_state["history_page"] = page + 1
                    st.session_state["confirm_delete_session_id"] = None
                    st.rerun()
            st.caption(f"Page {page + 1}")


def main() -> None:
    """Render the ResearchPilot AI Streamlit dashboard."""
    st.set_page_config(
        page_title="ResearchPilot AI",
        page_icon="🧭",
        layout="wide",
    )
    _init_session_state()
    _inject_styles()

    st.title("ResearchPilot AI")
    st.caption(
        "Multi-agent research assistant powered by LangGraph, Pydantic, and configurable "
        "search & LLM providers."
    )

    _render_status_bar()
    st.divider()

    research_service = get_research_service()
    report_service = get_report_service()

    repository: ResearchRepository | None = None
    try:
        repository = get_repository()
    except DatabaseError as exc:
        st.session_state["persistence_error"] = f"Database initialization error: {exc}"

    _render_research_form(research_service, repository)
    _render_results_dashboard(report_service)
    _render_research_history(repository)


if __name__ == "__main__":
    main()
