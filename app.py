"""Streamlit entry point for ResearchPilot AI (Phase 5, Component 4: Results Dashboard)."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from agents.researcher import ResearchFinding
from graph.state import AnalysisResult, FactCheckResult
from services.report_service import ReportPackage, ReportService, ReportServiceError
from services.research_service import (
    ResearchProgressEvent,
    ResearchService,
    ResearchServiceResult,
)
from tools.source_extractor import SourceMetadata

load_dotenv()

DEPTH_OPTIONS = ["Basic", "Standard", "Detailed"]


def is_mock_mode() -> bool:
    """Return True when MOCK_MODE is enabled in environment variables."""
    return os.getenv("MOCK_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}


def get_research_service() -> ResearchService:
    """Construct the ResearchService instance used by the UI."""
    return ResearchService()


def get_report_service() -> ReportService:
    """Construct the ReportService instance used by the UI."""
    return ReportService()


def _init_session_state() -> None:
    """Ensure required Streamlit session_state keys exist across reruns."""
    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None
    if "progress_events" not in st.session_state:
        st.session_state["progress_events"] = []
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None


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


def _render_research_form(research_service: ResearchService) -> None:
    """Render the research input form, validate inputs, and run ResearchService."""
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

    st.session_state["progress_events"] = recorded_events
    st.session_state["latest_result"] = result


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
    md_text = report_service.to_markdown(result)
    txt_text = report_service.to_plain_text(result)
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


def _render_results_dashboard(report_service: ReportService) -> None:
    """Render the full Research Results Dashboard from session state."""
    result: ResearchServiceResult | None = st.session_state.get("latest_result")
    if result is None:
        return

    st.divider()
    if not result.success:
        error_text = "; ".join(result.errors) or "Research execution failed."
        st.error(f"Research failed: {error_text}")
        return

    st.success(
        f"Research completed for '{result.research_topic}' "
        f"({len(result.sources)} source(s), {len(result.findings)} finding(s))."
    )

    if result.warnings:
        with st.expander(f"Warnings ({len(result.warnings)})", expanded=False):
            for warn in result.warnings:
                st.warning(warn)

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

    _render_research_form(research_service)
    _render_results_dashboard(report_service)


if __name__ == "__main__":
    main()
