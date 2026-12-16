# System Architecture

ResearchPilot AI is a modular multi-agent research assistant built with Python 3.11, LangGraph, Pydantic, SQLite, and Streamlit. Given a research topic and depth configuration, it decomposes the question into subtopics, searches and normalizes web sources, synthesizes findings, audits claims against retrieved evidence, optionally executes bounded follow-up research, and persists complete sessions locally.

---

## 1. Layered Architecture Overview

```mermaid
flowchart LR
    UI["Streamlit Dashboard (app.py)"]
    RS["ResearchService (services/research_service.py)"]
    REP["ReportService (services/report_service.py)"]
    WF["LangGraph Workflow (graph/workflow.py)"]
    ST["Shared ResearchState (graph/state.py)"]
    AG["6 Specialized Agents (agents/*.py)"]
    LLM["LLM Provider (services/llm_provider.py)"]
    SRCH["Search & Extraction (tools/*.py)"]
    REPO["ResearchRepository (database/repository.py)"]
    DB["SQLite Storage (database/connection.py)"]

    UI --> RS
    UI --> REP
    UI --> REPO
    RS --> WF
    WF <--> ST
    WF --> AG
    AG --> LLM
    AG --> SRCH
    REPO --> REP
    REPO --> DB
```

---

## 2. Layer Responsibilities

| Layer | Modules | Responsibilities |
|---|---|---|
| **Presentation (UI)** | `app.py` | Renders the research input form, live `st.status` stage updates, `Workflow Execution Trace`, 5-tab results dashboard, `.md`/`.txt` browser downloads, and paginated Research History sidebar. Contains zero business or SQL logic. |
| **Application Services** | `services/research_service.py`, `services/report_service.py` | `ResearchService` validates `ResearchInput`, resolves/caches the compiled LangGraph graph, runs `run_research()` or `stream_research()`, and normalizes failures into `ResearchServiceResult`. `ReportService` extracts `ReportPackage` and formats/exports Markdown and plain text. |
| **Orchestration** | `graph/state.py`, `graph/routing.py`, `graph/workflow.py` | Defines the typed `ResearchState`, state reducers, deterministic routing functions, and compiled LangGraph `StateGraph` connecting all six agents plus `error_end`. |
| **Multi-Agent Layer** | `agents/*.py`, `prompts/*.py` | Six single-responsibility agents communicating via structured Pydantic models and partial `ResearchState` updates. Prompts wrap retrieved evidence in untrusted-data XML tags. |
| **Provider & Tooling Layer** | `services/llm_provider.py`, `tools/web_search.py`, `tools/source_extractor.py` | Protocol/factory abstractions supporting `MockChatModel` / `ChatGoogleGenerativeAI` and `MockSearchProvider` / `TavilySearchProvider`, plus URL validation, deduplication, and text sanitization. |
| **Persistence** | `database/connection.py`, `database/repository.py` | Manages SQLite connections (`PRAGMA foreign_keys = ON`), `PRAGMA user_version = 1` schema initialization, and atomic session `save_session`, `list_sessions`, `get_session`, and `delete_session`. |
| **Offline Evaluation** | `evaluation/dataset.py`, `evaluation/evaluator.py` | Separate Mock Mode evaluation harness (`ResearchQualityEvaluator`) scoring source relevance, citation traceability, conflict handling, uncertainty reporting, and report completeness across 6 scenarios. |

---

## 3. End-to-End Request & Data Flow

1. **Input Validation & Run Trigger (`app.py` -> `ResearchService`):**
   - `app.py` collects form inputs and validates them via `ResearchService.validate_input(...)` (`ResearchInput`).
   - On submission, `app.py` generates a `run_session_id` (`uuid.uuid4()`), registers an `on_progress` callback, and calls `research_service.execute(research_input=validated_input, on_progress=handle_progress)`.
2. **Workflow Compilation & Execution (`ResearchService` -> `graph/workflow.py`):**
   - `ResearchService._resolve_workflow()` compiles `build_research_workflow(...)` once per configuration signature (`_compiled_cache` stores SHA-256 fingerprints of API key env vars rather than plaintext secrets) and calls `stream_research(...)` when `on_progress` is supplied (or `run_research(...)` otherwise).
   - Each LangGraph node reads `ResearchState`, calls its assigned agent's `run_on_state(state)` (or `run(...)` in `planner_node`), and returns a partial state update merged via field reducers (`_merge_sources`, `_merge_findings`, `_merge_unique_strings`, `operator.add`).
3. **Provider Abstraction (`services/llm_provider.py`, `tools/web_search.py`):**
   - `get_llm()` returns `MockChatModel` when `MOCK_MODE=true` or `ChatGoogleGenerativeAI` when `MOCK_MODE=false` with a valid `GOOGLE_API_KEY` / `GEMINI_API_KEY`.
   - `get_search_provider()` returns `MockSearchProvider` when `MOCK_MODE=true` or `TavilySearchProvider` when `MOCK_MODE=false` with a valid `TAVILY_API_KEY`.
   - *Note:* Live Gemini and Tavily HTTP endpoints have not yet been executed against external credentials; live integration is verified offline via SDK schema binding and mocked tests.
4. **Persistence & History Reconstruction (`app.py` -> `ResearchRepository`):**
   - `_persist_session()` saves both completed and failed runs once (tracked via `st.session_state["saved_session_ids"]`) inside an atomic SQLite transaction (`ResearchRepository.save_session()`).
   - If persistence raises `DuplicateSessionError`, `RepositoryValidationError`, `RepositoryError`, or `DatabaseError`, the UI shows a non-blocking warning while preserving the displayed research result.
   - Reopening an item from the sidebar calls `repository.get_session(session_id)` and reconstructs a validated `ResearchServiceResult` without re-running agents.
5. **Formatting & Downloads (`ReportService`):**
   - `_render_results_dashboard()` calls `report_service.extract(result)` once to produce `ReportPackage` (title, executive summary, Markdown, plain text, word count, source count), and `_render_executive_summary_and_downloads()` reuses `package.markdown_content` and `package.plain_text_content` with `ReportService.sanitize_filename()` for `.md`/`.txt` browser downloads. `ReportService.export_report()` also supports writing `.md`/`.txt` files safely to `generated_reports/` with path-traversal checks.
