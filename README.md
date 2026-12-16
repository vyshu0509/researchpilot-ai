# ResearchPilot AI

ResearchPilot AI is a multi-agent research assistant built with Python, LangGraph, Pydantic, SQLite, and Streamlit. Given a research topic and depth settings, it decomposes the question into structured subtopics, collects and normalizes web sources, synthesizes findings, audits factual claims against retrieved source text, runs bounded follow-up searches when evidence is insufficient, and generates structured Markdown/plain-text reports with traceable `[S#]` citations.

---

## Problem Statement

Multi-topic technical research is hard to automate reliably with a single prompt:

- Investigating broad topics across multiple angles in one pass produces shallow coverage or redundant searches.
- Retrieved sources frequently disagree, omit publication dates, or provide only partial evidence.
- LLM-generated summaries can fabricate statistics, URLs, or citation IDs that do not exist in retrieved evidence.
- Sources and claims must remain auditable from raw search snippets through to the final bibliography.

ResearchPilot AI addresses these issues by separating planning, retrieval, synthesis, fact-checking, and report writing into explicit LangGraph stages backed by Pydantic schema validation, source-ID enforcement, and local session persistence.

---

## Key Features

- **LangGraph Multi-Agent Orchestration:** Typed `ResearchState` with field reducers (`_merge_sources`, `_merge_findings`, `_merge_unique_strings`) and deterministic routing (`graph/routing.py`).
- **Research Planning & Task Coordination:** `ResearchPlannerAgent` scales query count by depth (`Basic`, `Standard`, `Detailed`) while `CoordinatorAgent` manages per-subtopic tasks, retries, failure isolation, and canonical `S1..Sn` ID assignment.
- **Replaceable Web Search & LLM Providers:** Supports Google Gemini (`ChatGoogleGenerativeAI`) and Tavily Search (`TavilySearchProvider`) alongside deterministic `MockChatModel` and `MockSearchProvider`.
- **Evidence Analysis & Claim Fact-Checking:** `AnalysisAgent` separates source-backed insights (`themes`, `agreements`, `disagreements`, `research_gaps`) from `interpretation_notes`; `FactCheckerAgent` classifies claims (`Supported by sources`, `Partially supported`, `Conflicting evidence`, `Unsupported`, `Requires additional research`) and strips invalid citations.
- **Bounded Conditional Additional Research:** Automatically executes targeted follow-up rounds up to `max_research_iterations` when `insufficient_evidence` is flagged, while skipping extra search loops when `fact_check_failed` is `True`.
- **Citation Traceability & Prompt-Injection Guards:** Sanitizes untrusted snippets, wraps retrieved evidence in XML tags (`<retrieved_sources>`, `<collected_evidence>`, `<source_evidence>`), drops or downgrades unbacked claims, and builds `## References` exclusively from verified `SourceMetadata` URLs.
- **SQLite Session Persistence & History:** Atomically stores sessions, ordered sources/findings, analysis, fact-checks, and final reports (`database/repository.py`) for pagination, reopening without agent re-execution, and confirmed deletion.
- **Streamlit Dashboard & Report Exports:** Shows real-time `st.status` updates, a collapsible **Workflow Execution Trace** (`stage_history` + `research_iteration`), a 5-tab results view, non-fatal partial-failure warnings, and `.md`/`.txt` downloads (`ReportService`).
- **Offline Mock Mode & Quality Evaluation Harness:** Runs end-to-end without API keys (`MOCK_MODE=true`) and includes a deterministic 6-scenario evaluation suite (`evaluation/`).

---

## Application Preview

*All screenshots below were captured from the live Streamlit application running in **Mock Mode** (`MOCK_MODE=true`) against an isolated temporary SQLite database.*

### 1. Dashboard & Research Input
![ResearchPilot AI Dashboard and Input Form](assets/screenshots/dashboard.png)

### 2. Workflow Execution Trace & Executive Summary
![Workflow Execution Trace and Executive Summary](assets/screenshots/workflow-trace.png)

### 3. Complete Research Report with Inline Citations
![Complete Research Report with Inline Citations](assets/screenshots/research-report.png)

### 4. Claim Fact-Checking & Verification Verdicts
![Fact Checking Tab and Claim Verifications](assets/screenshots/fact-checking.png)

### 5. SQLite Research History & Reopened Sessions
![Research History Sidebar and Sources Tab](assets/screenshots/research-history.png)

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Streamlit UI (app.py)"]
    RS["ResearchService (services/research_service.py)"]
    REP["ReportService (services/report_service.py)"]
    WF["LangGraph Workflow (graph/workflow.py)"]
    AG["6 Specialized Agents (agents/*.py)"]
    PROV["LLM & Search Providers (services/ & tools/)"]
    REPO["ResearchRepository (database/repository.py)"]
    SQL["SQLite Database (researchpilot.db)"]

    UI --> RS
    UI --> REP
    UI --> REPO
    RS --> WF
    WF --> AG
    AG --> PROV
    REPO --> REP
    REPO --> SQL
```

For full architectural details, see:
- [System Architecture](docs/architecture.md)
- [LangGraph Workflow & Routing](docs/workflow.md)
- [Multi-Agent Design](docs/agents.md)
- [SQLite Database Design](docs/database.md)
- [Technical Decisions & Trade-Offs](docs/technical-decisions.md)

---

## Technology Stack

| Technology | Role in ResearchPilot AI |
|---|---|
| **Python (3.11+)** | Core runtime (`3.11.5` used for development and verification) |
| **Streamlit** | Multi-tab dashboard, live workflow status display, `.md`/`.txt` download buttons, and Research History sidebar |
| **LangGraph** | Stateful `StateGraph` orchestration, node reducers, conditional branching, and update streaming |
| **LangChain** | `langchain-core` message/tool abstractions and structured-output bindings |
| **Google Gemini** | Live LLM provider via `langchain-google-genai` (`ChatGoogleGenerativeAI`) |
| **Tavily Search** | Live web search provider via `langchain-tavily` (`TavilySearch`) |
| **Pydantic (v2)** | Strict schema validation for inputs, agent structured outputs, configuration, and DB reconstruction |
| **SQLite (`sqlite3`)** | Local relational + JSON persistence with `PRAGMA foreign_keys = ON` and `PRAGMA user_version` migrations |
| **Pytest** | Automated unit, integration, UI (`AppTest`), repository, and evaluation regression testing |

---

## How It Works

1. **Topic Submission:** The user enters a research topic, optional instructions, research depth (`Basic`, `Standard`, or `Detailed`), maximum subtopics (`1–7`), and max additional research iterations (`0–3`) in `app.py`.
2. **Planning:** `ResearchPlannerAgent` breaks the topic into non-overlapping `SubtopicPlan` items and search queries.
3. **Coordination:** `CoordinatorAgent` creates tracked tasks (`T1..Tn`), runs them sequentially, handles retries (`max_retries`), and canonicalizes `S1..Sn` IDs without duplicating URLs.
4. **Evidence Collection:** `ResearchAgent` queries `SearchProvider`, normalizes HTTP/HTTPS `SourceMetadata`, and extracts source-grounded `ResearchFinding` items.
5. **Analysis:** `AnalysisAgent` synthesizes themes, agreements, disagreements, key insights, and research gaps while keeping analytical interpretation separate.
6. **Fact-Checking:** `FactCheckerAgent` audits claims against retrieved source snippets, flags weak/undated sources, and rejects fabricated citation IDs.
7. **Conditional Additional Research:** If `insufficient_evidence` is `True`, `fact_check_failed` is `False`, follow-up queries exist, and `research_iteration < max_research_iterations`, the graph loops through `additional_research` back to analysis and fact-checking.
8. **Report Generation:** `ReportWriterAgent` assembles a structured Markdown report (`FinalReport`) with verified `[S#]` inline citations, limitations, and a `## References` bibliography.
9. **Persistence & History:** `ResearchRepository.save_session()` writes the session atomically to SQLite so completed or failed runs can be reopened later from the Research History sidebar without re-running agents.

---

## Installation and Quick Start (Windows PowerShell)

### 1. Clone and set up the environment

```powershell
git clone <your-repository-url>
cd researchpilot-ai

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(If `py -3.11` is not registered on your system or `python` defaults to a different interpreter version, run `& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv` with your Python 3.11 path.)*

### 2. Configure `.env`

```powershell
Copy-Item .env.example .env
```

Default `.env.example` settings run in **Mock Mode** without requiring API credentials:

| Variable | Default / Fallback | Purpose |
|---|---|---|
| `MOCK_MODE` | `true` | `true` uses deterministic offline mock providers; `false` selects live Gemini and Tavily clients |
| `LLM_PROVIDER` | `google_genai` | Configured LLM backend |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name used in live mode |
| `GOOGLE_API_KEY` | *(empty)* | Gemini API key (falls back to `GEMINI_API_KEY` if unset) |
| `SEARCH_PROVIDER` | `tavily` | Configured web search backend |
| `TAVILY_API_KEY` | *(empty)* | Tavily API key required when `MOCK_MODE=false` |
| `DATABASE_PATH` | `researchpilot.db` | Local SQLite database file path |

### 3. Launch the Streamlit application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Mock Mode and Live Mode

| Aspect | Mock Mode (`MOCK_MODE=true`) | Live Mode (`MOCK_MODE=false`) |
|---|---|---|
| **Credentials needed** | None | Valid `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) and `TAVILY_API_KEY` |
| **Providers used** | `MockChatModel` and `MockSearchProvider` | `ChatGoogleGenerativeAI` and `TavilySearchProvider` |
| **API cost** | Zero | Subject to Gemini and Tavily provider usage/quota limits |
| **Behavior** | Deterministic synthetic sources (`example.org` / `example.edu`), mock synthesis, real routing/guardrails/DB/UI | External web retrieval and live Gemini structured-output calls |
| **Verification status** | End-to-end pipeline and UI verified (`140` tests) | Client init, 5-schema binding, and mocked error handling verified; **live endpoint calls not yet executed** |

> **Important:** Mock Mode outputs deterministic template data for offline development and demonstrations; it does not perform live internet searches or reflect real-world factual accuracy.

---

## Usage Example

Example configuration in the Streamlit dashboard:

- **Research Topic:** `Impact of generative AI on software engineering, including productivity, automated testing, workforce trends, and limitations.`
- **Research Depth:** `Standard` (`2` queries per subtopic)
- **Maximum Subtopics:** `4`
- **Max Additional Research Iterations:** `1`

During execution, the UI streams completed LangGraph node labels inside `st.status`. Afterward, the dashboard presents:
- Executive summary metrics (depth, source count, word count, cited sources) and `.md` / `.txt` download buttons.
- Collapsible **Workflow Execution Trace** showing actual `stage_history` stages and `research_iteration` count.
- Five detail tabs: **Complete Report**, **Research Findings** (grouped by subtopic), **Sources** (IDs, domains, URLs, snippets), **Analysis** (themes, agreements, disagreements, gaps), and **Fact Checking** (claim statuses, supporting IDs, weak-source notes).

---

## Database and Research History

Every submitted execution (completed or failed) is persisted atomically across six SQLite tables (`research_sessions`, `sources`, `findings`, `analysis_results`, `fact_check_results`, `reports`) with `PRAGMA foreign_keys = ON` and schema versioning via `PRAGMA user_version = 1`.

From the **Research History** sidebar, users can:
- Browse saved sessions newest-first with pagination (`5` items per page).
- Reopen any saved session via `ResearchRepository.get_session()` to inspect its report, tabs, and workflow trace without re-running agents.
- Delete a session permanently after explicit two-step confirmation (`ON DELETE CASCADE`).

See [SQLite Database Design](docs/database.md) for the full ER diagram and table constraints.

---

## Evaluation and Testing

### Automated Test Suite

Run the offline regression suite (no API keys required; executes zero live API calls):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

- **Component 2 Verified Baseline:** **140 passed** (`0` failed, `0` skipped) across unit, workflow, UI (`AppTest`), repository, dependency, and evaluation tests. *(Reflects the Component 2 baseline run in Mock Mode, not a guarantee after future environment changes.)*

### Deterministic Research Quality Evaluation (`evaluation/`)

The standalone evaluation suite in `evaluation/` tests six reproducible Mock Mode scenarios (`ResearchQualityEvaluator`):

1. `straightforward_genai` — Baseline multi-subtopic coverage and report completeness.
2. `ambiguous_future_work` — Underspecified prompt handling and scope framing.
3. `conflicting_microservices` — Contrasting sources, disagreement detection, and `Conflicting evidence` verification.
4. `insufficient_quantum_diagnostics` — Sparse undated evidence triggering follow-up research and uncertainty flags.
5. `unsupported_citation_guard` — Adversarial `[S99]`/`[S88]`/`[S77]` injections verifying stripping and claim downgrading.
6. `partial_failure_cloud` — Simulated single-subtopic search outage testing partial error surfacing and zero fabricated citations.

Measured metrics include `source_relevance_rate`, `duplicate_url_count`, `finding_coverage_rate`, `citation_validity_rate`, `hallucinated_citation_ids`, `fact_check_consistency_rate`, `report_completeness_score`, and `unique_line_ratio`. Note that lexical relevance and specificity checks measure token overlap and word counts rather than true semantic entailment.

Run the evaluation tests or print the JSON evaluation summary in Mock Mode:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_evaluation.py -v
.\.venv\Scripts\python.exe -c "import json; from evaluation import ResearchQualityEvaluator; print(json.dumps(ResearchQualityEvaluator().evaluate_dataset().model_dump(), indent=2))"
```

---

## Project Structure

```text
researchpilot-ai/
├── app.py                          # Streamlit dashboard, onboarding, trace, and history UI
├── requirements.txt                # Bounded Python dependencies
├── .env.example                    # Environment variable template (defaults to MOCK_MODE=true)
├── .gitignore
├── agents/
│   ├── planner.py                  # ResearchPlannerAgent
│   ├── coordinator.py              # CoordinatorAgent (task tracking, retries, ID remapping)
│   ├── researcher.py               # ResearchAgent
│   ├── analyst.py                  # AnalysisAgent
│   ├── fact_checker.py             # FactCheckerAgent
│   └── report_writer.py            # ReportWriterAgent
├── graph/
│   ├── state.py                    # ResearchState TypedDict, Pydantic models, state reducers
│   ├── routing.py                  # Pure deterministic routing functions
│   └── workflow.py                 # LangGraph StateGraph assembly, run_research, stream_research
├── prompts/                        # System/user prompt builders with untrusted-data XML wrapping
├── services/
│   ├── llm_provider.py             # LLMConfig, MockChatModel, ChatGoogleGenerativeAI factory
│   ├── research_service.py         # ResearchService, ResearchServiceResult, compiled graph cache
│   └── report_service.py           # ReportService, ReportPackage, .md/.txt formatting & export
├── tools/
│   ├── web_search.py               # SearchConfig, MockSearchProvider, TavilySearchProvider
│   └── source_extractor.py         # SourceMetadata validation, URL & text sanitization
├── database/
│   ├── connection.py               # SQLite connection, schema v1 DDL, PRAGMA user_version
│   └── repository.py               # Atomic save, list, get, and delete session operations
├── evaluation/
│   ├── dataset.py                  # 6 deterministic evaluation scenarios
│   └── evaluator.py                # ResearchQualityEvaluator and metric calculations
├── docs/                           # Architecture, workflow, agent, DB, and decision docs
├── assets/
│   └── screenshots/                # Mock Mode UI showcase screenshots referenced in README
├── tests/                          # Pytest suites (unit, workflow, repository, UI, evaluation)
├── utils/                          # Placeholder utilities package (__init__.py)
└── generated_reports/              # Target directory for file exports (.gitkeep)
```

---

## Limitations and Future Improvements

- **Live API Verification Pending:** External HTTP calls to Gemini and Tavily have not yet been executed because API keys are not configured in this environment; live latency, rate limits, and real-world LLM adherence remain unverified end-to-end.
- **Mock Mode Quality Limits:** Mock providers generate deterministic template text rather than real web synthesis; broad prompts reuse generic template subtopics unless running against a live LLM.
- **Lexical Evaluation Scope:** `evaluation/evaluator.py` checks structural completeness, citation traceability, and token overlap, not semantic truth against external ground truth.
- **Sequential Subtopic Execution:** `CoordinatorAgent` runs subtopic tasks sequentially to keep `S1..Sn` IDs deterministic and error isolation simple.
- **Single-User Local Persistence:** SQLite history has no multi-user authentication, topic search/filtering, or PDF export yet; `fact_check_failed` is preserved in reopened runs via stored `errors`, empty `claim_checks`, and report limitations rather than a separate schema column.
- **Workflow Cache Scope:** In `app.py`, each Streamlit rerun constructs a fresh `ResearchService`, whereas long-lived callers reuse `_compiled_cache` (which uses SHA-256 secret fingerprints for `env_sig` and does not track monkeypatches to inner `get_llm()`/`get_search_provider()` functions on an existing instance).

---

## Technical Documentation

- [docs/architecture.md](docs/architecture.md) — System layers and component interactions
- [docs/workflow.md](docs/workflow.md) — LangGraph nodes, routing rules, and state reducers
- [docs/agents.md](docs/agents.md) — Agent inputs, outputs, schemas, and safety rules
- [docs/database.md](docs/database.md) — SQLite ER diagram, constraints, and repository API
- [docs/technical-decisions.md](docs/technical-decisions.md) — Engineering rationale and trade-offs

---

## License

No license has been selected for this repository yet.
