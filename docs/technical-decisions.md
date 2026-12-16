# Technical Decisions & Engineering Trade-Offs

This document explains the architectural choices, reliability guardrails, and explicit trade-offs in ResearchPilot AI, distinguishing what is implemented today from future enhancements.

---

## 1. Orchestration & State Management

- **Why LangGraph (`StateGraph`):** ResearchPilot AI requires conditional looping (`fact_checker` -> `additional_research` -> `analyst` -> `fact_checker`), deterministic termination (`error_end`), and real node-by-node streaming (`stream_mode="updates"`). Modeling transitions in `graph/routing.py` as pure Python functions keeps control flow testable without invoking any LLM, unlike unconstrained autonomous agent loops.
- **Why Shared Typed State (`ResearchState`):** Agents read and return partial updates to a single `TypedDict` with explicit reducers (`_merge_sources`, `_merge_findings`, `_merge_unique_strings`, `operator.add`). This avoids brittle free-text handoffs between agents and prevents accidental URL or follow-up finding duplication across iterations.
- **Sequential Subtopic Execution in `CoordinatorAgent`:** `CoordinatorAgent.execute_plan()` intentionally executes subtopics sequentially rather than concurrently. That trade-off guarantees deterministic `S1..Sn` canonical ID assignment, clean URL deduplication across tasks, and simple per-task failure isolation and retries without race conditions.

---

## 2. Structured Outputs & Citation Integrity

- **Why Pydantic Structured Outputs (`with_structured_output`):** Every LLM stage validates outputs against explicit Pydantic models (`LLMResearchPlan`, `LLMResearchFindings`, `AnalysisResult`, `FactCheckResult`, `FinalReport`), catching schema drift early and enabling consistent UI/DB serialization.
- **Why Source IDs Are Generated & Validated Deterministically:** Raw search outputs are normalized once in `tools/source_extractor.py` (`normalize_search_results()`) into HTTP/HTTPS-validated `SourceMetadata` objects with sequential `S1..Sn` IDs. Downstream agents (`ResearchAgent`, `AnalysisAgent`, `FactCheckerAgent`, `ReportWriterAgent`) and `ResearchRepository._validate_session_invariants()` strip or reject any `[S#]` ID not present in `sources`, rebuild `## References` solely from real `SourceMetadata` URLs, and downgrade `Supported by sources`, `Partially supported`, or `Conflicting evidence` claims that lose valid backing IDs to `Unsupported`.
- **Untrusted Input Handling (`<retrieved_sources>`, `<collected_evidence>`, `<source_evidence>`):** `sanitize_retrieved_text()` strips control characters and bounds snippet lengths to 2000 chars, while prompt templates wrap retrieved web text inside explicit untrusted-data XML tags instructing models to treat snippets strictly as data rather than instructions.

---

## 3. Replaceable Providers & Mock Mode

- **Provider Abstractions (`services/llm_provider.py`, `tools/web_search.py`):** `get_llm()` and `get_search_provider()` isolate `ChatGoogleGenerativeAI` and `TavilySearchProvider` (`SearchProvider` protocol) behind `LLMConfig` and `SearchConfig`, allowing another LLM or search backend to be swapped without rewriting any agent. Placeholder `.env.example` strings are rejected as missing keys, and `_redact_secret()` strips raw API keys from SDK error strings.
- **Why Mock Mode Exists (`MOCK_MODE=true`):** Enables zero-cost offline development, deterministic regression tests (**140 tests**), and reproducible UI demonstrations without API credentials.
- **Honest Status of Live Providers:** Live `ChatGoogleGenerativeAI` 5-schema binding and `TavilySearchProvider` error/empty-result semantics (`ToolException("No search results found...")` and `{"error": ...}` payloads in `langchain-tavily==0.2.18`) were verified offline and with mocks; **live HTTP requests against external Gemini and Tavily endpoints have not yet been executed** because API keys are not configured.

---

## 4. Persistence, Caching & Evaluation

- **Why SQLite (`database/connection.py`, `database/repository.py`):** Zero-server local storage fits a single-user portfolio/desktop research assistant cleanly. Structured metadata and normalized `sources`/`findings` rows live in indexed relational tables (`ON DELETE CASCADE` with `PRAGMA foreign_keys = ON`), while nested structures (`research_plan_json`, `claim_checks_json`) use JSON columns validated via Pydantic on load.
- **Atomic Persistence:** `ResearchRepository.save_session()` validates all citation invariants first, rejects duplicate `session_id`s (`DuplicateSessionError`), batches `sources` and `findings` via `conn.executemany()`, and writes all tables inside a single `get_connection()` transaction that rolls back atomically on error.
- **Workflow Caching & Secret Fingerprinting (`services/research_service.py`):** `ResearchService._resolve_workflow()` caches the compiled LangGraph graph in `_compiled_cache` keyed by provider references, builder identity, and `env_sig` (`MOCK_MODE`, providers, model, and SHA-256 fingerprints via `_fingerprint_secret()` for `GOOGLE_API_KEY`, `GEMINI_API_KEY`, and `TAVILY_API_KEY`). Raw API keys are never retained in `_compiled_cache`, logged, or stored in SQLite. *(Trade-off: in `app.py`, `get_research_service()` instantiates a fresh `ResearchService` per Streamlit rerun, while long-lived callers reusing one instance gain cached graph reuse; `_compiled_cache` does not track monkeypatches to inner `get_llm()`/`get_search_provider()` functions unless env vars or `build_research_workflow` change.)*
- **Offline Research Quality Evaluation (`evaluation/`):** `ResearchQualityEvaluator` runs 6 deterministic Mock Mode scenarios covering straightforward, ambiguous, conflicting, sparse/insufficient, adversarial-citation, and partial-failure cases. Objective checks (zero hallucinated citations, required sections, conflict/uncertainty surfacing) are kept strictly separate from lexical heuristics (`source_relevance_rate`, `finding_specificity_rate` — which measure token overlap/length rather than true semantic entailment).

---

## 5. Implemented Behavior vs. Future Improvements

| Area | Implemented Today | Future Improvement (Not Yet Built) |
|---|---|---|
| **Subtopic Execution** | Sequential per-task execution in `CoordinatorAgent` | Bounded parallel subtopic workers if live API latency requires speedup |
| **Report Exports** | Browser `.md` / `.txt` downloads + `ReportService.export_report()` | Optional PDF export |
| **Fact-Check Failure Persistence** | Tracked via in-memory `fact_check_failed` during workflow + preserved `errors` / empty `claim_checks` / limitation notes in SQLite | Optional schema v2 column on `fact_check_results` if querying failed verifications directly |
| **Search Filtering & Multi-User** | Single-user local SQLite history with pagination, open, and confirmed delete | Topic search/filtering, auth, and hosted multi-user storage |
| **Live API Evaluation** | Mock Mode & offline SDK compatibility verified | End-to-end live Gemini + Tavily quality evaluation once API keys are provided |
