# Multi-Agent Design

ResearchPilot AI separates reasoning into six specialized agent classes inside `agents/`. Each agent communicates through typed Pydantic schemas and reads/updates fields on the shared LangGraph `ResearchState` without direct cross-agent hidden state.

---

## 1. Agent Responsibility & Data-Flow Summary

| Agent | Module | Primary Input(s) | Output / Schema | State Fields Written | Key Guardrail |
|---|---|---|---|---|---|
| **Research Planner** | `agents/planner.py` (`ResearchPlannerAgent`) | `research_topic`, `user_requirements`, `research_depth`, `max_subtopics` | `PlannerOutput` (`ResearchPlan`, `LLMResearchPlan`) | `research_plan`, `subtopics`, `search_queries`, `status`, `warnings`, `errors` | Deduplicates subtopics/queries; caps to `max_subtopics` (1–7); guarantees fallback subtopic |
| **Coordinator** | `agents/coordinator.py` (`CoordinatorAgent`) | `research_plan` (or `subtopics`), `sources` (`existing_sources`) | `CoordinatorResult` (`ResearchTask`, `ResearchOutput`) | `research_outputs`, `sources`, `findings`, `status`, `errors`, `warnings` | Retries transient search failures (`max_retries`); isolates task failures; canonicalizes `S1..Sn` IDs |
| **Research Agent** | `agents/researcher.py` (`ResearchAgent`) | `subtopic`, `queries`, `max_results_per_query`, `start_source_index` | `ResearchOutput` (`LLMResearchFindings`, `ResearchFinding`) | *(Consumed by Coordinator)* | Wraps snippets in `<retrieved_sources>` untrusted tags; strips unknown `source_ids` |
| **Analysis Agent** | `agents/analyst.py` (`AnalysisAgent`) | `findings`, `sources`, `research_topic` | `AnalystOutput` (`AnalysisResult`) | `analysis`, `status`, `warnings`, `errors` | Separates evidence from `interpretation_notes`; strips hallucinated `[S#]` tags |
| **Fact-Checking Agent** | `agents/fact_checker.py` (`FactCheckerAgent`) | `findings`, `sources`, `analysis`, `research_topic` | `FactCheckerOutput` (`FactCheckResult`, `ClaimVerification`) | `fact_checks`, `fact_check_failed`, `needs_additional_research`, `additional_queries`, `warnings`, `errors` | Rejects fabricated IDs; downgrades unsupported/empty-ID claims; distinguishes `verification_failed` from missing evidence |
| **Report Writer** | `agents/report_writer.py` (`ReportWriterAgent`) | `research_plan`, `findings`, `sources`, `analysis`, `fact_checks`, `fact_check_failed` | `ReportWriterOutput` (`FinalReport`) | `final_report`, `status`, `warnings`, `errors` | Strips unverified `[S#]` tags; builds `## References` strictly from real `sources`; cross-references repeated bullets |

---

## 2. Detailed Agent Specifications

### 1. Research Planner Agent (`agents/planner.py` — `ResearchPlannerAgent`)
- **Purpose & Responsibilities:** Decomposes a user prompt into non-overlapping `SubtopicPlan` items and targeted search queries scaled by depth (`Basic`: 1 query/subtopic, `Standard`: 2, `Detailed`: 3).
- **Inputs / Outputs:** `run(research_topic, user_requirements, research_depth, max_subtopics, objective_hint)` returns `PlannerOutput`.
- **Schemas Used:** `LLMResearchPlan`, `ResearchPlan`, `SubtopicPlan`.
- **Validation & Safety:** Rejects blank/short topics (`< 3` non-whitespace chars), enforces `1 <= max_subtopics <= 7`, deduplicates case-insensitive subtopic titles and queries via `_normalize_subtopics()`, frames broad scope in `_build_mock_plan()` when `<= 3` words and no requirements are supplied, and falls back safely on LLM errors.

### 2. Coordinator Agent (`agents/coordinator.py` — `CoordinatorAgent`)
- **Purpose & Responsibilities:** Converts `ResearchPlan` subtopics into tracked `ResearchTask` objects (`T1..Tn` with `pending`, `running`, `completed`, `failed` statuses), executes tasks sequentially through `ResearchAgent`, retries failed empty-source tasks up to `max_retries`, and consolidates URLs and citations globally.
- **Inputs / Outputs:** `execute_plan(plan, existing_sources)` returns `CoordinatorResult`; `run_on_state(state)` calls `execute_plan` and `build_state_update()`.
- **Schemas Used:** `ResearchTask`, `CoordinatorResult`, `ResearchOutput`, `ResearchFinding`, `SourceMetadata`.
- **State Fields Read / Updated:** Reads `research_plan`, `subtopics`, `research_topic`, `sources`; updates `research_outputs`, `sources`, `findings`, `status` (`"researching"` or `"failed"`), `current_stage` (`"coordinator_research"`), `stage_history`, `errors`, `warnings`.
- **Validation & Safety:** `_consolidate_outputs()` deduplicates URLs against `existing_sources` and across subtopics, remaps per-task `source_ids` to canonical `S1..Sn` IDs, and merges identical intra-subtopic finding summaries while keeping distinct summaries/perspectives intact. Sets `status="failed"` only when errors occur and zero usable sources exist.

### 3. Research Agent (`agents/researcher.py` — `ResearchAgent`)
- **Purpose & Responsibilities:** Executes search queries for a single subtopic via `SearchProvider`, collects normalized `SourceMetadata`, and prompts the LLM (`build_researcher_messages`) to synthesize source-grounded findings and evidence gaps.
- **Inputs / Outputs:** `run(subtopic, queries, max_results_per_query, start_source_index)` returns `ResearchOutput`.
- **Schemas Used:** `LLMResearchFindings`, `ResearchFinding`, `ResearchOutput`, `SourceMetadata`.
- **Validation & Safety:** Treats retrieved webpage text inside `<retrieved_sources>` strictly as untrusted data (`prompts/researcher_prompt.py`), skips search queries gracefully on `SearchError` while preserving partial results, and discards any finding whose `source_ids` do not exist in `collected_sources`.

### 4. Analysis Agent (`agents/analyst.py` — `AnalysisAgent`)
- **Purpose & Responsibilities:** Synthesizes collected findings and sources into `themes`, `agreements`, `disagreements`, `key_insights`, `research_gaps`, and separate `interpretation_notes`.
- **Inputs / Outputs:** `run(findings, sources, research_topic)` returns `AnalystOutput`; `run_on_state(state)` updates `ResearchState`.
- **Schemas Used:** `AnalystOutput`, `AnalysisResult`.
- **State Fields Read / Updated:** Reads `findings`, `sources`, `research_topic`; writes `analysis`, `status="analyzing"`, `current_stage="analyst"`, `stage_history`, `warnings`, `errors`.
- **Validation & Safety:** Skips LLM calls cleanly when `findings` is empty, removes findings referencing unknown `source_ids` (`_filter_valid_findings`), strips hallucinated `[S#]` tags from all `AnalysisResult` text lists (`_validate_citations`), and wraps source/finding context in `<collected_evidence>`.

### 5. Fact-Checking Agent (`agents/fact_checker.py` — `FactCheckerAgent`)
- **Purpose & Responsibilities:** Audits claims from findings and analysis against retrieved source snippets (`<source_evidence>` vs `<claims_to_verify>`), assigns `EvidenceStatus` verdicts (`Supported by sources`, `Partially supported`, `Conflicting evidence`, `Unsupported`, `Requires additional research`), flags weak/undated sources, and emits `followup_queries` when evidence is insufficient.
- **Inputs / Outputs:** `run(findings, sources, analysis, research_topic)` returns `FactCheckerOutput`; `run_on_state(state)` updates `ResearchState`.
- **Schemas Used:** `FactCheckerOutput`, `FactCheckResult`, `ClaimVerification`, `EvidenceStatus`.
- **State Fields Read / Updated:** Reads `findings`, `sources`, `analysis`, `research_topic`; writes `fact_checks`, `fact_check_failed`, `needs_additional_research`, `additional_queries`, `status="fact_checking"`, `current_stage="fact_checker"`, `stage_history`, `warnings`, `errors`.
- **Validation & Safety:** `_enforce_evidence_rules()` strips unknown `supporting_source_ids`, downgrades `Supported by sources`, `Partially supported`, and `Conflicting evidence` claims lacking valid IDs to `Unsupported`, and sets `insufficient_evidence=True` when claims require more research or no claims remain valid. On LLM exceptions, `_verify_claims()` returns `verification_failed=True`, `insufficient_evidence=False`, and `followup_queries=[]` so `route_after_fact_check` does not loop into unnecessary searches. In Mock Mode, `_build_mock_fact_check()` distinguishes soft caveat cues (`_CAVEAT_CUES`) from explicit cross-source contradictions (`_CONTRADICTION_CUES`) and audits `analysis.disagreements`.

### 6. Report Writer Agent (`agents/report_writer.py` — `ReportWriterAgent`)
- **Purpose & Responsibilities:** Synthesizes `ResearchPlan`, findings, `AnalysisResult`, and `FactCheckResult` into a structured Markdown report (`FinalReport`) containing Title, Executive Summary, Introduction, Research Objectives, subtopic sections, Key Findings, Comparison of Viewpoints & Evidence Verification, Limitations, Conclusion, and References.
- **Inputs / Outputs:** `run(...)` returns `ReportWriterOutput`; `run_on_state(state)` updates `ResearchState`.
- **Schemas Used:** `ReportWriterOutput`, `FinalReport`.
- **State Fields Read / Updated:** Reads `research_topic`, `user_requirements`, `research_plan`, `findings`, `sources`, `analysis`, `fact_checks`, `fact_check_failed`; writes `final_report`, `status="completed"`, `current_stage="report_writer"`, `stage_history`, `warnings`, `errors`.
- **Validation & Safety:** `_validate_and_finalize_report()` removes invalid `[S#]` tags from title, summary, body, limitations, and `cited_source_ids`, rebuilds `## References` strictly from verified `SourceMetadata` URLs, cross-references duplicate finding bullets across subtopics instead of repeating text verbatim, and explicitly reports unverified-claim limitations when `fact_check_failed=True`.
