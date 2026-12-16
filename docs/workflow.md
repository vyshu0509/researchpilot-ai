# LangGraph Workflow

ResearchPilot AI orchestrates research through a compiled LangGraph `StateGraph(ResearchState)` defined in `graph/workflow.py`, backed by deterministic routing rules in `graph/routing.py`.

---

## 1. Workflow Graph

```mermaid
flowchart TD
    START(["START"]) -->|"route_after_start: valid"| PL["planner (ResearchPlannerAgent)"]
    START -->|"route_after_start: invalid state"| ERR["error_end"]

    PL -->|"route_after_planning: usable subtopics"| RES["research (CoordinatorAgent + ResearchAgent)"]
    PL -->|"route_after_planning: failed or no subtopics"| ERR

    RES -->|"route_after_research: findings exist"| AN["analyst (AnalysisAgent)"]
    RES -->|"route_after_research: empty findings/sources (not fatal)"| RW["report_writer (ReportWriterAgent)"]
    RES -->|"route_after_research: status='failed' & empty"| ERR

    AN -->|"route_after_analysis: evidence present"| FC["fact_checker (FactCheckerAgent)"]
    AN -->|"route_after_analysis: empty evidence"| RW
    AN -->|"route_after_analysis: status='failed'"| ERR

    FC -->|"route_after_fact_check: insufficient & iter < max & queries"| ADD["additional_research (CoordinatorAgent)"]
    FC -->|"route_after_fact_check: sufficient, fact_check_failed, iter >= max, or no queries"| RW
    FC -->|"route_after_fact_check: status='failed'"| ERR

    ADD -->|"route_after_research: findings exist"| AN
    ADD -->|"route_after_research: no findings/sources"| RW
    ADD -->|"route_after_research: status='failed' & empty"| ERR

    RW -->|"route_after_report: FinalReport created"| ENDNODE(["END"])
    RW -->|"route_after_report: status='failed' or missing report"| ERR

    ERR --> ENDNODE
```

---

## 2. Stage-by-Stage Execution

1. **Initialization & Start Validation (`route_after_start`):**
   - `create_initial_state()` validates inputs via `ResearchInput` and initializes `stage_history=["initialized"]`, `research_iteration=0`, and `fact_check_failed=False`.
   - `route_after_start` checks `research_topic` length (`>= 3`), `max_subtopics >= 1`, `max_research_iterations >= 0`, and `status != "failed"`.
2. **Research Planning (`planner` node -> `route_after_planning`):**
   - Calls `ResearchPlannerAgent.run(...)`, deduplicating subtopics/queries, capping to `max_subtopics` (1–7), and scaling query count by `research_depth` (`Basic`: 1, `Standard`: 2, `Detailed`: 3).
   - Routes to `error_end` if `status == "failed"` or `_has_usable_subtopics(state)` is `False`.
3. **Coordinated Research (`research` node -> `route_after_research`):**
   - Calls `CoordinatorAgent.run_on_state(state)`. Note: `CoordinatorAgent.execute_plan()` executes subtopic tasks **sequentially** in `ResearchPlan.subtopics` order so canonical `S1..Sn` source IDs remain deterministic and per-task failures/retries (`max_retries`, 0–3) are isolated.
   - If all tasks fail with zero sources and zero existing sources, `CoordinatorAgent.build_state_update()` sets `status="failed"` -> `route_after_research` routes to `error_end`.
   - If search succeeds with empty results (`not sources and not findings`) or `not findings` without a fatal status, `route_after_research` degrades gracefully directly to `report_writer` so an honest no-evidence report is written.
4. **Analysis (`analyst` node -> `route_after_analysis`):**
   - Calls `AnalysisAgent.run_on_state(state)` to extract themes, agreements, disagreements, key insights, research gaps, and analytical interpretation notes while stripping invalid `[S#]` tags.
   - Skips directly to `report_writer` if no sources/findings exist.
5. **Fact-Checking (`fact_checker` node -> `route_after_fact_check`):**
   - Calls `FactCheckerAgent.run_on_state(state)` to audit claims against retrieved source text, strip fabricated IDs, downgrade unsupported claims, and detect weak/undated sources.
6. **Conditional Additional Research (`additional_research` node):**
   - `route_after_fact_check` triggers `additional_research` **only when all of the following hold**:
     1. `state.get("status") != "failed"`
     2. `state.get("fact_check_failed", False)` is `False`
     3. `needs_additional_research` is `True` or `fact_checks.insufficient_evidence` is `True`
     4. `research_iteration < max_research_iterations`
     5. `_extract_followup_queries(state)` yields at least one non-empty query
   - **Fact-Check Failure vs. Insufficient Evidence:** If `FactCheckerAgent`'s LLM call throws an exception, `_verify_claims()` sets `verification_failed=True` (`fact_check_failed=True`) with `insufficient_evidence=False` and `followup_queries=[]`. `route_after_fact_check` inspects `fact_check_failed` first and routes straight to `report_writer`, preventing wasted search loops caused by an LLM outage rather than missing evidence.
   - When `additional_research` runs, `additional_research_node` increments `research_iteration` (`next_iteration = current + 1`), builds a 1-subtopic `ResearchPlan` (`Follow-up Verification Round {next_iteration}`), executes `CoordinatorAgent.execute_plan(followup_plan, existing_sources=...)` so existing `S1..Sn` IDs stay stable, resets `needs_additional_research=False` and `additional_queries=[]`, and routes back through `route_after_research` -> `analyst` -> `fact_checker`.
7. **Report Generation (`report_writer` node -> `route_after_report`):**
   - Calls `ReportWriterAgent.run_on_state(state)` to assemble a citation-verified `FinalReport`, append a verified `## References` bibliography, cross-reference repeated bullets across sections, and surface `fact_check_failed` or `insufficient_evidence` limitations.
8. **Graceful Termination (`error_end` node):**
   - Sets `status="failed"`, appends `"error_end"` to `stage_history`, ensures a diagnostic entry exists in `errors`, and transitions to `END`.

---

## 3. Shared State Reducers (`graph/state.py`)

LangGraph merges partial node return dicts using field-level reducers:

| Field | Reducer / Update Rule | Purpose |
|---|---|---|
| `sources` | `_merge_sources` | Appends incoming `SourceMetadata` while deduplicating identical `url` values. |
| `findings` | `_merge_findings` | Deduplicates exact `(subtopic, summary, source_ids)` triples and skips redundant `follow-up verification...` repeats whose `(summary, source_ids)` already exist, while keeping distinct perspectives on the same source. |
| `search_queries` | `_merge_unique_strings` | Appends non-empty queries while preserving order and uniqueness. |
| `research_outputs`, `stage_history`, `errors`, `warnings` | `operator.add` | Accumulates node-level outputs, ordered stage history, and diagnostics across nodes. |
| All scalar / object fields | Replace | Updates `research_plan`, `subtopics`, `analysis`, `fact_checks`, `fact_check_failed`, `research_iteration`, `needs_additional_research`, `additional_queries`, `status`, `current_stage`, and `final_report`. |
