# Architecture

```mermaid
graph LR
    subgraph Ingestion
        FS[repo files] --> P[core.parser<br/>ast / tree-sitter]
        GIT[git log --numstat] --> ING[core.ingester]
        ING --> RX[llm.utils<br/>rationale extraction<br/>heuristic / Ollama / Anthropic]
    end
    P --> GB[core.graph_builder]
    ING --> GB
    RX --> GB
    GB --> G[(graph.db<br/>nodes + typed edges)]
    ING --> H[(history.db<br/>commits · churn · decisions · meta)]
    P --> E[core.embeddings<br/>hashing / sentence-transformers]
    RX --> E
    E --> V[(vectors.db)]
    subgraph Query
        Q[query.engine<br/>temporal parse · validity] --> R[query.retriever<br/>vector + lexical + graph hop]
        R --> V
        R --> G
        Q --> H
        Q --> D[query.decay<br/>staleness · verdicts]
    end
    subgraph Updates
        W[updates.watcher] --> DP[updates.delta_processor]
        DP --> G
        DP --> H
        DP --> V
    end
    subgraph "Guard & share"
        CK[check / check_diff<br/>blast-radius warning] --> G
        CK --> H
        GAP[gaps<br/>coverage holes] --> H
        ANN[annotate<br/>manual decisions] --> G
        ANN --> H
        ANN --> V
        WV[onboarding.webview<br/>serve / export HTML] --> H
        WV --> G
        CAL[calibrate<br/>tune thresholds] --> CFG[(config.yaml)]
    end
    IM[storage.index_manager<br/>CodeMemory facade] --- G
    IM --- H
    IM --- V
    IM --- CK
    IM --- GAP
    IM --- ANN
    IM --- WV
    IM --- CAL
```

## Layers

**Temporal (`history.db`)** — commits + per-file recency-weighted churn (`Σ 0.5^(age/90d)`, saturating to a 0..1 rate) + decision records + index metadata. This layer makes "is it still valid?" answerable: decision drift = weighted activity on the justified files *after* the decision. It also stores graph-freshness counters (`commits_since_full`, `unresolved_nodes`) and the last full-reindex anchor.

**Graph (`graph.db`)** — `MultiDiGraph` keyed by edge kind. Code structure (`CONTAINS`/`CALLS`/`IMPORTS`/`DEPENDS_ON`), history attachment (`TOUCHES`), and the knowledge links: `JUSTIFIES` (decision → file), `EXTRACTED_FROM` (decision → commit), `SUPERSEDES` (revert decision → reverted decision).

**Vector (`vectors.db`)** — two collections, `code` and `decisions`, float32 blobs + per-collection in-memory cosine cache. The hashing embedder (signed feature hashing, token+bigram, log-tf, L2) is deterministic and dependency-free; sentence-transformers slots in via config.

## Query path

`engine.ask()` → parse time hints + validity intent → `retriever` searches both collections, adds a lexical bonus, then hops the graph (decision→files, file→decisions) so every hit arrives with context → engine rehydrates decisions from the temporal layer, computes **fresh** staleness, applies time-range boost/filter, renders. When a result is empty, `engine.diagnose()` distinguishes an empty index from an over-narrow time filter from a semantic miss and returns the next concrete move.

## Update path

Watcher debounces FS events: source edits → `process_working_tree` (reparse, re-embed, resurrect); `.git/HEAD`/refs changes → `process_commits` (new events, new decisions, supersede sweep, splice into graph, churn/staleness refresh). Two triggers fall back to a full re-ingest: a change surface above `full_reindex_ratio`, or `commits_since_full` reaching `full_reindex_every` (the correctness floor against accumulated edge loss). Incremental passes count unresolved nodes so `graph_freshness()` can report drift.

## Guard & share path

**`check` / `check_diff`** (push mode) — given changed paths (explicit, or from `git diff <ref>`), walk inbound `JUSTIFIES` edges to find the decisions in the change's blast radius, classify each by staleness, and warn on high-risk reasoning. Backs the pre-commit hook and the GitHub Action.

**`gaps`** — re-reads history and scores commits the extractor skipped with `near_miss_score` (intent verbs + body substance, minus anything already extracted), surfacing where rationale likely exists but wasn't recovered.

**`annotate`** — writes a `manual`, pre-validated `DecisionNode`, links it to files via `JUSTIFIES`, embeds it, and persists — the path for reasoning that never reached a commit.

**`calibrate`** — samples decisions across the staleness range, takes human valid/invalid judgments, fits `fresh_below`/`stale_above`, and locks judged decisions as ground truth (`validated_at`).

**`onboarding.webview`** — renders the whole knowledge base to a single self-contained HTML file (inline CSS/JS, no network) for `serve` (live) or `--export` (commit to repo / GitHub Pages).

## Trust mechanics

- **Effective confidence** (`DecisionNode.effective_confidence`) decays a heuristic/LLM extraction's displayed confidence by age toward a source-dependent floor; `manual` and `validated_at` decisions are exempt.
- **Coverage** is computed at ingest (`IngestStats.extraction_rate`) and on demand (`gaps`), so a sparse decision log is never mistaken for a complete one.
- **Calibration state** lives in `config.yaml` (`decay.calibrated`); every uncalibrated verdict is labeled as such in the CLI.

