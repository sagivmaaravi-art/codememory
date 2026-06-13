# CodeMemory

**You're about to change a file you didn't write.**

You don't know why it's built the way it is. Maybe there's a reason the cache is in-process instead of Redis. Maybe that ugly double-retry in the auth path is load-bearing. The reasoning existed once — in a commit body, a PR thread, someone's head — and now you have two options: spend an hour spelunking through git history, or change it and find out the hard way.

CodeMemory is the third option. It reads your git history once, extracts the *why* behind the code, links each decision to the files it shaped, and then keeps a running sense of whether that reasoning still holds. Ask it in plain English:

```bash
codememory query "Why is the cache in-process instead of Redis — and is that still valid?"
```

```
[time filter: Q3 2025]
╭─ [tradeoff] refactor: replace Redis cache with in-process LRU ─────────────╮
│ Decided to drop Redis instead of tuning it — deployment simplicity        │
│ outweighed multi-node consistency.                                         │
│ alternatives: tuning it          tradeoffs: per-process cache only.        │
│ code: app/cache.py                                                         │
│ staleness 0.28 → likely still valid                                        │
╰──── 2025-09-14 · 3f9c21aa · Dev One · heuristic · confidence 0.84 (0.90) ──╯
```

Or let it warn you *before* you break something:

```bash
codememory check        # what reasoning does my staged change step on?
```

Local-first. Zero config. No accounts, no server, no API key required. One `pip install`, one `init`, and your codebase can finally answer "why."

---

## The two moments this is built for

**Joining or exploring an unfamiliar codebase.** You need the decisions, the hotspots, and the at-risk areas — not a file listing. `codememory onboard` writes you a project bible. `codememory query` answers the questions you'd otherwise have to interrupt a senior dev to ask.

**Changing code you don't fully understand.** Right before a commit or in CI, `codememory check` tells you which recorded decisions live in your change's blast radius and whether any of them are shaky — so you confirm the original tradeoff still holds instead of silently violating it.

GraphRAG tools over code answer "what calls what." CodeMemory adds the two axes they're missing: **rationale** (why the code is the way it is) and **time** (whether that reasoning has aged out).

---

## Quickstart

```bash
pip install -e .            # or: pip install codememory
cd your-repo

codememory init             # parse code + mine history + extract decisions
codememory query "Why do we use SQLite instead of Postgres?"
codememory status           # staleness report: what's rotting, what's hot
codememory check            # warn if a staged change touches active decisions
codememory onboard          # writes PROJECT_BIBLE.md for a newcomer
codememory serve            # browse the knowledge base in your browser
```

Python API:

```python
from codememory import CodeMemory

cm, stats = CodeMemory.init("path/to/repo")        # or CodeMemory.open(...)
print(f"extraction coverage: {stats.extraction_rate:.0%}")
res = cm.query("What was decided about caching in Q3 2025 and is it still valid?")
print(res.to_text())        # res.to_dict() for machines
```

Queries understand temporal hints (`Q3 2025`, `March 2024`, `in 2025`, `last month`) and validity intent (`…still valid?`) — verdicts are computed **fresh at query time** against current churn.

---

## Commands

| Command | What it does |
|---|---|
| `init` | Build the index. Reports extraction coverage so you know how much of your history actually carried recoverable rationale. |
| `query <question>` | Ask in natural language. Understands time filters and validity intent. Explains itself when nothing matches. |
| `status` | Per-file staleness, churn, age, decision count, and verdict. Flags graph drift and whether thresholds are calibrated. |
| `check` | Push-mode guard: surfaces the decisions a change touches and warns on high-risk ones. Diff-aware (`--ref`), file-aware (`--file`), CI-aware (`--strict`). |
| `gaps` | Honesty surface: commits that *look* like they carry rationale but the extractor missed. Your coverage holes. |
| `annotate` | Record a decision by hand — for reasoning that never reached a commit message. |
| `onboard` | Generate `PROJECT_BIBLE.md`: decision timeline, hotspots, knowledge-at-risk, and a knowledge map centered on the most decision-heavy code. |
| `serve` | Read-only web UI of the whole knowledge base. `--export kb.html` writes a self-contained file you can commit and publish on GitHub Pages. |
| `calibrate` | Tune verdict thresholds to *your* codebase by judging a sample of decisions, replacing the arbitrary defaults with feedback-grounded ones. |
| `decisions` | The captured decision log, newest first, with effective confidence. |
| `update` | Fold new commits in incrementally (`--full` forces a complete reindex). |
| `watch` | Live: edits resurrect files, commits fold in automatically. |

---

## Push mode: your codebase asks *you*

The most valuable version of this tool isn't the one you interrogate — it's the one that warns you without being asked. Drop the included pre-commit hook in, or wire up the GitHub Action, and every change gets checked against the decision graph:

```bash
# local pre-commit guard
cp examples/pre-commit-hook.sh .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit

# or in CI — see examples/codememory-guard.yml
# comments on every PR that touches recorded reasoning
```

```
1 decision(s) are touched by this change:
╭─ [workaround] Double-retry on token refresh ─────────────────────────────────╮
│ SDK 1.x loses the race under concurrent refresh; retry twice until SDK 2.0.  │
│ file: app/auth.py   staleness: 0.71   risk: high                             │
╰──────────── 2026-01-10 · confirm this still holds before merging ────────────╯
⚠ High-risk reasoning is in the blast radius — review before merging.
```

---

## How it works

Three coordinated stores in `<repo>/.codememory/` (all SQLite, all local):

| Layer | Store | What it holds |
|---|---|---|
| Vector | `vectors.db` | embeddings of code entities **and** decisions |
| Graph | `graph.db` | typed edges: `CONTAINS`, `CALLS`, `IMPORTS`, `TOUCHES`, `JUSTIFIES`, `EXTRACTED_FROM`, `SUPERSEDES` |
| Temporal | `history.db` | commits, per-file churn, decisions, index metadata |

**Pipeline:** parse code (Python via `ast`; other languages via fallback or the tree-sitter extra) → single-pass `git log` ingest → **rationale extraction** (offline heuristics for "because / instead of / tradeoff / workaround / revert / switched from X to Y"; optional LLM extractor via Ollama or the Anthropic API) → knowledge graph → embeddings → staleness pass.

**Decay model** (spec defaults):

```
code:      staleness = min(1, 0.4·age/365 + 0.6·churn)
decision:  1.0 if superseded, else 0.3·age + 0.5·post-decision drift (+0.2 if workaround)
churn:     recency-weighted commit activity, 90-day half-life, saturating
```

Editing a file **resurrects** it — `last_validated` resets, staleness drops to 0. A `Revert "..."` commit **supersedes** the decision it undoes.

**Confidence decay.** A regex match on a terse 2020 commit is less trustworthy today than a fresh LLM extraction or a human-validated annotation. CodeMemory shows *effective* confidence — the original extraction quality decayed by age, with manual and validated decisions exempt. The query panel shows both (`confidence 0.84 (0.90)`) when they differ.

---

## Trusting the numbers

Three honesty mechanisms keep the tool from overstating what it knows:

**Coverage is visible.** Most commits in a real repo carry no explicit rationale — `init` and `gaps` tell you exactly what fraction did, so you never mistake a sparse decision log for a complete one. When coverage is low, the tool points you at `gaps`, the LLM extractor, or manual `annotate`.

**Verdicts are calibratable.** The default thresholds (`fresh_below`, `stale_above`) are reasonable guesses, and the tool *says so* — every uncalibrated verdict is labeled. Run `codememory calibrate`, judge a handful of decisions, and the thresholds re-fit to your codebase's actual aging behavior. Decisions you validate during calibration are locked as ground truth.

**Graph drift is tracked.** Incremental updates are node-level, so edges into renamed symbols can be lost over time. Rather than letting that accrue silently, `status` reports graph drift and recommends a full reindex when it crosses a threshold — and a full reindex is forced automatically after `full_reindex_every` commits regardless.

---

## Configuration

`codememory init` writes `.codememory/config.yaml`. Notable knobs: decay weights and horizons, churn half-life, verdict thresholds, ignore globs, `full_reindex_ratio` (incremental→full fallback, default 0.25), `full_reindex_every` (correctness floor, default 100 commits), `confidence_half_life_days`, and:

```yaml
llm:
  provider: ollama        # none | ollama | anthropic
  model: llama3.2
github:
  enabled: true           # enrich commits with merged PR bodies
  token_env: GITHUB_TOKEN
```

With `provider: none` (default) extraction is fully offline and deterministic. The LLM path falls back to heuristics on any failure.

---

## Optional extras

```bash
pip install "codememory[embeddings]"   # sentence-transformers (default: zero-dep hashing embedder)
pip install "codememory[treesitter]"   # JS/TS/Go/Rust/Java entity parsing
pip install "codememory[chroma]"       # ChromaDB vector backend (experimental)
```

---

## Honest limitations & roadmap

- **Heuristic extraction is precision-biased.** Commits with no decision language yield no decision — on a typical repo, expect a minority of commits to produce one. `gaps` shows you what was missed; the LLM extractor and `annotate` close the gap.
- **Incremental updates are node-level.** Inbound edges survive when symbol ids do; renamed symbols drop stale inbound `CALLS` until the caller's file is next reparsed. Graph drift is tracked and surfaced in `status`, with an automatic full-reindex floor.
- **Call resolution is name-based** (≤3 candidate targets), not type-aware. LSP-grade resolution is on the roadmap.
- Deep multi-language parsing requires the tree-sitter extra; otherwise non-Python files index at file granularity.
- PR enrichment covers GitHub `origin` remotes only, opt-in.
- `serve` is a read-only single-user view; multi-user write/annotation through the web UI is roadmap, not MVP.

## License

MIT
