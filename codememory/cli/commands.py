"""Typer commands for the ``codememory`` CLI."""
from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ..storage.index_manager import CodeMemory

console = Console()

PathArg = typer.Argument(
    Path("."),
    help="Repository root (positional). Defaults to the current directory.",
    metavar="[PATH]",
)


def _open(path: Path) -> CodeMemory:
    try:
        return CodeMemory.open(path)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)


def _stale_style(s: float, cm: CodeMemory) -> str:
    d = cm.cfg.decay
    return "green" if s < d.fresh_below else ("yellow" if s <= d.stale_above else "red")


def _bar(s: float) -> str:
    filled = int(round(s * 10))
    return "█" * filled + "░" * (10 - filled)


def register(app: typer.Typer) -> None:
    @app.command()
    def init(
        path: Path = PathArg,
        llm: str = typer.Option("none", help="Rationale extractor: none | ollama | anthropic."),
        model: str = typer.Option("", help="Model name for the LLM extractor."),
    ) -> None:
        """Index the repository: parse code, mine git history, extract decisions."""
        overrides = {}
        if llm != "none":
            llm_cfg = {"provider": llm}
            if model:
                llm_cfg["model"] = model
            overrides["llm"] = llm_cfg
        with console.status("[bold cyan]Indexing repository…"):
            cm, stats = CodeMemory.init(path, **overrides)
        rate_pct = round(stats.extraction_rate * 100)
        rate_style = "green" if rate_pct >= 40 else "yellow" if rate_pct >= 15 else "red"
        body = (
            f"[bold green]Index ready[/bold green] at [cyan]{cm.index_dir}[/cyan]\n"
            f"files [bold]{stats.files}[/bold] · entities [bold]{stats.nodes}[/bold] · "
            f"commits [bold]{stats.commits}[/bold] · decisions [bold]{stats.decisions}[/bold]"
            f" · {stats.duration_s}s\n"
            f"extraction coverage: [{rate_style}]{stats.decision_commits}/{stats.commits} "
            f"commits ({rate_pct}%)[/{rate_style}]")
        if rate_pct < 40 and stats.commits:
            body += ("\n[dim]Most commits carry no explicit rationale. "
                     "Run [bold]codememory gaps[/bold] to see what was missed, "
                     "or re-init with [bold]--llm ollama[/bold] for deeper extraction.[/dim]")
        console.print(Panel.fit(body, title="codememory init", border_style="green"))
        cm.close()

    @app.command()
    def query(
        text: str = typer.Argument(..., help="Natural-language question."),
        path: Path = PathArg,
        k: int = typer.Option(5, "-k", help="Max results."),
        json_out: bool = typer.Option(False, "--json", help="Machine-readable output."),
    ) -> None:
        """Ask the codebase: decisions, rationale, temporal filters, validity."""
        cm = _open(path)
        result = cm.query(text, k=k)
        if json_out:
            console.print_json(json.dumps(result.to_dict()))
            cm.close()
            return
        if result.time_range:
            console.print(f"[dim]time filter: {result.time_range.label}[/dim]")
        if not result.decisions and not result.code:
            console.print(f"[yellow]No matching knowledge found.[/yellow]")
            console.print(cm.diagnose(result))
            cm.close()
            return
        for f in result.decisions:
            d = f.decision
            style = "red" if f.superseded_by else _stale_style(f.staleness, cm)
            body = [f"[bold]{d.rationale}[/bold]"]
            if d.alternatives:
                body.append(f"[dim]alternatives:[/dim] {'; '.join(d.alternatives)}")
            if d.tradeoffs:
                body.append(f"[dim]tradeoffs:[/dim] {'; '.join(d.tradeoffs)}")
            if f.files:
                body.append(f"[dim]code:[/dim] {', '.join(f.files)}")
            verdict_line = (f"[red]superseded by:[/red] {f.superseded_by.summary}"
                            if f.superseded_by else
                            f"[{style}]{f.verdict}[/{style}]")
            cal = "" if cm.cfg.decay.calibrated else " [dim](uncalibrated)[/dim]"
            body.append(f"staleness [{style}]{f.staleness:.2f}[/{style}] → "
                        f"{verdict_line}{cal}")
            eff = d.effective_confidence(
                half_life_days=cm.cfg.decay.confidence_half_life_days)
            src = {"manual": "human", "llm": "LLM"}.get(d.extraction, "heuristic")
            conf_str = (f"confidence {eff:.2f}" if abs(eff - d.confidence) < 0.005
                        else f"confidence {eff:.2f} (extracted {d.confidence:.2f})")
            sha = f.commit.short_sha if f.commit else d.source_commit[:8]
            console.print(Panel(
                "\n".join(body),
                title=escape(f"[{d.decision_kind.value}] {d.summary}"),
                subtitle=f"{d.created_at:%Y-%m-%d} · {sha} · {d.author or 'unknown'}"
                         f" · {src} · {conf_str}",
                border_style=style))
        for c in result.code:
            style = _stale_style(c.staleness, cm)
            extra = (f" · decisions: {len(c.decisions)}" if c.decisions else "")
            console.print(
                f"  [dim]{c.kind}[/dim] [bold]{c.name}[/bold] "
                f"([cyan]{c.path}[/cyan]) staleness [{style}]{c.staleness:.2f}"
                f"[/{style}]{extra}")
        cm.close()

    @app.command()
    def status(
        path: Path = PathArg,
        top: int = typer.Option(15, help="Rows to show (0 = all)."),
    ) -> None:
        """Staleness report: what is rotting, what is hot, what carries decisions."""
        cm = _open(path)
        entries = cm.status(top=top)
        table = Table(title=f"CodeMemory status — {cm.repo.name}",
                      header_style="bold cyan")
        for col in ("file", "staleness", "", "churn", "age", "decisions", "verdict"):
            table.add_column(col)
        for e in entries:
            style = _stale_style(e.staleness, cm)
            table.add_row(
                e.path, f"[{style}]{e.staleness:.2f}[/{style}]",
                f"[{style}]{_bar(e.staleness)}[/{style}]",
                f"{e.churn_rate:.2f}", f"{e.age_days}d",
                str(e.decision_count or ""), f"[{style}]{e.verdict}[/{style}]")
        console.print(table)

        # Graph freshness (critique #4): surface incremental drift explicitly.
        fresh = cm.graph_freshness()
        if fresh.commits_since_full or fresh.unresolved_nodes:
            fstyle = "red" if fresh.recommend_reindex else "yellow" if fresh.drift > 0.1 else "green"
            note = (f"graph freshness: [{fstyle}]drift {fresh.drift:.2f}[/{fstyle}] "
                    f"({fresh.commits_since_full} commits since last full reindex, "
                    f"{fresh.unresolved_nodes} unresolved node(s))")
            if fresh.recommend_reindex:
                note += " — [bold]run `codememory update --full`[/bold]"
            console.print(note)
        if not cm.cfg.decay.calibrated:
            console.print("[dim]Verdict thresholds are at defaults and "
                          "uncalibrated. Run [bold]codememory calibrate[/bold] "
                          "to tune them to this codebase.[/dim]")
        cm.close()

    @app.command()
    def onboard(
        path: Path = PathArg,
        role: str = typer.Option("new-hire", help="Audience for the report."),
        out: Path = typer.Option(Path("PROJECT_BIBLE.md"), help="Output file."),
    ) -> None:
        """Generate the project bible for a newcomer (markdown)."""
        cm = _open(path)
        md = cm.onboard(role)
        target = out if out.is_absolute() else cm.repo / out
        target.write_text(md, encoding="utf-8")
        console.print(f"[green]Wrote[/green] [cyan]{target}[/cyan] "
                      f"({len(md.splitlines())} lines)")
        cm.close()

    @app.command()
    def update(
        path: Path = PathArg,
        full: bool = typer.Option(False, "--full", help="Force a complete reindex."),
    ) -> None:
        """Fold new commits into the index incrementally (or fully with --full)."""
        cm = _open(path)
        if full:
            with console.status("[bold cyan]Full reindex…"):
                stats = cm.ingest_full()
            console.print(
                f"[green]Full reindex[/green]: files {stats.files}, "
                f"decisions {stats.decisions}, coverage "
                f"{round(stats.extraction_rate * 100)}% · {stats.duration_s}s")
            cm.close()
            return
        stats = cm.update()
        mode = "full reindex" if stats.full_reindex else "incremental"
        console.print(
            f"[green]Updated[/green] ({mode}): commits +{stats.new_commits}, "
            f"decisions +{stats.new_decisions}, files reindexed "
            f"{stats.reindexed_files}, removed {stats.removed_files} "
            f"· {stats.duration_s}s")
        cm.close()

    @app.command()
    def watch(
        path: Path = PathArg,
        debounce: float = typer.Option(1.5, help="Seconds to coalesce events."),
    ) -> None:
        """Watch the repo: live re-index on edits, history fold-in on commits."""
        from ..updates.watcher import watch as run_watch
        cm = _open(path)
        console.print(f"[cyan]Watching[/cyan] {cm.repo} — Ctrl-C to stop.")

        def on_event(kind: str, stats) -> None:
            if kind == "commit":
                console.print(f"[green]commit[/green] → +{stats.new_commits} commits, "
                              f"+{stats.new_decisions} decisions")
            else:
                console.print(f"[yellow]edit[/yellow] → {stats.reindexed_files} "
                              f"file(s) refreshed (resurrected)")

        run_watch(cm, debounce_s=debounce, on_event=on_event)
        cm.close()

    @app.command()
    def decisions(
        path: Path = PathArg,
        limit: int = typer.Option(20, help="Max rows."),
    ) -> None:
        """List captured decisions, newest first."""
        cm = _open(path)
        hl = cm.cfg.decay.confidence_half_life_days
        table = Table(title="Decisions", header_style="bold cyan")
        for col in ("when", "kind", "summary", "staleness", "conf", "src", "commit"):
            table.add_column(col)
        for d in cm.decisions(limit):
            style = ("red" if d.superseded_by else _stale_style(d.staleness, cm))
            mark = " [red](superseded)[/red]" if d.superseded_by else ""
            src = {"manual": "human", "llm": "LLM"}.get(d.extraction, "heur")
            if d.validated_at:
                src += "✓"
            table.add_row(
                f"{d.created_at:%Y-%m-%d}", d.decision_kind.value,
                d.summary + mark,
                f"[{style}]{d.staleness:.2f}[/{style}]",
                f"{d.effective_confidence(half_life_days=hl):.2f}",
                src, d.source_commit[:8])
        console.print(table)
        cm.close()

    # --- new commands from the critique ------------------------------------
    @app.command()
    def gaps(
        path: Path = PathArg,
        limit: int = typer.Option(20, help="Max near-miss commits to show."),
    ) -> None:
        """Show coverage holes: commits that likely carry un-extracted rationale."""
        cm = _open(path)
        report = cm.gaps(limit=limit)
        pct = round(report.extraction_rate * 100)
        pstyle = "green" if pct >= 40 else "yellow" if pct >= 15 else "red"
        console.print(Panel.fit(
            f"extraction coverage: [{pstyle}]{report.decision_commits}/"
            f"{report.total_commits} commits ({pct}%)[/{pstyle}]\n"
            f"near-misses (likely-but-unextracted): [bold]{report.near_miss_total}[/bold]",
            title="codememory gaps", border_style=pstyle))
        if not report.near_misses:
            console.print("[green]No obvious gaps — extraction looks thorough "
                          "for this history.[/green]")
            cm.close()
            return
        table = Table(header_style="bold cyan")
        for col in ("likely?", "when", "commit", "subject"):
            table.add_column(col)
        for score, ev in report.near_misses:
            sstyle = "red" if score >= 0.6 else "yellow" if score >= 0.35 else "dim"
            table.add_row(
                f"[{sstyle}]{score:.2f}[/{sstyle}]",
                f"{ev.timestamp:%Y-%m-%d}", ev.short_sha,
                escape(ev.subject[:70]))
        console.print(table)
        console.print("[dim]These commits scored high on intent language but "
                      "carried no explicit rationale the offline extractor "
                      "could recover. Re-init with [bold]--llm ollama[/bold], or "
                      "capture the reasoning with [bold]codememory annotate[/bold].[/dim]")
        cm.close()

    @app.command()
    def annotate(
        files: list[str] = typer.Argument(..., help="File(s) the decision justifies."),
        summary: str = typer.Option(..., "--summary", "-s", help="One-line summary."),
        rationale: str = typer.Option(..., "--rationale", "-r", help="Why this was decided."),
        kind: str = typer.Option("choice", help="choice|tradeoff|alternative|revert|workaround|constraint."),
        alternative: list[str] = typer.Option([], "--alternative", "-a", help="Alternative considered (repeatable)."),
        tradeoff: list[str] = typer.Option([], "--tradeoff", "-t", help="Tradeoff accepted (repeatable)."),
        author: str = typer.Option("manual", help="Attribution."),
        path: Path = PathArg,
    ) -> None:
        """Attach a decision by hand — for reasoning that never reached git."""
        cm = _open(path)
        try:
            d = cm.annotate(files=files, summary=summary, rationale=rationale,
                            kind=kind, alternatives=list(alternative),
                            tradeoffs=list(tradeoff), author=author)
        except ValueError:
            console.print(f"[red]Unknown decision kind '{kind}'.[/red] Use one of: "
                          "choice, tradeoff, alternative, revert, workaround, constraint.")
            cm.close()
            raise typer.Exit(1)
        linked = ", ".join(files)
        console.print(Panel.fit(
            f"[bold green]Decision recorded[/bold green] [dim]({d.id})[/dim]\n"
            f"[{ _stale_style(0.0, cm) }]{kind}[/]: {summary}\n"
            f"[dim]linked to:[/dim] {linked}",
            title="codememory annotate", border_style="green"))
        cm.close()

    @app.command()
    def check(
        path: Path = PathArg,
        ref: str = typer.Option("HEAD", help="Diff against this git ref."),
        files: list[str] = typer.Option([], "--file", "-f", help="Check explicit file(s) instead of a diff."),
        strict: bool = typer.Option(False, help="Exit non-zero if any high-risk decision is impacted."),
    ) -> None:
        """Warn when a change touches code that carries active decisions.

        Designed as a pre-commit hook or CI step: 'what reasoning are you about
        to step on, and is any of it shaky?'
        """
        cm = _open(path)
        report = cm.check_paths(list(files)) if files else cm.check_diff(ref)
        if not report.changed:
            console.print("[dim]No changed files detected.[/dim]")
            cm.close()
            return
        if not report.impacts:
            console.print(f"[green]✓ No recorded decisions are affected[/green] "
                          f"by changes to {len(report.changed)} file(s).")
            cm.close()
            return
        risk_color = {"superseded": "red", "high": "red", "medium": "yellow", "low": "green"}
        console.print(f"[bold]{len(report.impacts)} decision(s)[/bold] are touched "
                      f"by this change:\n")
        for imp in report.impacts:
            c = risk_color.get(imp.risk, "white")
            d = imp.decision
            console.print(Panel(
                f"[bold]{d.rationale}[/bold]\n"
                f"[dim]file:[/dim] {imp.file}   "
                f"[dim]staleness:[/dim] [{c}]{d.staleness:.2f}[/{c}]   "
                f"[dim]risk:[/dim] [{c}]{imp.risk}[/{c}]",
                title=escape(f"[{d.decision_kind.value}] {d.summary}"),
                subtitle=f"{d.created_at:%Y-%m-%d} · confirm this still holds before merging",
                border_style=c))
        if report.should_warn:
            console.print("[red bold]⚠ High-risk reasoning is in the blast radius "
                          "— review before merging.[/red bold]")
        if strict and report.should_warn:
            cm.close()
            raise typer.Exit(1)
        cm.close()

    @app.command()
    def calibrate(
        path: Path = PathArg,
        samples: int = typer.Option(8, help="Decisions to review."),
    ) -> None:
        """Tune verdict thresholds to this codebase using your own judgment.

        Shows a spread of decisions, asks whether each is still valid, then
        fits fresh_below / stale_above to your answers — replacing the
        arbitrary defaults with thresholds grounded in real feedback.
        """
        cm = _open(path)
        all_decs = cm.decisions(10_000)
        if len(all_decs) < 3:
            console.print("[yellow]Need at least 3 decisions to calibrate. "
                          "Index more history or add decisions first.[/yellow]")
            cm.close()
            return
        # Sample across the staleness range so the user sees fresh + stale.
        ordered = sorted(all_decs, key=lambda d: d.staleness)
        step = max(1, len(ordered) // samples)
        chosen = ordered[::step][:samples]
        console.print(f"[cyan]Calibration:[/cyan] judge {len(chosen)} decision(s). "
                      "For each, is the reasoning [bold]still valid[/bold]?\n")
        valid_scores: list[float] = []
        invalid_scores: list[float] = []
        validated_ids: list[str] = []
        for d in chosen:
            console.print(Panel(
                f"[bold]{d.rationale}[/bold]\n"
                f"[dim]{d.decision_kind.value} · {d.created_at:%Y-%m-%d} · "
                f"staleness {d.staleness:.2f}[/dim]",
                title=escape(d.summary), border_style="cyan"))
            ans = typer.prompt("  still valid? [y/n/skip]", default="skip")
            a = ans.strip().lower()
            if a in ("y", "yes"):
                valid_scores.append(d.staleness)
                validated_ids.append(d.id)
            elif a in ("n", "no"):
                invalid_scores.append(d.staleness)
        # Fit thresholds: fresh_below = just above the highest "valid" cluster,
        # stale_above = around the lowest "invalid" staleness.
        d_cfg = cm.cfg.decay
        fresh_below = d_cfg.fresh_below
        stale_above = d_cfg.stale_above
        if valid_scores:
            fresh_below = round(min(0.6, max(0.2, sorted(valid_scores)[len(valid_scores) // 2] + 0.05)), 3)
        if invalid_scores:
            stale_above = round(max(fresh_below + 0.1, min(0.9, min(invalid_scores))), 3)
        cm.apply_calibration(fresh_below=fresh_below, stale_above=stale_above,
                             validated=validated_ids)
        console.print(Panel.fit(
            f"[green]Calibrated.[/green]\n"
            f"fresh_below: [bold]{fresh_below}[/bold]   "
            f"stale_above: [bold]{stale_above}[/bold]\n"
            f"[dim]{len(validated_ids)} decision(s) marked human-validated "
            f"(confidence locked).[/dim]",
            title="codememory calibrate", border_style="green"))
        cm.close()

    @app.command()
    def serve(
        path: Path = PathArg,
        port: int = typer.Option(7414, help="Port to listen on."),
        export: Path = typer.Option(None, "--export", help="Write a static HTML file instead of serving."),
    ) -> None:
        """Browse the knowledge base in a read-only local web UI (or export it)."""
        from ..onboarding.webview import build_html, serve_html
        cm = _open(path)
        html = build_html(cm)
        if export is not None:
            target = export if export.is_absolute() else cm.repo / export
            target.write_text(html, encoding="utf-8")
            console.print(f"[green]Wrote[/green] [cyan]{target}[/cyan] "
                          f"({len(html):,} bytes) — open it in a browser or "
                          f"commit it for GitHub Pages.")
            cm.close()
            return
        console.print(f"[cyan]Serving[/cyan] {cm.repo.name} knowledge base at "
                      f"[bold]http://localhost:{port}[/bold] — Ctrl-C to stop.")
        try:
            serve_html(html, port)
        except KeyboardInterrupt:
            pass
        cm.close()
