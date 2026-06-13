"""CLI entry point. ``codememory --help`` for the tour."""
from __future__ import annotations

import typer

from .commands import register

app = typer.Typer(
    name="codememory",
    help=("CodeMemory — tribal knowledge for codebases: decisions, rationale, "
          "decay, and time-aware code search. Local-first."),
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
register(app)


def run() -> None:  # console-script entry point
    app()


if __name__ == "__main__":
    run()
