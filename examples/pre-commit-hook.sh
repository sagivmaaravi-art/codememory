#!/usr/bin/env bash
#
# CodeMemory pre-commit hook (push-mode, local edition).
#
# Install:
#   cp examples/pre-commit-hook.sh .git/hooks/pre-commit
#   chmod +x .git/hooks/pre-commit
#
# On every commit it checks the staged change against the recorded decision
# graph and prints a warning when you're about to step on shaky reasoning.
# It is advisory by default — set CODEMEMORY_STRICT=1 to block the commit
# when a high-risk decision is impacted.

set -euo pipefail

# Skip silently if the index hasn't been built yet.
if [ ! -d ".codememory" ]; then
  exit 0
fi

if ! command -v codememory >/dev/null 2>&1; then
  exit 0
fi

if [ "${CODEMEMORY_STRICT:-0}" = "1" ]; then
  codememory check --ref HEAD --strict
else
  codememory check --ref HEAD || true
fi
