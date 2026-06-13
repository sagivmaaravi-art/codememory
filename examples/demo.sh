#!/usr/bin/env bash
# Build a tiny repo with backdated history, then interrogate its memory.
set -euo pipefail
DEMO="${1:-/tmp/codememory-demo}"
rm -rf "$DEMO" && mkdir -p "$DEMO/app" && cd "$DEMO"
git init -b main -q
G() { GIT_AUTHOR_DATE="$1" GIT_COMMITTER_DATE="$1" git -c user.email=dev@example.com -c user.name="Dev One" commit -qm "$2"; }

printf 'def connect():\n    return "sqlite"\n' > app/db.py
printf 'from app import db\n\nif __name__ == "__main__":\n    db.connect()\n' > main.py
git add . && G "2025-03-10T10:00:00 +0000" "Add storage layer

Chose SQLite over Postgres because the tool is local-first and must be zero-config. Revisit if multi-user lands."

printf 'import redis\n\ndef get_cache():\n    return redis.Redis()\n' > app/cache.py
git add . && G "2025-06-02T10:00:00 +0000" "Add Redis cache because results must be shared across processes"

printf 'from functools import lru_cache\n\n@lru_cache(maxsize=512)\ndef get_cached(key):\n    return key\n' > app/cache.py
git add . && G "2025-09-14T10:00:00 +0000" "refactor: replace Redis cache with in-process LRU

Decided to drop Redis instead of tuning it — deployment simplicity outweighed multi-node consistency.

Tradeoff: per-process cache only."

printf 'def refresh_token(tok):\n    # retry twice\n    return tok\n' > app/auth.py
git add . && G "2026-01-10T10:00:00 +0000" "Patch token refresh race

Temporary hack until SDK 2.0 lands; remove the double-retry workaround then."

codememory init
codememory query "What was the reasoning behind the cache refactor in Q3 2025 and is it still valid?"
codememory status

# Coverage honesty: which commits carried recoverable rationale, and which didn't.
codememory gaps

# Capture reasoning that never reached a commit message.
codememory annotate app/auth.py \
  --summary "Double-retry on token refresh" \
  --rationale "SDK 1.x loses the race under concurrent refresh; stopgap until SDK 2.0." \
  --kind workaround --alternative "tune the SDK"

# Push mode: stage a change and see what reasoning it steps on.
printf 'def refresh_token(tok):\n    return tok\n' > app/auth.py
git add app/auth.py
codememory check
git checkout app/auth.py

codememory onboard --role "new backend engineer"
codememory serve --export knowledge-base.html   # self-contained, commit-able
