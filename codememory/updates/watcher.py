"""Live index maintenance via filesystem events (watchdog).

Two signals, one debounce window (default 1.5 s):
  * source-file events  -> ``DeltaProcessor.process_working_tree`` —
    resurrect + re-embed edited files (no git history yet)
  * ``.git/HEAD`` / ``.git/refs/**`` events -> a commit landed ->
    ``DeltaProcessor.process_commits`` — fold the new history in

Everything under ``.codememory/`` and the rest of ``.git/`` internals is
ignored so the watcher never reacts to its own writes.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from ..storage.index_manager import CodeMemory
from ..utils.config import INDEX_DIR
from .delta_processor import DeltaProcessor, UpdateStats

EventCallback = Callable[[str, UpdateStats], None]


class _DebouncedHandler(FileSystemEventHandler):
    def __init__(self, repo: Path, *, on_source: Callable[[list[str]], None],
                 on_commit: Callable[[], None], debounce_s: float = 1.5) -> None:
        self.repo = Path(repo).resolve()
        self.on_source = on_source
        self.on_commit = on_commit
        self.debounce_s = debounce_s
        self._pending: set[str] = set()
        self._git_pending = False
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    # --- event intake -------------------------------------------------------
    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        for raw in filter(None, (event.src_path, getattr(event, "dest_path", None))):
            self._classify(Path(str(raw)))

    def _classify(self, path: Path) -> None:
        try:
            rel = path.resolve().relative_to(self.repo).as_posix()
        except (ValueError, OSError):
            return
        if rel.startswith(INDEX_DIR):
            return
        if rel.startswith(".git/"):
            if rel == ".git/HEAD" or rel.startswith(".git/refs/"):
                with self._lock:
                    self._git_pending = True
                self._schedule()
            return
        with self._lock:
            self._pending.add(rel)
        self._schedule()

    # --- debounce ------------------------------------------------------------
    def _schedule(self) -> None:
        with self._lock:
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(self.debounce_s, self._flush)
            self._timer.daemon = True
            self._timer.start()

    def _flush(self) -> None:
        with self._lock:
            paths = sorted(self._pending)
            self._pending.clear()
            git = self._git_pending
            self._git_pending = False
        try:
            if git:
                self.on_commit()
            if paths:
                self.on_source(paths)
        except Exception:  # watcher must never die on a bad event
            pass


def watch(cm: CodeMemory, *, debounce_s: float = 1.5,
          on_event: EventCallback | None = None,
          stop: threading.Event | None = None) -> None:
    """Blocking watch loop. Ctrl-C (or setting ``stop``) exits cleanly."""
    dp = DeltaProcessor(cm)

    def _commit() -> None:
        stats = dp.process_commits()
        if on_event:
            on_event("commit", stats)

    def _source(paths: list[str]) -> None:
        stats = dp.process_working_tree(paths)
        if on_event and stats.reindexed_files:
            on_event("source", stats)

    handler = _DebouncedHandler(cm.repo, on_source=_source, on_commit=_commit,
                                debounce_s=debounce_s)
    observer = Observer()
    observer.schedule(handler, str(cm.repo), recursive=True)
    observer.start()
    try:
        while not (stop and stop.is_set()):
            time.sleep(0.4)
    except KeyboardInterrupt:
        pass
    finally:
        observer.stop()
        observer.join(timeout=5)
