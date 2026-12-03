"""Conversations that outlive the process: LangGraph checkpoints in SQLite.

`hma chat` keeps each session's thread in data/chat/threads.sqlite, so a
session can be picked up after the terminal is closed, including a "which
device do you mean?" that was never answered. `hma ask` stays one-shot and
keeps its thread in memory.

Every step of every turn is checkpointed with the pages it retrieved, so the
file grows with use. `hma chat --new` starts a session's thread over; deleting
the file forgets every session.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

DEFAULT_SESSION = "default"


@contextmanager
def open_checkpointer(path: Path | str):
    """A SqliteSaver on `path`, closed on exit."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    try:
        yield SqliteSaver(connection)
    finally:
        connection.close()


def thread_id(
    sessions: Path, session: str = DEFAULT_SESSION, *, new: bool = False
) -> str:
    """The thread a named session is on. `new` moves the session to a fresh
    thread: the old one stays in the checkpoint file but is no longer reachable
    by name."""
    sessions = Path(sessions)
    known = json.loads(sessions.read_text()) if sessions.is_file() else {}
    if new or session not in known:
        known[session] = str(uuid.uuid4())
        sessions.parent.mkdir(parents=True, exist_ok=True)
        sessions.write_text(json.dumps(known, indent=2) + "\n")
    return known[session]
