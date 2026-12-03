"""A conversation kept in SQLite survives the process that started it."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Each step runs in its own Python process against the same checkpoint file.
SCRIPT = textwrap.dedent(
    """
    import json, sys
    from langgraph.types import Command
    from hma.qa.graph import build_graph
    from hma.threads import open_checkpointer
    from tests.fakes import PASS, FakeIndex, Scripted, answer, doc, registry

    db, step = sys.argv[1], sys.argv[2]
    index = FakeIndex({"light-a": [doc(6, "Use 2.4GHz")], "roam-2": [doc(1)]})
    with open_checkpointer(db) as saver:
        graph = build_graph(
            index, Scripted(answer("Use 2.4GHz")), registry(),
            grader_llm=Scripted(PASS), rewrite_llm=Scripted("q"), checkpointer=saver,
        )
        cfg = {"configurable": {"thread_id": "t1"}}
        if step == "ask-ambiguous":
            out = graph.invoke(
                {"question": "the light won't connect", "device_id": None}, cfg, version="v2"
            )
            print(json.dumps({"candidates": sorted(out.interrupts[0].value["candidates"])}))
        elif step == "pending":
            state = graph.get_state(cfg)
            print(json.dumps({"next": list(state.next), "asked": state.values["question"]}))
        elif step == "resume":
            out = graph.invoke(Command(resume="light-a"), cfg)
            print(json.dumps({"device": out["device_id"], "outcome": out["outcome"],
                              "pages": [d.metadata["page_number"] for d in out["documents"]]}))
        elif step == "follow-up":
            out = graph.invoke({"question": "What next?", "device_id": None}, cfg)
            print(json.dumps({"device": out["device_id"], "query": index.calls[-1][1],
                              "turns": len(out["history"])}))
    """
)


def run(db, step):
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(db), step],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr and "unregistered type" not in done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_clarify_interrupt_and_history_survive_new_processes(tmp_path):
    db = tmp_path / "threads.sqlite"
    assert run(db, "ask-ambiguous") == {"candidates": ["lamp-b", "light-a"]}
    assert run(db, "pending") == {
        "next": ["clarify"],
        "asked": "the light won't connect",
    }
    assert run(db, "resume") == {
        "device": "light-a",
        "outcome": "answered",
        "pages": [6],
    }
    follow = run(db, "follow-up")
    assert follow["device"] == "light-a" and follow["turns"] == 2
    assert "the light won't connect" in follow["query"]
