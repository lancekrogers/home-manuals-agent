"""`hma chat`: several questions on one durable thread, driven by scripted input."""

import json
from contextlib import contextmanager

import pytest

from hma.cli import chat_session, main
from hma.qa.graph import build_graph
from hma.threads import open_checkpointer, thread_id
from tests.fakes import PASS, FakeIndex, Scripted, answer, doc, registry


def reader(*lines):
    """input() for a script: each line in turn, then the end of input."""
    pending = iter(lines)

    def read(prompt=""):
        try:
            return next(pending)
        except StopIteration:
            raise EOFError from None

    return read


@contextmanager
def session(tmp_path, *lines, answers=("Use 2.4GHz.",)):
    """One run of the chat against tmp_path's checkpoint file: a new process,
    as far as the graph can tell. Yields (run, index, turns logged)."""
    index = FakeIndex({"light-a": [doc(6, "Use 2.4GHz")], "roam-2": [doc(1)]})
    logged = []
    read = reader(*lines)

    with open_checkpointer(tmp_path / "threads.sqlite") as saver:
        graph = build_graph(
            index,
            Scripted(*[answer(a) for a in answers]),
            registry(),
            grader_llm=Scripted(PASS),
            rewrite_llm=Scripted("q"),
            checkpointer=saver,
        )

        def run():
            return chat_session(
                graph,
                thread=lambda new=False: thread_id(tmp_path / "sessions.json", new=new),
                names={d.id: d.name for d in registry()},
                read=read,
                log=logged.append,
            )

        yield run, index, logged


def test_three_turns_then_a_restart_continue_one_conversation(tmp_path, capsys):
    with session(
        tmp_path,
        "Govee ceiling light won't join Wi-Fi?",
        "That didn't work. What next?",
        answers=("Use 2.4GHz.", "Move it closer to the router."),
    ) as (run, index, logged):
        assert run() == 0
    first = capsys.readouterr().out
    assert "Use 2.4GHz." in first and "Move it closer to the router." in first
    assert "source: m.pdf#p6 (page 6)" in first
    assert "Continuing" not in first
    assert [device for device, _ in index.calls] == ["light-a", "light-a"]
    assert (
        logged[1]["history"][0]["question"] == "Govee ceiling light won't join Wi-Fi?"
    )

    with session(tmp_path, "And how do I reset it?", "/quit", "never read") as (
        run,
        index,
        logged,
    ):
        assert run() == 0
    second = capsys.readouterr().out
    assert (
        "Continuing: 2 earlier questions, the last about the Govee ceiling light"
        in second
    )
    device, query = index.calls[-1]
    assert device == "light-a" and "What next?" in query
    assert len(logged) == 1 and len(logged[0]["history"]) == 2


def test_clarify_reprompts_on_a_bad_choice_then_takes_a_number(tmp_path, capsys):
    with session(tmp_path, "the light won't connect", "9", "1") as (run, index, logged):
        run()
    out = capsys.readouterr().out
    assert "1. Govee ceiling light (light-a)" in out and "2. Table lamp (lamp-b)" in out
    assert "'9' is not one of the options" in out
    assert index.calls == [("light-a", "the light won't connect")]
    assert logged[0]["device_id"] == "light-a"


def test_unanswered_clarify_is_asked_again_after_a_restart(tmp_path, capsys):
    with session(tmp_path, "the light won't connect") as (run, index, logged):
        run()  # input ends at "Which device do you mean?"
        assert logged == [] and index.calls == []
    capsys.readouterr()
    with session(tmp_path, "light-a") as (run, index, logged):
        run()
    out = capsys.readouterr().out
    assert 'Still waiting on: "the light won\'t connect"' in out
    assert "Use 2.4GHz." in out and index.calls[0][0] == "light-a"
    assert logged[0]["question"] == "the light won't connect"


def test_new_starts_a_conversation_with_no_history(tmp_path, capsys):
    with session(tmp_path, "Govee ceiling light Wi-Fi?", "/new", "What next?") as (
        run,
        index,
        logged,
    ):
        run()
    assert len(index.calls) == 1  # the second question had no device to search
    assert [turn["outcome"] for turn in logged] == ["answered", "not_in_home"]
    assert logged[1]["history"] == []
    assert "Started a new conversation." in capsys.readouterr().out


def test_blank_lines_are_ignored_and_end_of_input_leaves(tmp_path):
    with session(tmp_path, "", "   ") as (run, index, logged):
        assert run() == 0 and logged == [] and index.calls == []


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "project"
    home.mkdir()
    monkeypatch.setenv("HMA_HOME", str(home))
    monkeypatch.chdir(tmp_path)  # main() moves to the project; undo it afterwards
    monkeypatch.setattr("hma.cli.chat_dir", lambda: home / "data" / "chat")
    monkeypatch.setattr("hma.cli.asks_path", lambda: home / "data" / "asks.jsonl")
    monkeypatch.setattr(
        "hma.app.device_names", lambda: {"light-a": "Govee ceiling light"}
    )

    def qa_graph(checkpointer=None, **kwargs):
        return build_graph(
            FakeIndex({"light-a": [doc(6, "Use 2.4GHz")]}),
            Scripted(answer("Use 2.4GHz.")),
            registry(),
            grader_llm=Scripted(PASS),
            rewrite_llm=Scripted("q"),
            checkpointer=checkpointer,
        )

    monkeypatch.setattr("hma.app.qa_graph", qa_graph)
    return home


def feed(monkeypatch, *lines):
    monkeypatch.setattr("builtins.input", reader(*lines))


def test_chat_command_keeps_named_sessions_apart_and_logs_turns(
    project, monkeypatch, capsys
):
    feed(monkeypatch, "Govee ceiling light Wi-Fi?")
    assert main(["chat"]) == 0
    feed(monkeypatch, "What next?")
    assert main(["chat", "--session", "garage"]) == 0  # another session: no history
    feed(monkeypatch, "What next?")
    assert main(["chat"]) == 0
    feed(monkeypatch, "What next?")
    assert main(["chat", "--new"]) == 0
    turns = [
        json.loads(line)
        for line in (project / "data" / "asks.jsonl").read_text().splitlines()
    ]
    assert [t["outcome"] for t in turns] == [
        "answered",
        "not_in_home",
        "answered",
        "not_in_home",
    ]
    assert (project / "data" / "chat" / "threads.sqlite").is_file()
    assert "Session 'garage'" in capsys.readouterr().out


def test_logged_follow_up_is_promoted_with_its_history():
    from evals.promote import draft_row

    earlier = {
        "question": "q1",
        "device_id": "light-a",
        "outcome": "answered",
        "answer": "a1",
    }
    logged = {
        "question": "What next?",
        "device_id": "light-a",
        "outcome": "answered",
        "answer": "a2",
        "citations": [],
        "history": [earlier],
    }
    assert draft_row(logged)["inputs"] == {
        "question": "What next?",
        "history": [earlier],
    }
    assert "history" not in draft_row({**logged, "history": []})["inputs"]


def test_chat_says_what_it_is_doing_while_the_models_work(tmp_path, capsys):
    from tests.fakes import FAIL

    index = FakeIndex({"light-a": [doc(6, "Use 2.4GHz")]})
    with open_checkpointer(tmp_path / "t.sqlite") as saver:
        graph = build_graph(
            index,
            Scripted(answer("Use 2.4GHz.")),
            registry(),
            grader_llm=Scripted(FAIL, PASS),
            rewrite_llm=Scripted("wifi band"),
            checkpointer=saver,
        )
        chat_session(
            graph,
            thread=lambda new=False: "t1",
            names={"light-a": "Govee ceiling light"},
            read=reader("Govee ceiling light Wi-Fi?"),
        )
    out = capsys.readouterr().out
    assert "... searching the Govee ceiling light manual" in out
    assert "... not found yet, searching again for: wifi band" in out
    assert out.index("searching again") < out.index("Use 2.4GHz.")


def test_question_cut_short_by_a_failure_is_named_on_the_next_start(tmp_path, capsys):
    """The model server died mid-question: the thread is left between nodes,
    with no interrupt to answer."""

    class Dead:
        def invoke(self, prompt):
            raise RuntimeError("answer model crashed")

    def graph_with(saver, answer_llm):
        return build_graph(
            FakeIndex({"light-a": [doc(6, "Use 2.4GHz")]}),
            answer_llm,
            registry(),
            grader_llm=Scripted(PASS),
            rewrite_llm=Scripted("q"),
            checkpointer=saver,
        )

    def chat(graph, *lines):
        return chat_session(
            graph,
            thread=lambda new=False: "t1",
            names={"light-a": "Govee ceiling light"},
            read=reader(*lines),
        )

    with open_checkpointer(tmp_path / "t.sqlite") as saver, pytest.raises(RuntimeError):
        chat(graph_with(saver, Dead()), "Govee ceiling light Wi-Fi?")
    capsys.readouterr()
    with open_checkpointer(tmp_path / "t.sqlite") as saver:
        chat(
            graph_with(saver, Scripted(answer("Use 2.4GHz."))),
            "Govee ceiling light Wi-Fi?",
        )
    out = capsys.readouterr().out
    assert 'The last question didn\'t finish: "Govee ceiling light Wi-Fi?"' in out
    assert "Use 2.4GHz." in out
