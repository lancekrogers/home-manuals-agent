from langchain_core.documents import Document

from evals.target import run_qa
from hma.qa.graph import build_graph
from hma.qa.nodes import AnswerOut
from tests.fakes import PASS, Scripted, registry


class FakeIndex:
    def search(self, device_id, query, k=4):
        return [
            Document(
                page_content="Use 2.4GHz",
                metadata={"page_number": 6, "origin": "m.pdf#p6", "source_id": "s"},
            )
        ]


class FakeLLM:
    def invoke(self, messages):
        return AnswerOut(answer="Use 2.4GHz", cited_excerpts=[1])


def test_target_output_matches_contract():
    graph = build_graph(
        FakeIndex(),
        FakeLLM(),
        registry(),
        grader_llm=Scripted(PASS),
        rewrite_llm=Scripted("q"),
    )
    out = run_qa({"question": "Wi-Fi?", "device_id": "light-a"}, graph=graph)
    assert set(out) == {
        "answer",
        "device_id",
        "outcome",
        "citations",
        "documents",
        "diagram_image_path",
        "candidates",
        "node_updates",
    }
    assert out["documents"] == ["Use 2.4GHz"] and out["outcome"] == "answered"
    assert [u["node"] for u in out["node_updates"]] == [
        "resolve_device",
        "retrieve",
        "grade",
        "answer",
    ]
    assert out["node_updates"][1]["documents"] == ["m.pdf#p6"]


def test_each_call_starts_fresh():
    graph = build_graph(
        FakeIndex(),
        FakeLLM(),
        registry(),
        grader_llm=Scripted(PASS),
        rewrite_llm=Scripted("q"),
    )
    first = run_qa({"question": "a", "device_id": "light-a"}, graph=graph)
    second = run_qa({"question": "b", "device_id": "light-a"}, graph=graph)
    assert first["documents"] == second["documents"] == ["Use 2.4GHz"]
    assert len(second["node_updates"]) == len(first["node_updates"]) == 4


def test_clarify_interrupt_becomes_a_visible_question():
    from langgraph.checkpoint.memory import InMemorySaver

    graph = build_graph(
        FakeIndex(),
        FakeLLM(),
        registry(),
        grader_llm=Scripted(PASS),
        rewrite_llm=Scripted("q"),
        checkpointer=InMemorySaver(),
    )
    out = run_qa({"question": "the light won't connect"}, graph=graph)
    assert out["outcome"] == "clarify" and sorted(out["candidates"]) == [
        "lamp-b",
        "light-a",
    ]
    assert out["answer"].startswith("Which device do you mean?")
    assert "Govee ceiling light" in out["answer"] and "Table lamp" in out["answer"]


def test_follow_up_row_runs_with_its_earlier_turns():
    graph = build_graph(
        FakeIndex(),
        FakeLLM(),
        registry(),
        grader_llm=Scripted(PASS),
        rewrite_llm=Scripted("q"),
    )
    earlier = {
        "question": "Govee ceiling light won't join Wi-Fi?",
        "device_id": "light-a",
        "outcome": "answered",
        "answer": "Use 2.4GHz.",
    }
    alone = run_qa({"question": "What next?"}, graph=graph)
    after = run_qa({"question": "What next?", "history": [earlier]}, graph=graph)
    assert alone["outcome"] == "not_in_home"
    assert after["outcome"] == "answered" and after["device_id"] == "light-a"
