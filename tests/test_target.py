from langchain_core.documents import Document

from evals.target import run_qa
from hma.qa.graph import build_graph
from hma.qa.nodes import AnswerOut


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
        return AnswerOut(answer="Use 2.4GHz", cited_pages=[6])


def test_target_output_matches_contract():
    graph = build_graph(FakeIndex(), FakeLLM(), {})
    out = run_qa({"question": "Wi-Fi?", "device_id": "light"}, graph=graph)
    assert set(out) == {
        "answer",
        "device_id",
        "outcome",
        "citations",
        "documents",
        "diagram_image_path",
        "node_updates",
    }
    assert out["documents"] == ["Use 2.4GHz"] and out["outcome"] == "answered"
    assert [u["node"] for u in out["node_updates"]] == ["retrieve", "answer"]
    assert out["node_updates"][0]["documents"] == ["m.pdf#p6"]


def test_each_call_starts_fresh():
    graph = build_graph(FakeIndex(), FakeLLM(), {})
    first = run_qa({"question": "a", "device_id": "light"}, graph=graph)
    second = run_qa({"question": "b", "device_id": "light"}, graph=graph)
    assert first["documents"] == second["documents"] == ["Use 2.4GHz"]
    assert len(second["node_updates"]) == 2
