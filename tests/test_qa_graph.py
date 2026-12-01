"""Thin-slice question graph with a fake index and a fake answer model."""

from langchain_core.documents import Document

from hma.qa.graph import build_graph
from hma.qa.nodes import AnswerOut


def doc(page, text="t"):
    return Document(
        page_content=text,
        metadata={"page_number": page, "origin": f"m.pdf#p{page}", "source_id": "s1"},
    )


class FakeIndex:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def search(self, device_id, query, k=4):
        self.calls.append((device_id, query, k))
        return self.docs


class FakeAnswerLLM:
    def __init__(self, out):
        self.out, self.messages = out, None

    def invoke(self, messages):
        self.messages = messages
        return self.out


def run(docs, out, question="Wi-Fi?"):
    index, llm = FakeIndex(docs), FakeAnswerLLM(out)
    graph = build_graph(index, llm, {"light": "Govee ceiling light"})
    return graph.invoke({"question": question, "device_id": "light"}), index, llm


def test_retrieves_for_the_given_device_and_answers():
    result, index, _ = run(
        [doc(6, "Use 2.4GHz")], AnswerOut(answer="Use 2.4GHz", cited_pages=[6])
    )
    assert index.calls == [("light", "Wi-Fi?", 4)]
    assert result["answer"] == "Use 2.4GHz" and result["outcome"] == "answered"
    assert result["citations"] == [
        {"source_id": "s1", "origin": "m.pdf#p6", "page_number": 6}
    ]


def test_prompt_contains_device_name_and_page_labels():
    _, _, llm = run([doc(6, "Use 2.4GHz")], AnswerOut(answer="x", cited_pages=[]))
    system = llm.messages[0][1]
    assert "Govee ceiling light" in system and "[p6] Use 2.4GHz" in system


def test_citations_to_pages_that_were_not_retrieved_are_dropped():
    result, _, _ = run([doc(6)], AnswerOut(answer="x", cited_pages=[6, 99]))
    assert [c["page_number"] for c in result["citations"]] == [6]


def test_repeated_chunks_from_one_page_cite_it_once():
    result, _, _ = run(
        [doc(6), doc(6), doc(5)], AnswerOut(answer="x", cited_pages=[5, 6])
    )
    assert [c["page_number"] for c in result["citations"]] == [6, 5]
