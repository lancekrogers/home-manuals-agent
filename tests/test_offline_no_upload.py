"""Offline mode (D006) must not send anything to LangSmith.

Regression for 2026-12-01: evaluate(upload_runs=False) still let LangChain post
the graph's runs to /runs/multipart. The endpoint here is a dead local port, so
any attempt shows up as a logged connection failure instead of leaving the
machine.
"""

from functools import partial

import pytest
from langchain_core.documents import Document

import evals.run as runner
from evals import target
from hma.qa.graph import build_graph
from hma.qa.nodes import AnswerOut
from tests.fakes import PASS, Scripted, registry


class FakeIndex:
    def search(self, device_id, query, k=4):
        meta = {"page_number": 6, "origin": "m.pdf#p6", "source_id": "s"}
        return [Document(page_content="Use 2.4GHz", metadata=meta)]


class FakeLLM:
    def invoke(self, messages):
        return AnswerOut(answer="Use 2.4GHz", cited_excerpts=[1])


ROWS = [
    {
        "inputs": {"question": "Wi-Fi?", "device_id": "light-a"},
        "outputs": {"answer": "2.4GHz", "must_include": ["2.4"]},
        "metadata": {"category": "troubleshooting", "split": "thin"},
    }
]


def _evaluate_offline(offline: bool):
    from langchain_core.tracers.langchain import wait_for_all_tracers
    from langsmith import evaluate

    graph = build_graph(
        FakeIndex(),
        FakeLLM(),
        registry(),
        grader_llm=Scripted(PASS),
        rewrite_llm=Scripted("q"),
    )
    target._offline = lambda: offline
    results = evaluate(
        partial(target.run_qa, graph=graph),
        data=runner._examples(ROWS),
        evaluators=[runner.must_include],
        upload_runs=False,
        disable_evaluator_tracing=True,
        client=runner.offline_client(),
    )
    rows = list(results)
    wait_for_all_tracers()  # flush background uploads before checking
    return rows


@pytest.fixture
def sent(monkeypatch):
    """Record every HTTP request LangSmith's clients try to send."""
    import requests

    urls = []

    def record(self, request, **kwargs):
        urls.append(request.url)
        raise requests.ConnectionError("blocked in test")

    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGSMITH_API_KEY", "offline")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(requests.Session, "send", record)
    monkeypatch.setattr(target, "_offline", target._offline)
    return urls


def test_offline_evaluate_sends_nothing(sent):
    rows = _evaluate_offline(offline=True)
    assert rows[0]["evaluation_results"]["results"][0].score == 1
    assert [u for u in sent if "/runs" in u] == []
