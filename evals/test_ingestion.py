"""Ingestion eval: after add_source, that device's questions answer correctly.

Real embeddings and models, temporary index and registry copy. The vision
cache under data/pages is reused so the PDF is not re-transcribed.
"""

import shutil
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import testing as t

from evals.dataset import load_rows
from evals.evaluators import must_include
from evals.target import run_qa
from hma import app
from hma.config import _chat, embeddings, structured
from hma.index import ManualIndex
from hma.ingest.graph import build_ingest_graph
from hma.qa.graph import build_graph
from hma.qa.nodes import AnswerOut, GradeOut
from hma.registry import load_registry

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "sonos-roam-2"
ROWS = [
    r
    for r in load_rows("full")
    if r["outputs"].get("device_id") == DEVICE and r["outputs"]["outcome"] == "answered"
]


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ingest")
    registry_path = tmp / "home.yaml"
    shutil.copy(ROOT / "registry" / "home.yaml", registry_path)
    s = app.settings()
    index = ManualIndex(tmp / "index", embeddings(s))
    ingest = build_ingest_graph(
        index,
        registry_path=registry_path,
        image_dir=s.data_dir / "pages",
        transcribe=app.transcriber(),
    )
    source = load_registry(registry_path, check_files=False).get(DEVICE).sources[0]
    state = {
        "device_id": DEVICE,
        "source_type": "pdf",
        "location": source.location,
        "pages": source.pages,
        "vision": source.vision,
    }
    first = ingest.invoke(state)
    second = ingest.invoke(state)
    reg = load_registry(registry_path, check_files=False)
    qa = build_graph(
        index,
        structured(s.chat_model, AnswerOut),
        reg,
        grader_llm=structured(s.judge_model, GradeOut),
        rewrite_llm=_chat(s.chat_model),
        checkpointer=InMemorySaver(),
    )
    return {"first": first, "second": second, "index": index, "qa": qa}


def test_readding_the_source_keeps_the_chunk_count(fresh):
    first, second = fresh["first"]["result"], fresh["second"]["result"]
    assert first["chunks"] > 0 and second["replaced"] == first["chunks"]
    assert fresh["index"].count() == first["chunks"]


@pytest.mark.langsmith
@pytest.mark.parametrize("row", ROWS, ids=[r["inputs"]["question"][:40] for r in ROWS])
def test_device_questions_answer_after_ingest(fresh, row):
    t.log_inputs(row["inputs"])
    t.log_reference_outputs(row["outputs"])
    out = run_qa(row["inputs"], graph=fresh["qa"])
    t.log_outputs({k: out[k] for k in ("answer", "device_id", "outcome", "citations")})
    assert out["device_id"] == DEVICE and out["outcome"] == "answered", out["answer"]
    result = must_include(out, row["outputs"])
    assert result["score"] == 1, result["comment"]
