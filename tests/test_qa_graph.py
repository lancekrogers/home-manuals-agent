"""Question graph paths with fakes."""

import uuid

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from hma.qa.graph import MODEL_RETRY, build_graph
from hma.qa.nodes import resolver_schema
from hma.registry import Source
from tests.fakes import FAIL, PASS, FakeIndex, Flaky, Scripted, answer, doc, registry

NO_WAIT = MODEL_RETRY._replace(initial_interval=0.0, jitter=False)


def make(
    index=None,
    answer_llm=None,
    grader=None,
    rewrite=None,
    resolver=None,
    max_retries: int = 2,
    reg=None,
):
    index = index or FakeIndex({"light-a": [doc(6, "Use 2.4GHz")], "roam-2": [doc(1)]})
    parts = {
        "index": index,
        "answer_llm": answer_llm or Scripted(answer("Use 2.4GHz")),
        "grader": grader or Scripted(PASS),
        "rewrite": rewrite or Scripted("status light meaning"),
        "resolver": resolver,
    }
    graph = build_graph(
        parts["index"],
        parts["answer_llm"],
        reg or registry(),
        grader_llm=parts["grader"],
        rewrite_llm=parts["rewrite"],
        resolver_llm=resolver,
        checkpointer=InMemorySaver(),
        max_retries=max_retries,
        retry_policy=NO_WAIT,
    )
    return graph, parts


def config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def nodes(graph, state, cfg=None):
    seen = []
    for update in graph.stream(state, cfg or config(), stream_mode="updates"):
        seen.extend(update)
    return seen


def test_named_device_is_resolved_and_answered():
    graph, parts = make()
    out = graph.invoke({"question": "Govee ceiling light Wi-Fi?"}, config())
    assert out["device_id"] == "light-a" and out["outcome"] == "answered"
    assert out["citations"][0]["page_number"] == 6
    assert parts["index"].calls == [("light-a", "Govee ceiling light Wi-Fi?")]


def test_given_device_id_skips_matching():
    graph, parts = make()
    out = graph.invoke({"question": "the light?", "device_id": "light-a"}, config())
    assert out["outcome"] == "answered" and parts["index"].calls[0][0] == "light-a"


def test_ambiguous_device_interrupts_then_resumes_with_choice():
    graph, parts = make()
    cfg = config()
    first = graph.invoke({"question": "the light won't connect"}, cfg, version="v2")
    (intr,) = first.interrupts
    assert sorted(intr.value["candidates"]) == ["lamp-b", "light-a"]
    assert parts["index"].calls == []  # nothing retrieved before the user chooses
    done = graph.invoke(Command(resume="light-a"), cfg, version="v2")
    assert done.value["device_id"] == "light-a" and done.value["outcome"] == "answered"


def test_invalid_choice_asks_again():
    graph, _ = make()
    cfg = config()
    graph.invoke({"question": "the light won't connect"}, cfg, version="v2")
    again = graph.invoke(Command(resume="toaster"), cfg, version="v2")
    (intr,) = again.interrupts
    assert "'toaster' is not one of the options" in intr.value["question"]


def test_no_device_goes_to_not_in_home_without_retrieval():
    graph, parts = make()
    seen = nodes(graph, {"question": "my thermostat shows E3"})
    assert seen == ["resolve_device", "not_in_home"]
    assert parts["index"].calls == []


def test_not_in_home_answer_lists_device_types():
    graph, _ = make()
    out = graph.invoke({"question": "my thermostat shows E3"}, config())
    assert out["outcome"] == "not_in_home" and "light" in out["answer"]


def test_llm_fallback_resolves_when_no_name_matches():
    Schema = resolver_schema(["light-a", "lamp-b", "roam-2"])
    graph, _ = make(resolver=Scripted(Schema(device_ids=["roam-2"])))
    out = graph.invoke({"question": "the portable thing is beeping"}, config())
    assert out["device_id"] == "roam-2"


def test_resolver_schema_rejects_unknown_ids():
    Schema = resolver_schema(["light-a"])
    with pytest.raises(ValueError):
        Schema(device_ids=["toaster"])


@pytest.mark.parametrize("max_retries", (1, 3))
def test_failed_grade_rewrites_up_to_max_then_refuses(max_retries):
    """The retry cap is configurable (pairing request: make retries configurable)."""
    graph, _ = make(grader=Scripted(FAIL), max_retries=max_retries)
    seen = nodes(graph, {"question": "Roam 2 battery life?"})
    assert seen.count("rewrite") == max_retries
    assert seen.count("retrieve") == max_retries + 1
    assert seen[-1] == "refuse"
    out = graph.invoke({"question": "Roam 2 battery life?"}, config())
    assert out["outcome"] == "refused" and out["citations"] == []
    assert "status light meaning" in out["answer"]


def test_grade_passes_after_one_rewrite():
    graph, parts = make(grader=Scripted(FAIL, PASS))
    seen = nodes(graph, {"question": "Roam 2 light?"})
    assert seen == [
        "resolve_device",
        "retrieve",
        "grade",
        "rewrite",
        "retrieve",
        "grade",
        "answer",
    ]
    assert parts["index"].calls[1] == ("roam-2", "status light meaning")


def test_device_without_manual_refuses_without_calling_models():
    grader = Scripted(PASS)
    graph, _ = make(grader=grader)
    seen = nodes(graph, {"question": "table lamp setup?", "device_id": "lamp-b"})
    assert seen == ["resolve_device", "retrieve", "grade", "refuse"]
    assert grader.prompts == []


def test_citations_to_pages_not_retrieved_are_dropped():
    graph, _ = make(answer_llm=Scripted(answer(cited=(1, 99))))
    out = graph.invoke({"question": "Govee ceiling light?"}, config())
    assert [c["page_number"] for c in out["citations"]] == [6]


def test_same_page_number_in_two_sources_is_cited_separately():
    docs = [doc(1, "web text", source="web"), doc(1, "photo text", source="photo")]
    index = FakeIndex({"roam-2": docs})
    answer_llm = Scripted(answer(cited=(2,)))
    graph, _ = make(index=index, answer_llm=answer_llm)
    out = graph.invoke({"question": "Roam 2 setup?"}, config())
    assert [c["source_id"] for c in out["citations"]] == ["photo"]
    system = answer_llm.prompts[0][0][1]
    assert "[1] (m.pdf#p1) web text" in system and "[2] (m.pdf#p1) photo text" in system


def diagram_doc_at(tmp_path, page=1):
    from PIL import Image

    image = tmp_path / f"p{page}.png"
    Image.new("RGB", (10, 10), "white").save(image)
    d = doc(page, "Diagram on this page: USB-C port below the Power button")
    d.metadata.update(has_diagram=True, image_path=str(image))
    return d


def test_picture_question_goes_to_diagram_node_with_image(tmp_path):
    from hma.qa.nodes import GradeOut

    index = FakeIndex({"roam-2": [doc(2, "status lights"), diagram_doc_at(tmp_path)]})
    vision = Scripted(answer("The USB-C port is below the Power button.", cited=(2,)))
    graph = build_graph(
        index,
        Scripted(answer()),
        registry(),
        grader_llm=Scripted(
            GradeOut(answers_question=True, reason="diagram", needs_diagram=True)
        ),
        rewrite_llm=Scripted("q"),
        vision_llm=vision,
        checkpointer=InMemorySaver(),
    )
    seen = nodes(graph, {"question": "Where is the USB-C port on the Roam 2?"})
    assert seen[-1] == "diagram"
    out = graph.invoke({"question": "Where is the USB-C port on the Roam 2?"}, config())
    assert out["diagram_image_path"].endswith("p1.png")
    assert [c["page_number"] for c in out["citations"]] == [1]
    human = vision.prompts[0][1]
    assert any(part.get("type") == "image" for part in human.content)


def test_picture_question_without_diagram_page_uses_text_answer():
    from hma.qa.nodes import GradeOut

    graph, _ = make(
        grader=Scripted(GradeOut(answers_question=True, reason="x", needs_diagram=True))
    )
    seen = nodes(graph, {"question": "Where is the port on the Roam 2?"})
    assert seen[-1] == "answer"


def test_diagram_falls_back_to_text_model_when_vision_returns_nothing(tmp_path):
    from hma.qa.nodes import GradeOut

    index = FakeIndex({"roam-2": [diagram_doc_at(tmp_path)]})
    text_llm = Scripted(answer("Below the Power button.", cited=(1,)))
    graph = build_graph(
        index,
        text_llm,
        registry(),
        grader_llm=Scripted(
            GradeOut(answers_question=True, reason="d", needs_diagram=True)
        ),
        rewrite_llm=Scripted("q"),
        vision_llm=Scripted(None),
        checkpointer=InMemorySaver(),
    )
    out = graph.invoke({"question": "Where is the USB-C port on the Roam 2?"}, config())
    assert out["answer"] == "Below the Power button." and out["outcome"] == "answered"
    assert out["diagram_image_path"].endswith("p1.png")


def test_plain_text_reply_is_recovered_with_bracket_citations():
    from langchain_core.messages import AIMessage

    reply = {
        "parsed": None,
        "raw": AIMessage(content="Up to 10 hours on a charge.\n\n[1]"),
    }
    graph, _ = make(answer_llm=Scripted(reply))
    out = graph.invoke({"question": "Govee ceiling light battery?"}, config())
    assert (
        out["answer"] == "Up to 10 hours on a charge." and out["outcome"] == "answered"
    )
    assert [c["page_number"] for c in out["citations"]] == [6]


def test_empty_reply_does_not_crash():
    graph, _ = make(answer_llm=Scripted({"parsed": None, "raw": None}))
    out = graph.invoke({"question": "Govee ceiling light?"}, config())
    assert out["outcome"] == "refused" and out["citations"] == []


def test_resolver_without_tool_call_goes_to_not_in_home():
    graph, parts = make(resolver=Scripted(None))
    out = graph.invoke({"question": "the robot vacuum is stuck"}, config())
    assert out["outcome"] == "not_in_home" and parts["index"].calls == []


def test_grader_without_verdict_ends_in_refusal():
    """A local judge sometimes skips its tool call, which arrives as None."""
    graph, _ = make(grader=Scripted(None))
    seen = nodes(graph, {"question": "Roam 2 battery life?"})
    assert seen.count("rewrite") == 2 and seen[-1] == "refuse"
    out = graph.invoke({"question": "Roam 2 battery life?"}, config())
    assert out["outcome"] == "refused"


def test_registered_manual_that_is_not_indexed_says_how_to_index_it():
    reg = registry()
    reg.get("roam-2").sources.append(
        Source(type="pdf", location="manuals/roam-2/roam2.pdf", added="2026-12-01")
    )
    graph, _ = make(index=FakeIndex({}), reg=reg)
    out = graph.invoke({"question": "Roam 2 battery life?"}, config())
    assert out["outcome"] == "refused"
    assert "just add-source roam-2" in out["answer"]
    assert "don't have a manual" not in out["answer"]


def test_device_without_sources_keeps_the_no_manual_message():
    graph, _ = make(index=FakeIndex({}))
    out = graph.invoke({"question": "Roam 2 battery life?"}, config())
    assert "don't have a manual for the Sonos Roam 2" in out["answer"]
    assert "add-source" not in out["answer"]


def test_unknown_given_device_id_is_not_in_home():
    graph, parts = make()
    out = graph.invoke({"question": "Wi-Fi?", "device_id": "not-a-device"}, config())
    assert out["outcome"] == "not_in_home" and parts["index"].calls == []


def test_empty_rewrite_keeps_the_previous_query():
    graph, parts = make(grader=Scripted(FAIL, PASS), rewrite=Scripted("  "))
    out = graph.invoke({"question": "Roam 2 light?"}, config())
    assert out["outcome"] == "answered"
    assert parts["index"].calls[1] == ("roam-2", "Roam 2 light?")


def test_model_server_hiccup_is_retried():
    grader = Flaky(ConnectionError("Failed to connect to Ollama"), 2, PASS)
    graph, _ = make(grader=grader)
    out = graph.invoke({"question": "Roam 2 light?"}, config())
    assert out["outcome"] == "answered" and grader.calls == 3


def test_model_server_down_mid_run_raises_after_the_retries():
    """Resolve worked (registry match); the server is gone by the grade call."""
    grader = Flaky(ConnectionError("Failed to connect to Ollama"), 99)
    graph, parts = make(grader=grader)
    with pytest.raises(ConnectionError):
        graph.invoke({"question": "Roam 2 light?"}, config())
    assert grader.calls == MODEL_RETRY.max_attempts
    assert parts["answer_llm"].prompts == []


def test_bad_output_is_not_retried():
    grader = Flaky(ValueError("schema mismatch"), 99)
    graph, _ = make(grader=grader)
    with pytest.raises(ValueError):
        graph.invoke({"question": "Roam 2 light?"}, config())
    assert grader.calls == 1


def test_llm_resolver_is_told_each_device_room():
    from hma.registry import Device, Registry

    reg = Registry(
        [
            Device(
                "lamp-b",
                "Table lamp",
                "speaker lamp",
                "IKEA",
                "S30",
                room="Main Bedroom",
            ),
            Device("roam-2", "Sonos Roam 2", "speaker", "Sonos", "S54"),
        ]
    )
    Schema = resolver_schema(["lamp-b", "roam-2"])
    resolver = Scripted(Schema(device_ids=["lamp-b"]))
    graph, _ = make(resolver=resolver, reg=reg, index=FakeIndex({"lamp-b": [doc(1)]}))
    out = graph.invoke({"question": "the thing by the bed is buzzing"}, config())
    assert out["device_id"] == "lamp-b"
    system = resolver.prompts[0][0][1]
    assert "lamp-b: Table lamp (speaker lamp), room: Main Bedroom" in system
    assert "roam-2: Sonos Roam 2 (speaker), room: not recorded" in system
