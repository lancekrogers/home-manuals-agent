"""Fakes shared by graph tests: no models, no Chroma."""

from types import SimpleNamespace

from langchain_core.documents import Document

from hma.qa.nodes import AnswerOut, GradeOut
from hma.registry import Device, Registry


def doc(page, text="t", source="s1"):
    return Document(
        page_content=text,
        metadata={"page_number": page, "origin": f"m.pdf#p{page}", "source_id": source},
    )


def registry():
    return Registry(
        [
            Device(
                "light-a", "Govee ceiling light", "light", "Govee", "H60A1", ["light"]
            ),
            Device(
                "lamp-b", "Table lamp", "speaker lamp", "IKEA", "S30", ["light", "lamp"]
            ),
            Device("roam-2", "Sonos Roam 2", "speaker", "Sonos", "S54", ["roam 2"]),
        ]
    )


class FakeIndex:
    def __init__(self, docs_by_device=None):
        self.docs_by_device = docs_by_device or {}
        self.calls = []

    def search(self, device_id, query, k=4):
        self.calls.append((device_id, query))
        return self.docs_by_device.get(device_id, [])


class Scripted:
    """Returns scripted outputs in order and records what it was asked."""

    def __init__(self, *outputs):
        self.outputs, self.prompts = list(outputs), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return SimpleNamespace(content=out) if isinstance(out, str) else out


class Flaky:
    """Raises `error` for the first `failures` calls, then returns `output`."""

    def __init__(self, error, failures, output=None):
        self.error, self.failures, self.output, self.calls = error, failures, output, 0

    def invoke(self, prompt):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return self.output


PASS = GradeOut(answers_question=True, reason="states it")
FAIL = GradeOut(answers_question=False, reason="excerpts do not mention battery")


def answer(text="ok", cited=(1,)):
    """cited = excerpt numbers as the model sees them ([1] is the first retrieved page)."""
    return AnswerOut(answer=text, cited_excerpts=list(cited))
