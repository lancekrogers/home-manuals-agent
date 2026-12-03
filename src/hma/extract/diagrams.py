"""Diagram detection and description at ingest.

One vision call per page image returns DiagramOut. Pages with a diagram get
has_diagram=True and a text description (components, labels, connections),
which the index stores as its own chunk next to the page text. Results are
cached per page and model, like transcriptions.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, Field

from hma.records import PageRecord

PROMPT = (
    "Does this product manual page contain a diagram: a labelled drawing of the product, "
    "its buttons, ports or parts, a wiring or installation drawing, or a layout? "
    "Photos of a phone or app-store badges do not count. If it does, describe it so someone "
    "who cannot see it could use it: every labelled part, where each part is relative to the "
    "others (top, bottom, left, right, above, below), and any arrows or connections."
)


class DiagramOut(BaseModel):
    has_diagram: bool = Field(
        description="True only for a labelled drawing, wiring or layout diagram"
    )
    description: str = Field(
        description="Parts, labels, positions and connections; empty if no diagram"
    )


class DiagramDescriber:
    """Callable: image path -> DiagramOut. `llm` must be bound to DiagramOut."""

    def __init__(self, model: str, llm=None):
        self.name = model
        self._llm = llm

    def _model(self):
        if self._llm is None:
            from hma.config import structured

            self._llm = structured(self.name, DiagramOut)
        return self._llm

    def __call__(self, image_path: Path) -> DiagramOut:
        from langchain_core.messages import HumanMessage

        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        message = HumanMessage(
            content=[
                {"type": "text", "text": PROMPT},
                {"type": "image", "base64": b64, "mime_type": "image/png"},
            ]
        )
        return self._model().invoke([message])


def _cache_path(image_path: Path, name: str) -> Path:
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", name)
    return Path(image_path).with_name(f"{Path(image_path).stem}.diagram.{tag}.json")


def describe_diagrams(
    records: list[PageRecord], describe, *, no_verdict: list[int] | None = None
) -> list[PageRecord]:
    """Add has_diagram / diagram_description to records that have a PNG page image.

    A vision model sometimes skips its structured reply and returns None. That
    page is asked about once more. If there is still no verdict the page is
    indexed without a diagram, its number is appended to `no_verdict`, and
    nothing is cached, so the next ingest of the source asks again.
    """
    out = []
    for record in records:
        image = record.image_path
        if not image or not image.endswith(".png") or not Path(image).is_file():
            out.append(record)  # web pages keep an HTML snapshot, not an image
            continue
        cache = _cache_path(Path(image), getattr(describe, "name", "custom"))
        if cache.exists():
            found = DiagramOut(**json.loads(cache.read_text()))
        else:
            found = describe(Path(image)) or describe(Path(image))
            if found is None:
                if no_verdict is not None:
                    no_verdict.append(record.page_number)
                out.append(record)
                continue
            cache.write_text(found.model_dump_json())
        description = found.description.strip() if found.has_diagram else None
        out.append(
            replace(
                record,
                has_diagram=found.has_diagram,
                diagram_description=description or None,
            )
        )
    return out
