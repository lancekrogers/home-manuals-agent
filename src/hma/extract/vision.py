"""Page transcription with the vision model, for pages without a text layer."""

from __future__ import annotations

import base64
import re
from pathlib import Path

PROMPT = (
    "Transcribe all text on this product manual page exactly as printed, as Markdown. "
    "Keep headings, numbered steps and tables (as Markdown tables). "
    "Do not describe pictures and do not add anything that is not printed on the page. "
    "Output only the transcription."
)
_IMAGE_PLACEHOLDER = re.compile(r"^!\[[^\]]*\]\([^)]*\)\s*$", re.MULTILINE)
_FENCED = re.compile(r"\A```[A-Za-z]*[ \t]*\n(.*?)\n?```\Z", re.DOTALL)


class VisionTranscriber:
    """Callable: image path -> page text. `name` keys the on-disk cache."""

    def __init__(self, model: str, llm=None):
        self.name = model
        self._llm = llm

    def _model(self):
        if self._llm is None:
            from hma.config import chat

            self._llm = chat(self.name)
        return self._llm

    def __call__(self, image_path: Path) -> str:
        from langchain_core.messages import HumanMessage

        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        mime = (
            "image/jpeg"
            if Path(image_path).suffix.lower() in (".jpg", ".jpeg")
            else "image/png"
        )
        message = HumanMessage(
            content=[
                {"type": "text", "text": PROMPT},
                {"type": "image", "base64": b64, "mime_type": mime},
            ]
        )
        text = self._model().invoke([message]).content
        return clean_transcription(text)


def clean_transcription(text: str) -> str:
    """Drop what some models add around a transcription: a code fence wrapped
    round the whole page, and image placeholders (e.g. "![](imgs/...jpg)")."""
    fenced = _FENCED.match(text.strip())
    if fenced:
        text = fenced.group(1)
    text = _IMAGE_PLACEHOLDER.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
