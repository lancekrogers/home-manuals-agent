"""Load .env for tests and keep @pytest.mark.langsmith offline unless LangSmith is on."""

import os

from dotenv import load_dotenv

load_dotenv()
if os.environ.get("LANGSMITH_TRACING", "").strip().lower() != "true":
    os.environ.setdefault("LANGSMITH_TEST_TRACKING", "false")
