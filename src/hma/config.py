"""Settings and model factories.

Models are named as "provider:model" strings (for example
"ollama:qwen3.8:27b-mlx") so init_chat_model and init_embeddings pick the
integration. The provider key that must be set follows from those prefixes, so
switching between local Ollama and a hosted API is an .env change plus
`uv sync --extra <provider>`, not a code change.

Paths. The registry, the index and the page images are stored relative to the
project directory, so every entry point works from there. `project_root()` is
the checkout this package lives in, or HMA_HOME when set.

LangSmith is optional. With LANGSMITH_TRACING unset or false, nothing is sent
to LangSmith: no traces, evals keep results local (`upload_runs=False`) and
`@pytest.mark.langsmith` tests run without syncing (LANGSMITH_TEST_TRACKING=false).
Setting LANGSMITH_TRACING=true requires LANGSMITH_API_KEY and LANGSMITH_PROJECT.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

MODEL_VARS = (
    "HMA_CHAT_MODEL",
    "HMA_VISION_MODEL",
    "HMA_EMBED_MODEL",
    "HMA_JUDGE_MODEL",
)
LANGSMITH_VARS = ("LANGSMITH_API_KEY", "LANGSMITH_PROJECT")
DEFAULT_MODEL_TIMEOUT = 300.0  # seconds per model call; a cold 18 GB load fits

# Provider prefix -> environment variable holding its key. None: no key needed.
PROVIDER_KEYS: dict[str, str | None] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "ollama": None,
}


class ConfigError(RuntimeError):
    """Raised when required settings are missing or malformed."""


@dataclass(frozen=True)
class Settings:
    langsmith: bool  # True: traces and eval results go to LangSmith
    langsmith_project: str | None
    chat_model: str
    vision_model: str
    embed_model: str
    judge_model: str  # LLM-as-judge and retrieval grader; other family than chat
    data_dir: Path = Path("data")  # index/, pages/, experiments/ (gitignored)


def project_root() -> Path:
    return Path(os.environ.get("HMA_HOME") or Path(__file__).resolve().parents[2])


def model_timeout(env: Mapping[str, str] | None = None) -> float:
    """Seconds before a model call is abandoned (HMA_MODEL_TIMEOUT)."""
    raw = (os.environ if env is None else env).get("HMA_MODEL_TIMEOUT")
    if not raw:
        return DEFAULT_MODEL_TIMEOUT
    try:
        seconds = float(raw)
    except ValueError:
        seconds = 0
    if seconds <= 0:
        raise ConfigError(f'HMA_MODEL_TIMEOUT must be a number of seconds, got "{raw}"')
    return seconds


def _provider(model: str, var: str) -> str:
    provider, sep, name = model.partition(":")
    if not sep or not provider or not name:
        raise ConfigError(f'{var} must look like "provider:model", got "{model}"')
    if provider not in PROVIDER_KEYS:
        raise ConfigError(
            f'{var} uses unknown provider "{provider}"; known: {", ".join(PROVIDER_KEYS)}'
        )
    return provider


def langsmith_enabled(env: Mapping[str, str]) -> bool:
    return env.get("LANGSMITH_TRACING", "").strip().lower() == "true"


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read settings from `env`, or from the process environment plus .env."""
    if env is None:
        load_dotenv(project_root() / ".env")
        env = os.environ

    langsmith = langsmith_enabled(env)
    required = MODEL_VARS + (LANGSMITH_VARS if langsmith else ())
    missing = [var for var in required if not env.get(var)]
    if missing:
        raise ConfigError("missing: " + ", ".join(missing))

    keys = {PROVIDER_KEYS[_provider(env[var], var)] for var in MODEL_VARS}
    missing_keys = sorted(k for k in keys if k and not env.get(k))
    if missing_keys:
        raise ConfigError("missing: " + ", ".join(missing_keys))

    return Settings(
        langsmith=langsmith,
        langsmith_project=env.get("LANGSMITH_PROJECT") if langsmith else None,
        chat_model=env["HMA_CHAT_MODEL"],
        vision_model=env["HMA_VISION_MODEL"],
        embed_model=env["HMA_EMBED_MODEL"],
        judge_model=env["HMA_JUDGE_MODEL"],
        data_dir=Path(env.get("HMA_DATA_DIR") or "data"),
    )


def chat_kwargs(model: str, timeout: float | None = None) -> dict:
    """Provider-specific options for chat models.

    Ollama thinking models put <think> blocks inside the answer text unless
    reasoning is set explicitly, which would break citation parsing, so it is
    turned off. Temperature 0 keeps eval runs comparable. The client timeout
    is what stops a hung call: LangGraph's per-node timeout only cancels async
    nodes, and these graphs run synchronously.
    """
    if model.startswith("ollama:"):
        return {
            "reasoning": False,
            "temperature": 0,
            "client_kwargs": {"timeout": timeout or model_timeout()},
        }
    return {}


def embed_kwargs(model: str, timeout: float | None = None) -> dict:
    if model.startswith("ollama:"):
        return {"client_kwargs": {"timeout": timeout or model_timeout()}}
    return {}


def structured_kwargs(model: str) -> dict:
    """with_structured_output options. Ollama uses tool calling: its
    json_schema method hung on long prompts."""
    if model.startswith("ollama:"):
        return {"method": "function_calling"}
    return {}


def chat(model: str):
    """A plain chat model for a "provider:model" string."""
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, **chat_kwargs(model))


def transient_model_error(err: BaseException) -> bool:
    """Worth retrying: the server was unreachable, timed out or its runner died."""
    import httpx
    from ollama import ResponseError

    if isinstance(err, ResponseError):
        return err.status_code >= 500
    return isinstance(err, ConnectionError | TimeoutError | httpx.TransportError)


def model_server_error(err: BaseException) -> bool:
    """The model server failed, as opposed to a bug in this code. Includes
    failures a retry can't fix, such as a model that was never pulled."""
    import httpx
    from ollama import ResponseError

    return isinstance(
        err, ConnectionError | TimeoutError | httpx.HTTPError | ResponseError
    )


def model_error_message(err: BaseException) -> str:
    """One line for the user: what failed and what to run next."""
    detail = " ".join(str(err).split()) or type(err).__name__
    return (
        f"model call failed ({type(err).__name__}): {detail}. "
        "Check that Ollama is running and the models are pulled: just smoke"
    )


def structured(model: str, schema, include_raw: bool = False):
    """A chat model that returns `schema` (a pydantic class or JSON schema).

    include_raw=True returns {"parsed", "raw", "parsing_error"} so callers can
    recover when a local model answers in plain text instead of calling the
    structured-output tool (see qa.nodes.coerce_answer).
    """
    return chat(model).with_structured_output(
        schema, include_raw=include_raw, **structured_kwargs(model)
    )


def judge_model(settings: Settings | None = None):
    return chat((settings or load_settings()).judge_model)


def chat_model(settings: Settings | None = None):
    return chat((settings or load_settings()).chat_model)


def vision_model(settings: Settings | None = None):
    return chat((settings or load_settings()).vision_model)


def embeddings(settings: Settings | None = None):
    from langchain.embeddings import init_embeddings

    model = (settings or load_settings()).embed_model
    return init_embeddings(model, **embed_kwargs(model))


def _smoke() -> int:
    try:
        settings = load_settings()
    except ConfigError as err:
        print(f"config error: {err}")
        return 1
    try:
        reply = chat_model(settings).invoke("Reply with OK")
        vector = embeddings(settings).embed_query("thermostat error E3")
    except ImportError as err:
        print(
            f"provider package missing: {err}\nInstall it with: uv sync --extra <provider>"
        )
        return 1
    except Exception as err:  # noqa: BLE001 - smoke reports any provider failure (refused, unknown model, bad key)
        print(f"model call failed ({type(err).__name__}): {err}")
        models = (
            settings.chat_model,
            settings.vision_model,
            settings.embed_model,
            settings.judge_model,
        )
        if any(m.startswith("ollama:") for m in models):
            print(
                "Is Ollama running (ollama serve) and the model pulled (ollama list)?"
            )
            pulls = sorted(
                {m.partition(":")[2] for m in models if m.startswith("ollama:")}
            )
            print(
                "Pull the models with: "
                + " && ".join(f"ollama pull {m}" for m in pulls)
            )
        return 1
    print(f"chat ({settings.chat_model}): {reply.content.strip()}")
    print(f"embeddings ({settings.embed_model}): {len(vector)} dimensions")
    if settings.langsmith:
        print(f"LangSmith: on, project {settings.langsmith_project}")
    else:
        print(
            "LangSmith: off (offline mode; set LANGSMITH_TRACING=true and a key to turn on)"
        )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m hma.config")
    parser.add_argument(
        "--smoke", action="store_true", help="one chat call and one embedding"
    )
    args = parser.parse_args()
    raise SystemExit(_smoke() if args.smoke else (parser.print_help() or 0))
