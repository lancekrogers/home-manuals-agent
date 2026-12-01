"""Settings and model factories.

Models are named as "provider:model" strings (for example "openai:gpt-4.1-mini")
so init_chat_model and init_embeddings pick the integration. The provider key
that must be set follows from those prefixes, which keeps the provider choice
(D003) in .env instead of in code.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv

BASE_REQUIRED = (
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_PROJECT",
    "HMA_CHAT_MODEL",
    "HMA_VISION_MODEL",
    "HMA_EMBED_MODEL",
)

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
    langsmith_project: str
    chat_model: str
    vision_model: str
    embed_model: str


def _provider(model: str, var: str) -> str:
    provider, sep, name = model.partition(":")
    if not sep or not provider or not name:
        raise ConfigError(f'{var} must look like "provider:model", got "{model}"')
    if provider not in PROVIDER_KEYS:
        raise ConfigError(
            f'{var} uses unknown provider "{provider}"; known: {", ".join(PROVIDER_KEYS)}'
        )
    return provider


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read settings from `env`, or from the process environment plus .env."""
    if env is None:
        load_dotenv()
        env = os.environ

    missing = [var for var in BASE_REQUIRED if not env.get(var)]
    if missing:
        raise ConfigError("missing: " + ", ".join(missing))

    model_vars = ("HMA_CHAT_MODEL", "HMA_VISION_MODEL", "HMA_EMBED_MODEL")
    keys = {PROVIDER_KEYS[_provider(env[var], var)] for var in model_vars}
    missing_keys = sorted(k for k in keys if k and not env.get(k))
    if missing_keys:
        raise ConfigError("missing: " + ", ".join(missing_keys))

    return Settings(
        langsmith_project=env["LANGSMITH_PROJECT"],
        chat_model=env["HMA_CHAT_MODEL"],
        vision_model=env["HMA_VISION_MODEL"],
        embed_model=env["HMA_EMBED_MODEL"],
    )


def chat_model(settings: Settings | None = None):
    from langchain.chat_models import init_chat_model

    return init_chat_model((settings or load_settings()).chat_model)


def vision_model(settings: Settings | None = None):
    from langchain.chat_models import init_chat_model

    return init_chat_model((settings or load_settings()).vision_model)


def embeddings(settings: Settings | None = None):
    from langchain.embeddings import init_embeddings

    return init_embeddings((settings or load_settings()).embed_model)


def _smoke() -> int:
    try:
        settings = load_settings()
    except ConfigError as err:
        print(f"config error: {err}")
        return 1
    reply = chat_model(settings).invoke("Reply with OK")
    print(reply.content)
    print(f"LangSmith project: {settings.langsmith_project}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m hma.config")
    parser.add_argument("--smoke", action="store_true", help="send one traced model call")
    args = parser.parse_args()
    raise SystemExit(_smoke() if args.smoke else (parser.print_help() or 0))
