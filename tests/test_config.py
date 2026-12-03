import pytest

from hma.config import ConfigError, load_settings

COMPLETE = {
    "LANGSMITH_API_KEY": "ls-key",
    "LANGSMITH_TRACING": "true",
    "LANGSMITH_PROJECT": "home-manuals-agent",
    "HMA_CHAT_MODEL": "openai:gpt-4.1-mini",
    "HMA_VISION_MODEL": "openai:gpt-4.1",
    "HMA_EMBED_MODEL": "openai:text-embedding-3-small",
    "HMA_JUDGE_MODEL": "openai:gpt-judge",
    "OPENAI_API_KEY": "sk-test",
}


def without(*names):
    return {k: v for k, v in COMPLETE.items() if k not in names}


def test_missing_variables_are_all_named():
    with pytest.raises(ConfigError) as err:
        load_settings(without("LANGSMITH_API_KEY", "HMA_EMBED_MODEL"))
    assert str(err.value) == "missing: HMA_EMBED_MODEL, LANGSMITH_API_KEY"


def test_empty_value_counts_as_missing():
    with pytest.raises(ConfigError, match="missing: HMA_CHAT_MODEL"):
        load_settings({**COMPLETE, "HMA_CHAT_MODEL": ""})


def test_provider_key_required_for_models_in_use():
    with pytest.raises(ConfigError, match="missing: OPENAI_API_KEY"):
        load_settings(without("OPENAI_API_KEY"))


def test_mixed_providers_require_each_key():
    env = {
        **without("OPENAI_API_KEY"),
        "HMA_VISION_MODEL": "anthropic:claude-sonnet-5-5",
    }
    with pytest.raises(ConfigError, match="missing: ANTHROPIC_API_KEY, OPENAI_API_KEY"):
        load_settings(env)


def test_local_provider_needs_no_key():
    env = {
        **without("OPENAI_API_KEY"),
        "HMA_CHAT_MODEL": "ollama:qwen3:8b",
        "HMA_VISION_MODEL": "ollama:qwen2.5vl",
        "HMA_EMBED_MODEL": "ollama:nomic-embed-text",
        "HMA_JUDGE_MODEL": "ollama:gemma4:26b-mlx",
    }
    assert load_settings(env).chat_model == "ollama:qwen3:8b"


@pytest.mark.parametrize("bad", ["gpt-4.1-mini", "openai:", "madeup:model"])
def test_malformed_model_string_is_rejected(bad):
    with pytest.raises(ConfigError, match="HMA_CHAT_MODEL"):
        load_settings({**COMPLETE, "HMA_CHAT_MODEL": bad})


def test_complete_env_loads():
    settings = load_settings(COMPLETE)
    assert settings.langsmith is True
    assert settings.langsmith_project == "home-manuals-agent"
    assert settings.embed_model == "openai:text-embedding-3-small"


def test_ollama_chat_models_disable_thinking():
    from hma.config import chat_kwargs

    assert chat_kwargs("ollama:qwen3.8:27b-mlx", timeout=30) == {
        "reasoning": False,
        "temperature": 0,
        "client_kwargs": {"timeout": 30},
    }
    assert chat_kwargs("openai:some-model") == {}


def test_model_timeout_comes_from_the_environment():
    from hma.config import DEFAULT_MODEL_TIMEOUT, model_timeout

    assert model_timeout({}) == DEFAULT_MODEL_TIMEOUT
    assert model_timeout({"HMA_MODEL_TIMEOUT": "45"}) == 45
    with pytest.raises(ConfigError, match="HMA_MODEL_TIMEOUT"):
        model_timeout({"HMA_MODEL_TIMEOUT": "soon"})


def test_which_model_failures_are_retried_and_reported():
    import httpx
    from ollama import ResponseError

    from hma.config import (
        model_error_message,
        model_server_error,
        transient_model_error,
    )

    crashed = ResponseError("mlx runner exited unexpectedly", 500)
    not_pulled = ResponseError('model "x" not found, try pulling it first', 404)
    for err in (ConnectionError("refused"), httpx.ReadTimeout("slow"), crashed):
        assert transient_model_error(err) and model_server_error(err)
    assert model_server_error(not_pulled) and not transient_model_error(not_pulled)
    for err in (ValueError("bad"), KeyError("bug")):
        assert not model_server_error(err) and not transient_model_error(err)
    message = model_error_message(not_pulled)
    assert "not found" in message and "just smoke" in message
    assert "\n" not in message


@pytest.mark.parametrize("tracing", [None, "false", "False", ""])
def test_langsmith_off_needs_no_langsmith_variables(tracing):
    env = without("LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_TRACING")
    if tracing is not None:
        env["LANGSMITH_TRACING"] = tracing
    settings = load_settings(env)
    assert settings.langsmith is False
    assert settings.langsmith_project is None


def test_langsmith_on_requires_key_and_project():
    env = without("LANGSMITH_API_KEY", "LANGSMITH_PROJECT")
    with pytest.raises(
        ConfigError, match="missing: LANGSMITH_API_KEY, LANGSMITH_PROJECT"
    ):
        load_settings(env)


def test_ollama_structured_output_uses_tool_calling():
    from hma.config import structured_kwargs

    assert structured_kwargs("ollama:gemma4:26b-mlx") == {"method": "function_calling"}
    assert structured_kwargs("openai:some-model") == {}
