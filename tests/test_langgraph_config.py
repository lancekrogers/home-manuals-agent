"""langgraph.json must point at importable graphs or graph factories, or Studio fails to load."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = json.loads((ROOT / "langgraph.json").read_text())["graphs"]


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_graph_path_resolves_to_compiled_graph(name):
    file_part, attr = GRAPHS[name].split(":")
    spec = importlib.util.spec_from_file_location(f"_lg_{name}", ROOT / file_part)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    graph = getattr(module, attr)
    if hasattr(graph, "invoke"):  # a compiled graph
        assert hasattr(graph, "get_graph")
    else:  # a factory, called by langgraph dev with settings from .env
        assert callable(graph)
