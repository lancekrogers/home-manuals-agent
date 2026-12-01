"""Sync diff logic against a fake LangSmith client (no network)."""

import uuid
from types import SimpleNamespace

from evals.sync_dataset import apply_sync, plan_sync


def row(q, answer="a"):
    return {
        "inputs": {"question": q},
        "outputs": {"answer": answer},
        "metadata": {"category": "spec", "split": "thin"},
    }


class FakeClient:
    def __init__(self):
        self.examples = {}
        self.datasets = set()

    def has_dataset(self, dataset_name):
        return dataset_name in self.datasets

    def create_dataset(self, name, description=None):
        self.datasets.add(name)

    def list_examples(self, dataset_name):
        return list(self.examples.values())

    def create_examples(self, dataset_name, examples):
        for ex in examples:
            i = uuid.uuid4()
            self.examples[str(i)] = SimpleNamespace(id=i, **ex)

    def update_example(self, example_id, inputs, outputs, metadata):
        self.examples[example_id] = SimpleNamespace(
            id=example_id, inputs=inputs, outputs=outputs, metadata=metadata
        )

    def delete_example(self, example_id):
        del self.examples[example_id]


def test_first_sync_creates_everything_second_is_a_noop():
    client, rows = FakeClient(), [row("q1"), row("q2")]
    first = apply_sync(client, "hma-thin", rows)
    second = apply_sync(client, "hma-thin", rows)
    assert len(first.create) == 2
    assert (len(second.create), len(second.update), len(second.delete)) == (0, 0, 0)
    assert second.unchanged == 2


def test_changed_answer_updates_and_removed_row_deletes():
    client = FakeClient()
    apply_sync(client, "hma-thin", [row("q1"), row("q2")])
    plan = apply_sync(client, "hma-thin", [row("q1", answer="new")])
    assert len(plan.update) == 1 and len(plan.delete) == 1 and not plan.create
    (remaining,) = client.examples.values()
    assert remaining.outputs == {"answer": "new"}


def test_examples_without_row_key_are_replaced():
    stale = SimpleNamespace(id="x", inputs={}, outputs={}, metadata=None)
    plan = plan_sync([row("q1")], [stale])
    assert len(plan.create) == 1 and plan.delete == ["x"]


def test_offline_mode_skips_sync(monkeypatch, capsys):
    from evals import sync_dataset

    monkeypatch.setattr(
        "hma.config.load_settings", lambda: SimpleNamespace(langsmith=False)
    )
    assert sync_dataset.main(["--split", "thin"]) == 0
    assert "LangSmith off" in capsys.readouterr().out
