"""Push dataset.jsonl to a LangSmith dataset. Online only (D006).

    uv run python -m evals.sync_dataset --split thin --name hma-thin

Examples are matched by metadata.row_key (hash of the question): changed rows
are updated, rows no longer in the file are deleted, so re-running is a no-op.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from evals.dataset import load_rows, row_key


@dataclass
class SyncPlan:
    create: list[dict] = field(default_factory=list)
    update: list[tuple[str, dict]] = field(default_factory=list)  # (example id, row)
    delete: list[str] = field(default_factory=list)  # example ids
    unchanged: int = 0


def _payload(row: dict) -> dict:
    return {
        "inputs": row["inputs"],
        "outputs": row["outputs"],
        "metadata": {**row["metadata"], "row_key": row_key(row)},
    }


def plan_sync(rows: list[dict], existing: list) -> SyncPlan:
    """Diff file rows against existing LangSmith examples (objects with
    .id, .inputs, .outputs, .metadata)."""
    plan = SyncPlan()
    by_key = {(ex.metadata or {}).get("row_key"): ex for ex in existing}
    for row in rows:
        want = _payload(row)
        ex = by_key.pop(want["metadata"]["row_key"], None)
        if ex is None:
            plan.create.append(want)
        elif (ex.inputs, ex.outputs, ex.metadata) != (
            want["inputs"],
            want["outputs"],
            want["metadata"],
        ):
            plan.update.append((str(ex.id), want))
        else:
            plan.unchanged += 1
    plan.delete = [str(ex.id) for ex in by_key.values()]
    return plan


def apply_sync(client, name: str, rows: list[dict]) -> SyncPlan:
    if not client.has_dataset(dataset_name=name):
        client.create_dataset(name, description="home-manuals-agent eval rows")
    plan = plan_sync(rows, list(client.list_examples(dataset_name=name)))
    if plan.create:
        client.create_examples(dataset_name=name, examples=plan.create)
    for example_id, want in plan.update:
        client.update_example(example_id, **want)
    for example_id in plan.delete:
        client.delete_example(example_id)
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.sync_dataset")
    parser.add_argument("--split", default="thin", choices=["thin", "full"])
    parser.add_argument(
        "--name", default=None, help="dataset name (default hma-<split>)"
    )
    args = parser.parse_args(argv)

    from hma.config import load_settings

    if not load_settings().langsmith:
        print("LangSmith off; nothing to sync (D006)")
        return 0

    from langsmith import Client

    name = args.name or f"hma-{args.split}"
    plan = apply_sync(Client(), name, load_rows(args.split))
    print(
        f"{name}: created {len(plan.create)}, updated {len(plan.update)}, "
        f"deleted {len(plan.delete)}, unchanged {plan.unchanged}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
