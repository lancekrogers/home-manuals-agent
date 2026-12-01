"""Run an experiment over the dataset.

    uv run python -m evals.run --split thin --prefix thin-baseline

LangSmith off (D006): Examples come from dataset.jsonl, nothing is uploaded,
and results are saved to data/experiments/<experiment>.jsonl. LangSmith on:
the hma-<split> dataset is used and results upload.
"""

from __future__ import annotations

import argparse
import json
import uuid
from collections import defaultdict

from evals.dataset import load_rows, row_key
from evals.evaluators import (
    citations,
    correctness,
    device_resolution,
    diagram,
    groundedness,
    must_include,
    refusal,
    refusal_names_search,
    retrieval_relevance,
    trajectory,
)
from evals.target import run_qa

EVALUATORS = [
    must_include,
    correctness,
    device_resolution,
    refusal,
    citations,
    diagram,
    trajectory,
    groundedness,
    retrieval_relevance,
    refusal_names_search,
]


def _examples(rows):
    from langsmith.schemas import Example

    dataset_id = uuid.uuid4()
    return [
        Example(
            id=uuid.uuid4(),
            dataset_id=dataset_id,
            inputs=r["inputs"],
            outputs=r["outputs"],
            metadata={**r["metadata"], "row_key": row_key(r)},
        )
        for r in rows
    ]


def offline_client():
    """A client that cannot reach LangSmith: no /info request (info given) and a
    dead local API URL, so nothing can leave the machine in offline mode."""
    from langsmith import Client

    return Client(api_url="http://127.0.0.1:9", api_key="offline", info={})


def run(split: str, prefix: str, max_concurrency: int = 1) -> tuple[str, list[dict]]:
    from langsmith import evaluate

    from hma.app import settings

    s = settings()
    online = s.langsmith
    results = evaluate(
        run_qa,
        data=f"hma-{split}" if online else _examples(load_rows(split)),
        evaluators=EVALUATORS,
        experiment_prefix=prefix,
        metadata={
            "chat_model": s.chat_model,
            "judge_model": s.judge_model,
            "split": split,
        },
        max_concurrency=max_concurrency,
        upload_runs=online,
        disable_evaluator_tracing=not online,
        **({} if online else {"client": offline_client()}),
    )
    rows = []
    for r in results:
        scores = {e.key: e.score for e in r["evaluation_results"]["results"]}
        comments = {e.key: e.comment for e in r["evaluation_results"]["results"]}
        rows.append(
            {
                "inputs": r["example"].inputs,
                "reference_outputs": r["example"].outputs,
                "metadata": r["example"].metadata,
                "outputs": r["run"].outputs,
                "scores": scores,
                "comments": comments,
            }
        )
    name = results.experiment_name
    out_dir = s.data_dir / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(row, default=str) + "\n" for row in rows)
    return name, rows


def summary(rows: list[dict]) -> dict[str, tuple[float, int]]:
    """Mean score and count per evaluator, ignoring skipped (None) scores."""
    totals = defaultdict(list)
    for row in rows:
        for key, score in row["scores"].items():
            if score is not None:
                totals[key].append(score)
    return {k: (sum(v) / len(v), len(v)) for k, v in totals.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument("--split", default="thin", choices=["thin", "full"])
    parser.add_argument("--prefix", default=None)
    args = parser.parse_args(argv)
    name, rows = run(args.split, args.prefix or f"{args.split}-run")
    print(f"\nexperiment: {name} ({len(rows)} rows)")
    for key, (mean, n) in summary(rows).items():
        print(f"  {key}: {mean:.2f} over {n} rows")
    for row in rows:
        marks = " ".join(f"{k}={v}" for k, v in row["scores"].items())
        print(
            f"  [{row['metadata']['category']}] {marks} | {row['inputs']['question'][:60]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
