"""Turn a logged question into a draft dataset row.

    just promote-ask            # the most recent question
    just promote-ask 3          # the third most recent
    just promote-ask list       # recent questions, newest first

`hma ask` logs every question to data/asks.jsonl. A draft row takes the
agent's own answer as the reference, which proves nothing until someone has
checked it against the manual page. So the draft goes to
data/dataset-drafts.jsonl, not the dataset, with a category of TODO and
checked_by "unreviewed": both fail tests/test_dataset.py if pasted in as is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def draft_row(logged: dict) -> dict:
    inputs = {"question": logged["question"]}
    if logged.get("device_given"):
        inputs["device_id"] = logged["device_given"]
    if logged.get("history"):
        inputs["history"] = logged["history"]  # a follow-up needs its earlier turns
    outputs = {
        "answer": logged.get("answer", ""),
        "device_id": logged.get("device_id"),
        "outcome": logged.get("outcome"),
        "citations": logged.get("citations", []),
    }
    return {
        "inputs": inputs,
        "outputs": outputs,
        "metadata": {
            "category": "TODO",
            "split": "full",
            "checked_by": "unreviewed (promoted from a logged question)",
        },
    }


def load_asks(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.promote")
    parser.add_argument(
        "which", nargs="?", default="1", help='n-th most recent (default 1), or "list"'
    )
    args = parser.parse_args(argv)

    from hma.app import settings

    data_dir = settings().data_dir
    asks = load_asks(data_dir / "asks.jsonl")[::-1]
    if not asks:
        print(
            f"no logged questions in {data_dir / 'asks.jsonl'}; ask one with `just ask`"
        )
        return 1
    if args.which == "list":
        for n, ask in enumerate(asks[:20], start=1):
            print(f"{n:3}. [{ask.get('outcome')}] {ask['question']}")
        return 0
    if not args.which.isdigit() or not 1 <= int(args.which) <= len(asks):
        print(f'pick a number from 1 to {len(asks)}, or "list"')
        return 1
    row = draft_row(asks[int(args.which) - 1])
    drafts = data_dir / "dataset-drafts.jsonl"
    with open(drafts, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=2))
    print(
        f"\nDraft appended to {drafts}. Before moving it to evals/dataset.jsonl:\n"
        "  1. check the answer and citations against the manual page and correct them;\n"
        "  2. set metadata.category, and must_include for exact facts;\n"
        '  3. set metadata.checked_by to "human (<name>, <date>), against the page".'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
