"""Human review of reference answers.

    just review-sample          # 10 rows to check against the manual pages
    just review-sample 5
    just mark-reviewed <row-key> <name>

Every reference answer starts out written and checked by the coding agent. A
person who checks one against the page it cites records that here, so
metadata.checked_by says which rows a human has verified.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date
from pathlib import Path

from evals.dataset import DATASET, row_key


def sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """A repeatable sample of rows no human has checked, across categories."""
    pending = [r for r in rows if not r["metadata"]["checked_by"].startswith("human")]
    random.Random(seed).shuffle(pending)
    pending.sort(key=lambda r: r["metadata"]["category"])  # stable: keeps the shuffle
    by_category: dict[str, list[dict]] = {}
    for r in pending:
        by_category.setdefault(r["metadata"]["category"], []).append(r)
    picked: list[dict] = []
    while len(picked) < n and any(by_category.values()):
        for group in by_category.values():
            if group and len(picked) < n:
                picked.append(group.pop(0))
    return picked


def mark(path: Path, key: str, name: str, today: date | None = None) -> str:
    """Record that `name` checked the row with this key. Returns its question."""
    lines, found = [], None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row_key(row) == key:
            found = row["inputs"]["question"]
            stamp = (today or date.today()).isoformat()
            row["metadata"]["checked_by"] = (
                f"human ({name}, {stamp}), against the cited page"
            )
            line = json.dumps(row)
        lines.append(line)
    if found is None:
        raise KeyError(f"no row with key {key!r}")
    path.write_text("\n".join(lines) + "\n")
    return found


def _page_images(row: dict) -> list[str]:
    """Where to look: the stored page image (or web snapshot) of each citation."""
    from hma.app import index

    paths = []
    for cite in row["outputs"].get("citations") or []:
        got = index().store.get(where={"origin": cite["origin"]}, limit=1)
        for meta in got["metadatas"]:
            paths.append(meta.get("image_path") or cite["origin"])
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.review")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("n", nargs="?", type=int, default=10)
    m = sub.add_parser("mark")
    m.add_argument("key")
    m.add_argument("name")
    args = parser.parse_args(argv)

    if args.command == "mark":
        try:
            question = mark(DATASET, args.key, args.name)
        except KeyError as err:
            print(f"error: {err.args[0]}")
            return 1
        print(f"marked as checked by {args.name}: {question}")
        return 0

    rows = [
        json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()
    ]
    human = sum(r["metadata"]["checked_by"].startswith("human") for r in rows)
    print(f"{human} of {len(rows)} rows checked by a person\n")
    for r in sample(rows, args.n):
        out = r["outputs"]
        print(f"[{row_key(r)}] ({r['metadata']['category']}) {r['inputs']['question']}")
        print(f"  expected: {out['outcome']} / {out.get('device_id')}")
        print(f"  reference: {out['answer']}")
        for cite in out.get("citations") or []:
            print(f"  cites: {cite['origin']}")
        for image in _page_images(r):
            print(f"  open: {image}")
        print(f"  if correct: just mark-reviewed {row_key(r)} <your name>\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
