"""Compare two experiment files, and check one against thresholds.

    just eval-compare full-final-ec96fb5e present-008-a5fe464d

With LangSmith off, this is what shows whether a change helped or hurt: the
per-evaluator means side by side, every row that flipped between pass and
fail, verdicts lost to judge errors, and rows or evaluators that exist in
only one run. Exits 1 when a row went from pass to fail.

A score counts as a pass at 1 (citations is a fraction, so 0.5 is a fail). A
score of None is either a skip (the evaluator doesn't apply to the row) or an
error (the judge gave no verdict); the comment tells them apart.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

JUDGE_ERROR = "judge error"
# evaluate() stores an evaluator's exception as its repr, e.g. TypeError("...")
_EXCEPTION_REPR = re.compile(r"^[A-Za-z_.]*(Error|Exception)\(")


def is_error(score, comment) -> bool:
    if score is not None or not comment:
        return False
    return comment.startswith(JUDGE_ERROR) or bool(_EXCEPTION_REPR.match(comment))


@dataclass(frozen=True)
class Stat:
    mean: float | None  # None when no row was scored
    count: int  # rows with a score
    errors: int  # rows where the evaluator failed


def summarize(rows: list[dict]) -> dict[str, Stat]:
    scores: dict[str, list[float]] = {}
    errors: dict[str, int] = {}
    for row in rows:
        comments = row.get("comments") or {}
        for key, score in row["scores"].items():
            scores.setdefault(key, [])
            if score is not None:
                scores[key].append(score)
            elif is_error(score, comments.get(key)):
                errors[key] = errors.get(key, 0) + 1
    return {
        key: Stat(sum(v) / len(v) if v else None, len(v), errors.get(key, 0))
        for key, v in scores.items()
    }


def judge_errors(rows: list[dict]) -> list[tuple[str, str, str]]:
    """(evaluator, question, comment) for every verdict lost to an error."""
    return [
        (key, row["inputs"]["question"], (row.get("comments") or {}).get(key))
        for row in rows
        for key, score in row["scores"].items()
        if is_error(score, (row.get("comments") or {}).get(key))
    ]


def check(rows: list[dict], thresholds: dict[str, float]) -> list[str]:
    """Reasons this run should fail: crashed rows and evaluators below threshold."""
    problems = []
    crashed = [
        r["inputs"]["question"]
        for r in rows
        if not (r.get("outputs") or {}).get("outcome")
    ]
    if crashed:
        problems.append(
            f"{len(crashed)} row(s) ended without an outcome: {'; '.join(crashed)}"
        )
    stats = summarize(rows)
    for key, minimum in thresholds.items():
        stat = stats.get(key)
        if stat is None or stat.mean is None:
            continue  # the evaluator didn't apply to any row in this split
        if stat.mean < minimum - 1e-9:
            problems.append(
                f"{key}: {stat.mean:.2f} is below the threshold {minimum:.2f} "
                f"({stat.count} rows)"
            )
    return problems


@dataclass(frozen=True)
class Change:
    question: str
    evaluator: str
    before: float | None
    after: float | None


@dataclass
class Comparison:
    shared: int = 0
    only_a: list[str] = field(default_factory=list)
    only_b: list[str] = field(default_factory=list)
    evaluators_only_a: list[str] = field(default_factory=list)
    evaluators_only_b: list[str] = field(default_factory=list)
    pass_to_fail: list[Change] = field(default_factory=list)
    fail_to_pass: list[Change] = field(default_factory=list)
    lost: list[Change] = field(default_factory=list)  # scored in a, error in b
    gained: list[Change] = field(default_factory=list)  # error in a, scored in b


def _passed(score: float) -> bool:
    return score >= 1


def compare(a: list[dict], b: list[dict]) -> Comparison:
    """Rows are matched by question, which is unique in the dataset."""
    by_a = {r["inputs"]["question"]: r for r in a}
    by_b = {r["inputs"]["question"]: r for r in b}
    keys_a = {k for r in a for k in r["scores"]}
    keys_b = {k for r in b for k in r["scores"]}
    out = Comparison(
        only_a=[q for q in by_a if q not in by_b],
        only_b=[q for q in by_b if q not in by_a],
        evaluators_only_a=sorted(keys_a - keys_b),
        evaluators_only_b=sorted(keys_b - keys_a),
    )
    for question, row_a in by_a.items():
        row_b = by_b.get(question)
        if row_b is None:
            continue
        out.shared += 1
        for key in keys_a & keys_b:
            before, after = row_a["scores"].get(key), row_b["scores"].get(key)
            change = Change(question, key, before, after)
            error_a = is_error(before, (row_a.get("comments") or {}).get(key))
            error_b = is_error(after, (row_b.get("comments") or {}).get(key))
            if before is not None and error_b:
                out.lost.append(change)
            elif error_a and after is not None:
                out.gained.append(change)
            elif before is not None and after is not None:
                if _passed(before) and not _passed(after):
                    out.pass_to_fail.append(change)
                elif not _passed(before) and _passed(after):
                    out.fail_to_pass.append(change)
    return out


def misses(rows: list[dict]) -> dict[str, list[tuple[str, list[str]]]]:
    """Rows where an evaluator scored below 1, by dataset category: where a
    run falls short, before any second run to compare it with."""
    found: dict[str, list[tuple[str, list[str]]]] = {}
    for row in rows:
        low = [k for k, v in row["scores"].items() if v is not None and v < 1]
        if low:
            category = row.get("metadata", {}).get("category", "?")
            found.setdefault(category, []).append((row["inputs"]["question"], low))
    return found


def _stat(stat: Stat | None) -> str:
    if stat is None:
        return "-"
    mean = "n/a" if stat.mean is None else f"{stat.mean:.2f}"
    errors = f", {stat.errors} err" if stat.errors else ""
    return f"{mean} ({stat.count}{errors})"


def _shown(value) -> str:
    return "error" if value is None else f"{value:g}"


def render(name_a: str, a: list[dict], name_b: str, b: list[dict]) -> str:
    result, stats_a, stats_b = compare(a, b), summarize(a), summarize(b)
    lines = [
        f"a: {name_a} ({len(a)} rows)",
        f"b: {name_b} ({len(b)} rows)",
        (
            f"rows: {result.shared} in both, {len(result.only_a)} only in a, "
            f"{len(result.only_b)} only in b"
        ),
        "",
        f"{'evaluator':22} {'a mean (rows)':18} {'b mean (rows)':18} change",
    ]
    for key in dict.fromkeys([*stats_a, *stats_b]):
        sa, sb = stats_a.get(key), stats_b.get(key)
        delta = ""
        if sa and sb and sa.mean is not None and sb.mean is not None:
            delta = f"{sb.mean - sa.mean:+.2f}"
        lines.append(f"{key:22} {_stat(sa):18} {_stat(sb):18} {delta}")
    for label, names in (
        ("only in a", result.evaluators_only_a),
        ("only in b", result.evaluators_only_b),
    ):
        if names:
            lines.append(f"evaluators {label}: {', '.join(names)}")
    for title, changes in (
        ("pass -> fail", result.pass_to_fail),
        ("fail -> pass", result.fail_to_pass),
        ("verdicts lost to an error", result.lost),
        ("verdicts gained (error before)", result.gained),
    ):
        lines += ["", f"{title} ({len(changes)})"]
        lines += [
            f"  {c.evaluator:22} {_shown(c.before)} -> {_shown(c.after)}  {c.question}"
            for c in changes
        ]
    for label, questions in (("a", result.only_a), ("b", result.only_b)):
        if questions:
            lines += ["", f"rows only in {label} ({len(questions)})"]
            lines += [f"  {q}" for q in questions]
    missed = misses(b)
    count = sum(len(found) for found in missed.values())
    lines += ["", f"misses in b, by category ({count} of {len(b)} rows)"]
    for category, found in missed.items():
        lines.append(f"  {category} ({len(found)})")
        lines += [f"    {', '.join(low)}: {question}" for question, low in found]
    return "\n".join(lines)


def load_experiment(name: str, directory: Path) -> tuple[str, list[dict]]:
    """An experiment by file path, exact name, or unique name prefix."""
    path = Path(name)
    if not path.is_file():
        path = Path(directory) / f"{name}.jsonl"
    if not path.is_file():
        matches = sorted(Path(directory).glob(f"{name}*.jsonl"))
        if len(matches) != 1:
            found = ", ".join(m.stem for m in matches)
            detail = f"several match: {found}" if matches else "none match"
            raise FileNotFoundError(f"no experiment {name!r} in {directory} ({detail})")
        path = matches[0]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return path.stem, rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.compare")
    parser.add_argument("a", help="baseline experiment: name, prefix or path")
    parser.add_argument("b", help="experiment to compare against it")
    parser.add_argument("--dir", default=None, help="default: data/experiments")
    args = parser.parse_args(argv)
    directory = args.dir
    if directory is None:
        from hma.app import settings

        directory = settings().data_dir / "experiments"
    try:
        name_a, a = load_experiment(args.a, Path(directory))
        name_b, b = load_experiment(args.b, Path(directory))
    except FileNotFoundError as err:
        print(f"error: {err}")
        return 2
    print(render(name_a, a, name_b, b))
    return 1 if compare(a, b).pass_to_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
