"""hma CLI.

hma ask "question" --device govee-ceiling-light [--trace]
hma add-source govee-ceiling-light [path] [--pages 3-7]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from hma.config import (
    ConfigError,
    model_error_message,
    model_server_error,
    project_root,
)
from hma.registry import RegistryError, load_registry


def cmd_ask(args) -> int:
    import uuid

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from hma.app import qa_graph

    if args.device:
        load_registry(check_files=False).get(args.device)  # unknown id: say so now
    graph = qa_graph(checkpointer=InMemorySaver())
    # one thread per run, so a clarify interrupt resumes the same question
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    payload = {"question": args.question, "device_id": args.device}
    final: dict = {}
    path: list[str] = []
    while True:
        interrupted = None
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node, values in update.items():
                path.append(node)
                if node == "__interrupt__":
                    interrupted = values[0].value
                elif args.trace:
                    print(f"[{node}] {_summarize(values)}")
        if interrupted is None:
            final = graph.get_state(config).values
            break
        choice = choose_device(interrupted)
        if choice is None:
            return 2
        payload = Command(resume=choice)
    print()
    print(final.get("answer", ""))
    for c in final.get("citations", []):
        print(f"  source: {c['origin']} (page {c['page_number']})")
    show_diagram(final.get("diagram_image_path"), open_it=args.open)
    print(f"outcome: {final.get('outcome')}")
    log_ask(args, final, path)
    return 0


def asks_path() -> Path:
    from hma.app import settings

    return settings().data_dir / "asks.jsonl"


def log_ask(args, final: dict, path: list[str]) -> None:
    """Append the question and what happened to data/asks.jsonl (local, not in
    git). Real questions are the best source of new eval rows: `just
    promote-ask` turns one into a draft dataset row."""
    from datetime import datetime

    entry = {
        "asked": datetime.now().isoformat(timespec="seconds"),
        "question": args.question,
        "device_given": args.device,
        "device_id": final.get("device_id"),
        "outcome": final.get("outcome"),
        "answer": final.get("answer", ""),
        "citations": [
            {"origin": c["origin"], "page_number": c["page_number"]}
            for c in final.get("citations", [])
        ],
        "path": path,
    }
    log = asks_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(entry) + "\n")


OPENERS = {"darwin": ["open"], "win32": ["cmd", "/c", "start", ""]}


def show_diagram(
    path: str | None, *, open_it: bool, opener=None, platform: str = sys.platform
) -> None:
    """Print the diagram page image the answer used; optionally open it in the
    system's image viewer."""
    if not path:
        return
    print(f"  diagram: {path}")
    if open_it:
        import subprocess

        command = [*OPENERS.get(platform, ["xdg-open"]), path]
        (opener or subprocess.run)(command, check=False)


def choose_device(request: dict, read=input, interactive=None) -> str | None:
    """Show the clarify interrupt as a numbered list; re-prompt on bad input.
    Returns None when there is no terminal to ask (use --device instead)."""
    candidates, names = request["candidates"], request.get("names", {})
    print(request["question"])
    for n, device_id in enumerate(candidates, start=1):
        print(f"  {n}. {names.get(device_id, device_id)} ({device_id})")
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        print("Not a terminal: re-run with --device <id>.", file=sys.stderr)
        return None
    while True:
        raw = read("Number: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(candidates):
            return candidates[int(raw) - 1]
        if raw in candidates:
            return raw
        print(f"Enter a number from 1 to {len(candidates)}.")


def _summarize(values) -> str:
    if not values:
        return "{}"
    out = {}
    for key, value in values.items():
        if key == "documents":
            out[key] = [d.metadata["origin"] for d in value]
        else:
            out[key] = value
    return json.dumps(out, default=str)[:400]


def cmd_add_source(args) -> int:
    from hma.app import ingest_graph

    device = load_registry(check_files=False).get(args.device)
    if args.source:
        kind = args.type or source_kind(args.source)
        targets = [(kind, args.source, args.pages, args.vision)]
    else:
        targets = [(s.type, s.location, s.pages, s.vision) for s in device.sources]
        if not targets:
            print(f"{device.id} has no sources in the registry", file=sys.stderr)
            return 1
    graph, status = ingest_graph(), 0
    for kind, location, pages, vision in targets:
        state = {
            "device_id": device.id,
            "source_type": kind,
            "location": location,
            "pages": pages,
            "vision": vision,
        }
        out = graph.invoke(state)
        if out.get("error"):
            print(f"error: {location}: {out['error']}", file=sys.stderr)
            status = 1
            continue
        r = out["result"]
        print(
            f"{device.id}: {location} -> {r['pages']} pages, {r['chunks']} chunks "
            f"(source {r['source_id']}, replaced {r['replaced']}, new source {r['new_source']})"
        )
    return status


def source_kind(location: str) -> str:
    """URL -> web; a folder or image files -> photo; anything else -> pdf."""
    from hma.extract.photo import IMAGE_SUFFIXES

    if location.startswith(("http://", "https://")):
        return "web"
    first = Path(location.split(",")[0].strip())
    if first.is_dir() or first.suffix.lower() in IMAGE_SUFFIXES:
        return "photo"
    return "pdf"


def project_location(location: str, shell_dir: Path, root: Path) -> str:
    """A path typed in the shell, as the project stores it: relative to the
    project directory when inside it, absolute otherwise. URLs pass through."""
    if location.startswith(("http://", "https://")):
        return location

    def one(part: str) -> str:
        path = (shell_dir / Path(part).expanduser()).resolve()
        try:
            return path.relative_to(root.resolve()).as_posix()
        except ValueError:
            return str(path)

    return ",".join(one(p.strip()) for p in location.split(",") if p.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hma")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask a question about a device")
    ask.add_argument("question")
    ask.add_argument(
        "--device", default=None, help="registry device id (skips device matching)"
    )
    ask.add_argument("--trace", action="store_true", help="print each node's output")
    ask.add_argument(
        "--open", action="store_true", help="open the diagram image if one is used"
    )
    ask.set_defaults(func=cmd_ask)

    add = sub.add_parser("add-source", help="extract and index a device manual")
    add.add_argument("device")
    add.add_argument(
        "source",
        nargs="?",
        help="PDF path, URL, or photo folder/files (default: the device's registry sources)",
    )
    add.add_argument("--pages", default=None, help='page range, e.g. "3-7"')
    add.add_argument(
        "--vision",
        action="store_true",
        help="transcribe page images even if text exists",
    )
    add.add_argument(
        "--type",
        choices=["pdf", "web", "photo"],
        help="source type (default: inferred)",
    )
    add.set_defaults(func=cmd_add_source)

    args = parser.parse_args(argv)
    # The registry, index and page images are stored relative to the project
    # directory, so work from there whatever directory the shell is in.
    root = project_root()
    if getattr(args, "source", None):
        args.source = project_location(args.source, Path.cwd(), root)
    os.chdir(root)
    try:
        return args.func(args)
    except (ConfigError, RegistryError, FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except Exception as err:
        if not model_server_error(err):
            raise
        print(f"error: {model_error_message(err)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
