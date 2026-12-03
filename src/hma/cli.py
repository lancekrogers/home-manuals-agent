"""hma CLI.

hma ask "question" [--device govee-ceiling-light] [--trace] [--open]
hma add-device graywind-blinds --name "Graywind smart blinds" --type blinds \\
    --manufacturer Graywind --model 58509 --alias blinds --room Office
hma add-source graywind-blinds [path or URL] [--pages 3-7]
hma devices
hma remove-source graywind-blinds manuals/graywind-blinds/guide.pdf
hma refresh hue-bridge
hma fetch-manuals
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
from hma.registry import Device, RegistryError, load_registry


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
            print(
                f"{device.id} has no sources in the registry; add one with: "
                f"just add-source {device.id} <PDF path, URL or photo folder>",
                file=sys.stderr,
            )
            return 1
    graph, status = ingest_graph(), 0
    for kind, location, pages, vision in targets:
        out = _ingest(graph, device.id, kind, location, pages, vision)
        if out is None:
            status = 1
    return status


def _ingest(graph, device_id, kind, location, pages=None, vision=False) -> dict | None:
    """Run one source through the ingest graph and print what happened."""
    state = {
        "device_id": device_id,
        "source_type": kind,
        "location": location,
        "pages": pages,
        "vision": vision,
    }
    out = graph.invoke(state)
    if out.get("error"):
        print(f"error: {location}: {out['error']}", file=sys.stderr)
        return None
    r = out["result"]
    read = f" ({r['transcribed']} read from the page image)" if r["transcribed"] else ""
    print(
        f"{device_id}: {r['location']} -> {r['pages']} pages{read}, "
        f"{r['chunks']} chunks (source {r['source_id']}, replaced {r['replaced']}, "
        f"new source {r['new_source']})"
    )
    if r.get("diagram_misses"):
        pages_missed = ", ".join(str(n) for n in r["diagram_misses"])
        print(
            f"  the vision model gave no diagram verdict for page(s) {pages_missed}: "
            f"indexed as text only. Run the same add-source again to retry them."
        )
    return r


def source_kind(location: str) -> str:
    """URL -> url (a PDF or a web page, decided by what it serves); a folder
    or image files -> photo; anything else -> pdf."""
    from hma.extract.photo import IMAGE_SUFFIXES

    if location.startswith(("http://", "https://")):
        return "url"
    first = Path(location.split(",")[0].strip())
    if first.is_dir() or first.suffix.lower() in IMAGE_SUFFIXES:
        return "photo"
    return "pdf"


def cmd_add_device(args) -> int:
    registry = load_registry(check_files=False)
    device = Device(
        id=args.id,
        name=args.name,
        type=args.type,
        manufacturer=args.manufacturer,
        model=args.model,
        aliases=args.alias,
        room=args.room,
        notes=args.notes,
    )
    registry.add_device(device, allow_shared=args.allow_shared)
    registry.save()
    print(
        f"added {device.id}. Next: just add-source {device.id} "
        "<PDF path, URL or photo folder>"
    )
    return 0


def cmd_devices(args) -> int:
    from hma.app import index
    from hma.manage import devices_report

    print(devices_report(load_registry(check_files=False), index().chunk_counts()))
    return 0


def cmd_remove_source(args) -> int:
    from hma.app import index
    from hma.manage import remove_source

    registry = load_registry(check_files=False)
    removed = remove_source(registry, index(), args.device, args.source)
    print(
        f"{args.device}: removed {args.source} and {removed} chunks. "
        "Files under manuals/ were left in place."
    )
    return 0


def cmd_fetch_manuals(args) -> int:
    from hma.extract.web import fetch
    from hma.manage import fetch_manuals

    results = fetch_manuals(load_registry(check_files=False), fetch)
    for r in results:
        detail = f" ({r.detail})" if r.detail else ""
        print(f"{r.status:10} {r.device_id}: {r.location}{detail}")
    if not results:
        print("no file sources in the registry")
    failed = [r for r in results if not r.ok]
    if failed:
        print(f"{len(failed)} source(s) need attention", file=sys.stderr)
    return 1 if failed else 0


def cmd_refresh(args) -> int:
    """Re-fetch a device's web pages, re-index the ones that changed, and say
    whether its downloaded PDFs still match what their URLs serve."""
    from hma.app import ingest_graph
    from hma.extract.web import fetch
    from hma.manage import upstream_pdf_changed

    device = load_registry(check_files=False).get(args.device)
    graph, status, checked = ingest_graph(), 0, 0
    for source in device.sources:
        if source.type == "web":
            checked += 1
            r = _ingest(graph, device.id, "web", source.location)
            if r is None:
                status = 1
            elif source.sha256 is None:
                print("  no earlier hash was recorded; this one is now the baseline")
            else:
                same = r["sha256"] == source.sha256
                print(
                    f"  content {'unchanged' if same else 'CHANGED since ' + source.added}"
                )
        elif source.url:
            checked += 1
            changed = upstream_pdf_changed(source, fetch)
            if changed:
                print(
                    f"{device.id}: {source.url} now serves a different file than "
                    f"{source.location}. Take it with: just add-source {device.id} "
                    f"{source.url}"
                )
            else:
                print(f"{device.id}: {source.location} matches {source.url}")
    if not checked:
        print(f"{device.id} has no web page or downloaded PDF to refresh")
    return status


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

    new = sub.add_parser("add-device", help="register a device")
    new.add_argument("id", help="short id, e.g. graywind-blinds")
    new.add_argument("--name", required=True, help='e.g. "Graywind smart blinds"')
    new.add_argument("--type", required=True, help="what it is, e.g. blinds")
    new.add_argument("--manufacturer", required=True)
    new.add_argument("--model", required=True)
    new.add_argument(
        "--alias",
        action="append",
        default=[],
        help="another name people use for it (repeatable)",
    )
    new.add_argument("--room", default=None)
    new.add_argument("--notes", default=None, help="where the details came from")
    new.add_argument(
        "--allow-shared",
        action="store_true",
        help="accept a name that already means another device",
    )
    new.set_defaults(func=cmd_add_device)

    listing = sub.add_parser("devices", help="registered devices and their sources")
    listing.set_defaults(func=cmd_devices)

    remove = sub.add_parser("remove-source", help="unregister a source and its chunks")
    remove.add_argument("device")
    remove.add_argument(
        "source", help="the source's location, as `hma devices` shows it"
    )
    remove.set_defaults(func=cmd_remove_source)

    fetch_cmd = sub.add_parser(
        "fetch-manuals", help="download the registry's manual files that are missing"
    )
    fetch_cmd.set_defaults(func=cmd_fetch_manuals)

    refresh = sub.add_parser(
        "refresh", help="re-fetch a device's web sources and report what changed"
    )
    refresh.add_argument("device")
    refresh.set_defaults(func=cmd_refresh)

    args = parser.parse_args(argv)
    # The registry, index and page images are stored relative to the project
    # directory, so work from there whatever directory the shell is in.
    root = project_root()
    if args.command == "add-source" and args.source:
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
