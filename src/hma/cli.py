"""hma CLI.

hma ask "question" [--device govee-ceiling-light] [--trace] [--open]
hma chat [--session NAME] [--new] [--trace] [--open]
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

    from hma.app import qa_graph

    if args.device:
        load_registry(check_files=False).get(args.device)  # unknown id: say so now
    graph = qa_graph(checkpointer=InMemorySaver())
    # one thread per run, so a clarify interrupt resumes the same question
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    payload = {"question": args.question, "device_id": args.device}
    done = run_turn(graph, config, payload, choose=choose_device, trace=args.trace)
    if done is None:
        return 2
    final, path = done
    print_answer(final)
    show_diagram(final.get("diagram_image_path"), open_it=args.open)
    print(f"outcome: {final.get('outcome')}")
    log_ask(turn_record(args.question, args.device, final, path))
    return 0


def run_turn(graph, config, payload, *, choose, trace: bool = False, progress=None):
    """Run one question to its end. `payload` is the question, or a
    Command(resume=...) for a thread that stopped at "which device?".

    `choose` answers that interrupt; when it returns None the turn stops there
    and stays pending on the thread. `progress(node, update)` is called as
    each node finishes. Returns (final state, nodes run), or None for a turn
    left pending.
    """
    from langgraph.types import Command

    path: list[str] = []
    while True:
        interrupted = None
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node, values in update.items():
                path.append(node)
                if node == "__interrupt__":
                    interrupted = values[0].value
                    continue
                if trace:
                    print(f"[{node}] {_summarize(values)}")
                if progress:
                    progress(node, values or {})
        if interrupted is None:
            return graph.get_state(config).values, path
        choice = choose(interrupted)
        if choice is None:
            return None
        payload = Command(resume=choice)


def print_answer(final: dict) -> None:
    print()
    print(final.get("answer", ""))
    for c in final.get("citations", []):
        print(f"  source: {c['origin']} (page {c['page_number']})")


# --- chat ---------------------------------------------------------------------

QUIT = {"/quit", "/exit", "/q"}


def chat_dir() -> Path:
    from hma.app import settings

    return settings().data_dir / "chat"


def cmd_chat(args) -> int:
    from hma.app import device_names, qa_graph
    from hma.threads import open_checkpointer, thread_id

    folder = chat_dir()
    sessions = folder / "sessions.json"
    if args.new:
        thread_id(sessions, args.session, new=True)
    print(
        f"Session {args.session!r}. Ask about a device. "
        "/new starts a fresh conversation, /quit leaves."
    )
    with open_checkpointer(folder / "threads.sqlite") as saver:
        return chat_session(
            qa_graph(checkpointer=saver),
            thread=lambda new=False: thread_id(sessions, args.session, new=new),
            names=device_names(),
            trace=args.trace,
            open_diagrams=args.open,
            log=log_ask,
        )


def chat_session(
    graph,
    *,
    thread,
    names: dict[str, str],
    read=None,
    log=None,
    trace: bool = False,
    open_diagrams: bool = False,
) -> int:
    """Questions on one durable thread until /quit or the end of input.

    `thread(new=False)` returns the session's thread id, a fresh one with
    new=True. Works without a terminal: lines are read as they come, so a
    script can pipe a conversation in.
    """
    echo = read is None and not sys.stdin.isatty()
    read = read or input

    def ask_line(prompt: str) -> str | None:
        try:
            line = read(prompt).strip()
        except EOFError:
            return None
        if echo:
            print(line)  # piped input isn't shown by the terminal
        return line

    def choose(request: dict) -> str | None:
        candidates = request["candidates"]
        print(request["question"])
        for n, device_id in enumerate(candidates, start=1):
            print(f"  {n}. {names.get(device_id, device_id)} ({device_id})")
        raw = ask_line("Number: ")
        if raw is None or raw in QUIT:
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(candidates):
            return candidates[int(raw) - 1]
        return raw  # not an option: the graph asks again and says so

    def progress(node: str, update: dict) -> None:
        """Say what is happening while the models work: the answer arrives in
        one piece (see README, Known limits), and a question can take a while."""
        device = update.get("device_id")
        if node in ("resolve_device", "clarify") and device:
            print(f"  ... searching the {names.get(device, device)} manual")
        elif node == "rewrite":
            print(f"  ... not found yet, searching again for: {update.get('query')}")

    def finish(done, question: str, history: list) -> None:
        final, path = done
        print_answer(final)
        show_diagram(final.get("diagram_image_path"), open_it=open_diagrams)
        device = final.get("device_id")
        about = f"{names.get(device, device)}, " if device else ""
        print(f"  ({about}{final.get('outcome')})")
        if log:
            log(turn_record(question, None, final, path, history=history))

    config = {"configurable": {"thread_id": thread()}}
    state = graph.get_state(config)
    history = list(state.values.get("history") or [])
    if history:
        last = history[-1]["device_id"]
        about = f", the last about the {names.get(last, last)}" if last else ""
        plural = "s" if len(history) != 1 else ""
        print(f"Continuing: {len(history)} earlier question{plural}{about}.")
    waiting = [i.value for task in state.tasks for i in task.interrupts]
    if state.next and not waiting:
        # the process died between nodes (the model server, a closed terminal)
        print(
            f'The last question didn\'t finish: "{state.values["question"]}". '
            "Ask it again to retry."
        )
    elif waiting:  # the last run stopped at "which device do you mean?"
        question = state.values["question"]
        print(f'Still waiting on: "{question}"')
        from langgraph.types import Command

        choice = choose(waiting[0])
        if choice is None:
            return 0
        done = run_turn(
            graph,
            config,
            Command(resume=choice),
            choose=choose,
            trace=trace,
            progress=progress,
        )
        if done is None:
            return 0
        finish(done, question, history)

    while True:
        line = ask_line("> ")
        if line is None or line in QUIT:
            return 0
        if not line:
            continue
        if line == "/new":
            config = {"configurable": {"thread_id": thread(new=True)}}
            print("Started a new conversation.")
            continue
        history = list(graph.get_state(config).values.get("history") or [])
        payload = {"question": line, "device_id": None}
        done = run_turn(
            graph, config, payload, choose=choose, trace=trace, progress=progress
        )
        if done is None:
            return 0  # left at "which device?": the next chat picks it up
        finish(done, line, history)


def asks_path() -> Path:
    from hma.app import settings

    return settings().data_dir / "asks.jsonl"


def turn_record(
    question: str,
    device_given: str | None,
    final: dict,
    path: list[str],
    history: list | None = None,
) -> dict:
    """What one question did, in the shape data/asks.jsonl keeps."""
    from datetime import datetime

    record = {
        "asked": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "device_given": device_given,
        "device_id": final.get("device_id"),
        "outcome": final.get("outcome"),
        "answer": final.get("answer", ""),
        "citations": [
            {"origin": c["origin"], "page_number": c["page_number"]}
            for c in final.get("citations", [])
        ],
        "path": path,
    }
    if history is not None:
        record["history"] = history  # the earlier turns a follow-up depended on
    return record


def log_ask(entry: dict) -> None:
    """Append a question and what happened to data/asks.jsonl (local, not in
    git). Real questions are the best source of new eval rows: `just
    promote-ask` turns one into a draft dataset row."""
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
    """One node's update for --trace, without the keys resolve_device only reset."""
    from hma.qa.nodes import TURN_RESET

    if not values:
        return "{}"
    out = {}
    for key, value in values.items():
        if key in TURN_RESET and value == TURN_RESET[key]:
            continue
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

    chat = sub.add_parser(
        "chat", help="several questions in one conversation, kept between runs"
    )
    chat.add_argument(
        "--session", default="default", help="conversation name (default: default)"
    )
    chat.add_argument(
        "--new", action="store_true", help="start this session's conversation over"
    )
    chat.add_argument("--trace", action="store_true", help="print each node's output")
    chat.add_argument(
        "--open", action="store_true", help="open diagram images as they are used"
    )
    chat.set_defaults(func=cmd_chat)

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
