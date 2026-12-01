"""hma CLI.

hma ask "question" --device govee-ceiling-light [--trace]
hma add-source govee-ceiling-light [path] [--pages 3-7]
"""

from __future__ import annotations

import argparse
import json
import sys

from hma.config import ConfigError
from hma.registry import RegistryError, load_registry


def cmd_ask(args) -> int:
    from hma.app import qa_graph

    graph = qa_graph()
    state = {"question": args.question, "device_id": args.device}
    if args.trace:
        final = dict(state)
        for update in graph.stream(state, stream_mode="updates"):
            for node, values in update.items():
                print(f"[{node}] {_summarize(values)}")
                final.update(values or {})
    else:
        final = graph.invoke(state)
    print()
    print(final.get("answer", ""))
    for c in final.get("citations", []):
        print(f"  source: {c['origin']} (page {c['page_number']})")
    print(f"outcome: {final.get('outcome')}")
    return 0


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
        kind = "web" if args.source.startswith(("http://", "https://")) else "pdf"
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hma")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask a question about a device")
    ask.add_argument("question")
    ask.add_argument("--device", required=True, help="registry device id")
    ask.add_argument("--trace", action="store_true", help="print each node's output")
    ask.set_defaults(func=cmd_ask)

    add = sub.add_parser("add-source", help="extract and index a device manual")
    add.add_argument("device")
    add.add_argument(
        "source", nargs="?", help="PDF path (default: the device's registry sources)"
    )
    add.add_argument("--pages", default=None, help='page range, e.g. "3-7"')
    add.add_argument(
        "--vision",
        action="store_true",
        help="transcribe page images even if text exists",
    )
    add.set_defaults(func=cmd_add_source)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, RegistryError, FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
