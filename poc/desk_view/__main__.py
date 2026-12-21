"""CLI entrypoint for the GhostType MacBook Desk View webcam PoC."""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from poc.desk_view.server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghosttype-poc",
        description="Run the local GhostType MacBook Desk View webcam PoC.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to bind (default: 8765).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    url = f"http://{args.host}:{args.port}"
    print(f"GhostType Desk View PoC running at {url}", flush=True)

    if not args.no_open:
        timer = threading.Timer(0.6, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
