"""Entry point: python -m demo.app [--port 8000] [--open]."""

from __future__ import annotations

import argparse
import threading
import webbrowser

from . import config
from .engine.registry import Engines
from .server import DemoServer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m demo.app",
        description="Interactive single-image inspection demo (OK/NG + heatmap).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the browser once ready.")
    parser.add_argument("--prewarm", action="store_true",
                        help="Build the default method's model and memory bank in the "
                             "background so the first click is fast.")
    args = parser.parse_args(argv)

    engines = Engines()
    try:
        server = DemoServer((args.host, args.port), engines, config.WEB_ROOT)
    except OSError as exc:
        print(f"Cannot bind {args.host}:{args.port}: {exc}")
        return 1

    url = f"http://{args.host}:{args.port}"
    meta = engines.meta()
    print("VisA inspection demo")
    print(f"  url       {url}")
    print(f"  data      {'ok' if meta['dataset'] else 'missing: ' + str(config.DATA_ROOT)}")
    for method in meta["methods"]:
        modes = []
        if method["live"]:
            modes.append("live")
        if method["replay"]:
            modes.append("replay")
        state = "+".join(modes) or "unavailable"
        print(f"  {method['id']:<13} {state}")
        if method["liveReason"]:
            print(f"  {'':<13} {method['liveReason']}")
    print("  ctrl+c to stop")
    if args.prewarm:
        def warm():
            print("  prewarming the default selection...", flush=True)
            try:
                engines.prewarm()
            except Exception as exc:
                print(f"  prewarm failed: {exc}", flush=True)
            else:
                print("  prewarm done", flush=True)

        threading.Thread(target=warm, daemon=True).start()
    if args.open:
        threading.Timer(0.6, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
