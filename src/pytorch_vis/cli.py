"""Command-line entry point for pytorch-vis."""

from __future__ import annotations

import argparse
import pathlib
import sys

from .runner import run_live_code
from .server import serve_session


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pytorch-vis",
        description="3D voxel visualization engine and live retro IDE for PyTorch.",
    )
    parser.add_argument(
        "script",
        nargs="?",
        help="Optional Python/PyTorch script to trace and open in the visualizer.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Server port (default: 8765)")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open a browser tab"
    )
    parser.add_argument(
        "--export-html",
        type=pathlib.Path,
        help="Export trace to a standalone HTML file instead of serving",
    )
    args = parser.parse_args(argv)

    if args.script:
        script_path = pathlib.Path(args.script)
        if not script_path.exists():
            print(f"Error: script not found: {script_path}", file=sys.stderr)
            return 1
        code = script_path.read_text(encoding="utf-8")
        res = run_live_code(code, capture_vjp=True)
        if not res.get("ok"):
            err = res.get("error", {})
            print(f"{err.get('type', 'Error')}: {err.get('message')}", file=sys.stderr)
            return 1

        if args.export_html:
            from . import export_html

            export_html(res["trace"], args.export_html, code=code)
            print(f"Exported standalone 3D trace to {args.export_html}")
            return 0

        from .server import create_app
        import threading
        import uvicorn
        import webbrowser

        app = create_app(initial_trace=res["trace"], initial_code=code)
        if not args.no_browser:
            threading.Timer(0.6, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()
        print(f"pytorch-vis serving {script_path} at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0

    print(f"pytorch-vis IDE running at http://{args.host}:{args.port}")
    serve_session(None, host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
