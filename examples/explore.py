"""Run or export any preset from the terminal, no server required for an export."""

import argparse
from pathlib import Path

import pytorch_vis as pv
from pytorch_vis.presets import PRESETS
from pytorch_vis.server import create_app


def main() -> None:
    programs = {p["id"]: p["code"] for p in PRESETS}
    parser = argparse.ArgumentParser()
    parser.add_argument("example", choices=programs)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    code = programs[args.example]
    result = pv.run_live_code(code, capture_vjp=True)
    if not result["ok"]:
        raise RuntimeError(result["error"])
    trace = result["trace"]
    print(trace["stats"])
    if args.html:
        pv.export_html(trace, args.html, code=code)
    else:
        import uvicorn

        uvicorn.run(create_app(trace, code), host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
