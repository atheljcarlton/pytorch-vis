"""Generate reproducible observed coverage and benchmark tracing separately from execution."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

import pytorch_vis as pv
from pytorch_vis.presets import PRESETS


def measure(fn, reps: int = 20) -> float:
    for _ in range(3):
        fn()
    elapsed = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        elapsed.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(elapsed)


def benchmark() -> None:
    x = torch.randn(64, 64)

    def fn():
        return ((x @ x).relu() + x).sum(dim=1)

    def traced():
        with pv.trace(max_elements=512) as session:
            fn()
        return session.to_dict()

    tr = traced()
    print(
        "Python",
        platform.python_version(),
        "PyTorch",
        torch.__version__,
        "CPU threads",
        torch.get_num_threads(),
    )
    print(
        "median ms · untraced",
        round(measure(fn), 4),
        "traced",
        round(measure(traced), 4),
        "serialization",
        round(measure(lambda: json.dumps(tr, allow_nan=False)), 4),
    )
    print(tr["stats"])


def report(path: Path) -> None:
    rows = {}
    for preset in PRESETS:
        result = pv.run_live_code(preset["code"], capture_vjp=True)
        if not result["ok"]:
            raise RuntimeError(result["error"])
        for entry in result["trace"]["coverage"]:
            key = (entry["operator"], entry["level"], entry["kind"], entry["note"])
            evidence = rows.setdefault(
                key, {k: set() for k in ["dtype", "device", "layout", "presets"]}
            )
            for k in ["dtype", "device", "layout"]:
                evidence[k].update(entry[k])
            evidence["presets"].add(preset["id"])
    text = [
        "# Observed operation coverage",
        "",
        f"Generated with PyTorch {torch.__version__} across {len(PRESETS)} presets. "
        f"Observed {len({k[0] for k in rows})} overloads.",
        "",
        "Each listed preset is exercised by the execution and scene endpoint tests. "
        "Dtypes, devices and layouts are observed examples. Endpoint checks do not validate every scalar formula. "
        "See the test suite and limitations for the scope of numerical checks.",
        "",
        "| Overload | Level | Primitive | Dtypes | Devices | Layouts | Regression presets | Limits |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (op, level, kind, note), ev in sorted(rows.items()):
        text.append(
            "| "
            + " | ".join([op, level, kind, *[", ".join(sorted(xs)) for xs in ev.values()], note])
            + " |"
        )
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.report:
        report(args.report)
    benchmark()
