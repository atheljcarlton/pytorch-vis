<div align="center">
  <img src="assets/pytorch_vis_logo.png" width="210" alt="A pixel-art isometric 3D voxel tensor cube mascot peering through a brass magnifying glass">
  <h1>pytorch-vis</h1>
  <p>A 3D voxel tensor visualizer, live-typing IDE, and computational microscope for PyTorch.</p>
  <p><a href="#install">Install</a> &nbsp;·&nbsp; <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp; <a href="#python-api">Python API</a> &nbsp;·&nbsp; <a href="#architecture">Architecture</a> &nbsp;·&nbsp; <a href="COVERAGE.md">Coverage</a> &nbsp;·&nbsp; <a href="#tests">Tests</a></p>
</div>

Choose a PyTorch operation, click an output voxel and step through the indexed operands that produced it. The WebGL stage and the arithmetic panel share one timeline. The trace records actual values. The explanatory steps describe the mathematics and may differ from a backend's arithmetic order.

[Read the architecture guide](ARCHITECTURE.md) · [Check the limitations](LIMITATIONS.md)

![pytorch-vis live 3D tensor IDE](assets/preview.png)

## Install

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

Requires Python `>=3.11`, PyTorch `>=2.4`, FastAPI, and Uvicorn.

## Quickstart

```bash
# Launch the live-typing 3D retro IDE
pytorch-vis

# Trace your own Python script
pytorch-vis model.py

# Export a self-contained interactive HTML trace
pytorch-vis model.py --export-html trace.html

# Run any built-in preset directly
python examples/explore.py broadcast

# Bundle all 34 recorded examples in a single offline HTML viewer
python examples/gallery.py microscope.html
```

Use trusted code only. The IDE executes Python on the local machine. The offline gallery needs a WebGL2 browser and performs no Python execution.

### Inspect a calculation

1. Choose **02 MATMUL**. Select an output, then click **Product 2**. The panel shows the input coordinates and the previous sum, product and updated sum. Click the arrows to advance one product at a time.
2. Switch from **One scalar** to **All parallel**, or choose **Sweep** to visit output coordinates in sequence. Use **Freeze** to stay on one operation and **REV** to replay it backward.
3. Open **06 ATTENTION**, choose softmax and step through maximum, shift, exponential, sum, denominator broadcast and division. Try **EINSUM** and select the final tensor for **Play full einsum**. Return to the recorded lowering with **Back to ATen**.
4. Open **GRAPH** for upstream references, consumer search and autograd. The **OPS** tab lists coverage for the current run and can toggle to the **ATen Dispatcher Surface** scanner (`/api/coverage`). The **HW** tab shows recorded environment and `torch.profiler` timings (when **Mode: Profile** is selected), unobservable boundaries, and a conceptual tiled/SIMD grid simulation.
5. In **SCALAR**, inspect execution models (`math`, `sequential`, `tiled`, `recorded`), toggle per-step breakpoints (`○ BP` / `● BP`), expand IEEE-754 floating-point bit fields under **Precision**, and in **CONTRACTION** cards compare candidate contraction paths, view the SVG tensor network diagram, or click an index axis label to highlight participating tensors in 3D.
6. In **LAYOUT**, try a custom shape such as `2,2,3` for twelve elements. Use a slice like `1,*` to keep one logical row. Visual changes leave the original PyTorch program untouched. Use **`DARK`/`LIGHT`** in the toolbar to switch themes.

### Controls

- Use `Ctrl+Enter` to run, space for playback, brackets for operations, comma and period for output scalars, and `F` to fit the camera.
- Edit PyTorch code live over WebSocket (`/ws`) with line-to-operation correlation and **`❄ FREEZE`** (`L`) to lock on an operation while editing earlier lines.
- Click a voxel to inspect its logical index, observed storage, bit pattern, producing operation, parents and gradient where available.
- Switch to **Layout** or press **`M`** to re-factor any tensor into alternative ordered factorizations, axis permutations, exploded views, or storage views while keeping scalar identities intact.

![pytorch-vis tensor factorization and axis layout explorer](assets/layout.png)

## Python API

```python
import torch
import pytorch_vis as pv

with pv.trace() as sess:
    a = torch.tensor([[1.0], [2.0], [3.0]])
    b = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    c = a + b
    sess.watch(c, "c")

print(sess.scalar("c", (1, 2)))
pv.show(sess)
```

Trace an `nn.Module` forward and backward pass:

```python
session = pv.trace_model(model, sample_input, backward=True, capture_vjp=True)
pv.export_html(session, "trace.html")
```

The trace API accepts `max_elements`, `max_total_elements`, `max_ops`, `include_ops`, `include_modules`, `retain_elements`, `capture_vjp`, `capture_mode` (`"full"`, `"selected"`, `"metadata"`, `"profile"`), and `record_profiler`. Call `session.watch(model, "net")` before running a module. Watch an optimizer to record steps, parameter versions and state updates. See [custom operation registration](ARCHITECTURE.md#extending-the-interpreter).

## Architecture

| Component | Role |
|---|---|
| [tracer.py](src/pytorch_vis/tracer.py), [ops.py](src/pytorch_vis/ops.py) | `TorchDispatchMode` ATen capture, `nn.Module` hooks, versioned tensor snapshots, op classification |
| [animation_ir.py](src/pytorch_vis/animation_ir.py), [contractions.py](src/pytorch_vis/contractions.py), [coverage.py](src/pytorch_vis/coverage.py), [storage.py](src/pytorch_vis/storage.py) | Declarative animation IR, `einsum` contraction plans & candidate path comparison, programmatic ATen dispatcher surface scanner, strided storage offset & alias tracking |
| [runner.py](src/pytorch_vis/runner.py), [server.py](src/pytorch_vis/server.py), [serialization.py](src/pytorch_vis/serialization.py) | Line-traced live code runner, FastAPI + WebSocket server, chunked/JSON-safe trace serialization |
| [domains.js](src/pytorch_vis/web/domains.js), [scalar_program.js](src/pytorch_vis/web/scalar_program.js) | Spatial rules, losses, VJPs and seekable scalar calculations |
| [webgl_engine.js](src/pytorch_vis/web/webgl_engine.js), [voxel_layout.js](src/pytorch_vis/web/voxel_layout.js) | Dependency-free WebGL2 instanced voxel renderer and recursive N-D geometric layout |
| [factorization.js](src/pytorch_vis/web/factorization.js), [lineage.js](src/pytorch_vis/web/lineage.js), [inspector.js](src/pytorch_vis/web/inspector.js), [app.js](src/pytorch_vis/web/app.js) | Ordered shape factorization, scalar lineage engine, multi-tab inspector, and IDE controller |
| [COVERAGE.md](COVERAGE.md), [examples/report.py](examples/report.py) | Observed ATen operator coverage report (133 overloads across 34 presets) and benchmark script |

## Tests

```bash
pytest -v
```

Run the suite with Node.js 22 and local Chrome installed to include JavaScript and WebGL checks. GPU tests are conditional on CUDA availability. To refresh the coverage report and measure CPU execution, tracing and JSON serialization separately, run `python examples/report.py --report COVERAGE.md`.
