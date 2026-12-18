<div align="center">
  <img src="assets/pytorch_vis_logo.png" width="210" alt="A pixel-art isometric 3D voxel tensor cube mascot peering through a brass magnifying glass">
  <h1>pytorch-vis</h1>
  <p>A 3D voxel tensor visualizer, live-typing IDE, and computational microscope for PyTorch.</p>
  <p><a href="#install">Install</a> &nbsp;·&nbsp; <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp; <a href="#python-api">Python API</a> &nbsp;·&nbsp; <a href="#architecture">Architecture</a> &nbsp;·&nbsp; <a href="COVERAGE.md">Coverage</a> &nbsp;·&nbsp; <a href="#tests">Tests</a></p>
</div>

`pytorch-vis` intercepts PyTorch ATen operations (`TorchDispatchMode`) and `nn.Module` hooks to render every tensor as a recursive 3D voxel grid—tiling scalars into vectors, matrices, slices, and higher-rank cuboids—and animates operations, tensor factorizations, storage offsets, scalar lineage, and gradients in real time over WebGL2.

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

# Trace and visualize a Python script
pytorch-vis examples/demo_api.py

# Export a self-contained interactive HTML trace
pytorch-vis examples/demo_api.py --export-html trace.html

# Run any built-in preset directly (26 presets)
python examples/explore.py broadcast
```

Inside the IDE:
- Edit PyTorch code live over WebSocket (`/ws`) with line-to-operation correlation and **`❄ FREEZE`** (`L`) to lock on an operation while editing earlier lines.
- Click any voxel to inspect its exact logical index, storage offset, stride, bit pattern, producing op, parent dependencies, and gradient.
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

pv.show(sess)
```

Trace an `nn.Module` forward and backward pass:

```python
session = pv.trace_model(model, sample_input, backward=True)
pv.export_html(session, "trace.html")
```

## Architecture

| Component | Role |
|---|---|
| [tracer.py](src/pytorch_vis/tracer.py), [ops.py](src/pytorch_vis/ops.py) | `TorchDispatchMode` ATen capture, `nn.Module` hooks, versioned tensor snapshots, op classification |
| [animation_ir.py](src/pytorch_vis/animation_ir.py), [contractions.py](src/pytorch_vis/contractions.py), [storage.py](src/pytorch_vis/storage.py) | Declarative animation IR, `einsum` contraction plans, strided storage offset & alias tracking |
| [runner.py](src/pytorch_vis/runner.py), [server.py](src/pytorch_vis/server.py), [serialization.py](src/pytorch_vis/serialization.py) | Line-traced live code runner, FastAPI + WebSocket server, chunked/JSON-safe trace serialization |
| [webgl_engine.js](src/pytorch_vis/web/webgl_engine.js), [voxel_layout.js](src/pytorch_vis/web/voxel_layout.js) | Dependency-free WebGL2 instanced voxel renderer and recursive N-D geometric layout |
| [factorization.js](src/pytorch_vis/web/factorization.js), [lineage.js](src/pytorch_vis/web/lineage.js), [inspector.js](src/pytorch_vis/web/inspector.js), [app.js](src/pytorch_vis/web/app.js) | Ordered shape factorization, scalar lineage engine, multi-tab inspector, and IDE controller |
| [COVERAGE.md](COVERAGE.md), [examples/report.py](examples/report.py) | Observed ATen operator coverage report (104 overloads across 26 presets) and benchmark script |

## Tests

```bash
pytest -v
```

Currently `29 passed, 1 skipped` (`test_cuda` skipped on CPU-only torch), covering tracing, `einsum` contractions, versioned storage aliasing, browser IDE rendering, HTTP/WebSocket live evaluation, and standalone HTML export.
