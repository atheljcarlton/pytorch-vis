# How a scalar reaches the screen

## Execution

A live run compiles the actual Python source and runs it under a trace session. The editor associates executed lines with events. A Python function mode records selected high-level calls and backward regions. Module and optimizer hooks group calls and mark parameter updates. The dispatch mode records each intercepted overload with schema-bound arguments and defaults, an ordered operand list, visible writes and the observed results. Repeated operands stay repeated.

The session captures inputs before dispatch. In normal eager execution the dispatch handler sees a mutable output before its version increment and a view before it inherits the base counter. The tracer accounts for both, then refreshes autograd metadata above dispatch. Weak references disambiguate live Python objects. A session-local serial identifies each observed storage wrapper. A changed writer also invalidates the cached value of another view when inference mode has no version counter.

A snapshot ID identifies one recorded state. Its object ID links versions of that object and its storage ID links views. Neither the numerical value nor a memory address identifies a scalar. The logical index is always row-major, independent of display order. For a strided snapshot, the element offset is `storage_offset + dot(coordinate,stride)`. Multiplying by the element size yields its relative byte position. Observed storage ranges are first and last sightings.

## Semantics

[animation_ir.py](src/pytorch_vis/animation_ir.py) binds arguments to tensor references, chooses a rule and supplies stages, mutation and alias metadata. [ops.py](src/pytorch_vis/ops.py) preserves the legacy categories and small index maps for API compatibility. Only the IR drives playback. A custom builder can override one fully qualified overload.

[contractions.py](src/pytorch_vis/contractions.py) expands ellipses, checks repeated dimensions, aligns broadcast labels and records free and contracted indices. `component_equation` formats the explicit component sum and `contraction_paths` enumerates candidate pairwise orders (such as left-to-right, right-to-left, and greedy min-FLOP when distinct) alongside direct summation, estimating FLOPs and peak intermediate elements. The event tape retains the actual lowering.

[coverage.py](src/pytorch_vis/coverage.py) enumerates `torch.ops.aten` overloads loaded in the active Python process and cross-checks `torch._decomp.decomposition_table` via `classify_overload`, exposing the machine-readable surface at `GET /api/coverage`.

[lineage.js](src/pytorch_vis/web/lineage.js) answers an output query with an ordered list of input occurrences. Each contains a tensor snapshot, flat index, logical coordinate, role and captured value if available. [domains.js](src/pytorch_vis/web/domains.js) handles spatial sampling, gradient domains and losses. The graph expands one layer at a time. Downstream search inverts the same rules in bounded pages. Autograd hooks separately record incoming gradients and local VJP slots. A nonzero derivative is neither required nor sufficient for a structural edge.

[scalar_program.js](src/pytorch_vis/web/scalar_program.js) compiles those occurrences into a sequence of mathematical steps. Each step holds references, an expression, a label and a value. A contraction step also holds the previous total, product and updated total. Sampled or missing operands cannot silently enter a partial sum. Forward and reverse playback, scrubbing and individual step buttons sample the same sequence. Only observed values populate final tensor slots.

## Layout and rendering

[factorization.js](src/pytorch_vis/web/factorization.js) visits possible ranks and recursively divides the remaining product by each divisor. Restricting a prefix prunes branches. For a fixed rank every valid shape has exactly one path, including shapes containing ones. Empty tensors have no positive factorization. A scalar has logical coordinate `[]` and can be shown using unit dimensions.

[voxel_layout.js](src/pytorch_vis/web/voxel_layout.js) converts the logical identity to display digits, then applies a visual permutation and recursive basis vectors. Each enclosing axis uses the full extent of the inner axes in that direction plus its gap. Storage order sorts captured slots by relative storage offset, placing repeated references in a separate direction. Sampling and zoomed views can compress gaps. Hover and selection still report the original coordinate.

The scene cache keys on the trace, operation, layout, selection and retained data revision. The WebGL2 renderer uses instanced voxels and culled geometry. Moving copies carry the original reference. Intermediates are separate objects and never become source tensor values. Changes of operation move common snapshot IDs into their new positions and fade unrelated elements. The camera fits projected cuboid corners. The scalar panel and the renderer share the same program and normalized time.

## Extending the interpreter

A compact custom rule can reuse an existing primitive or provide a small explicit map. The following self-contained example traces an identity copy.

```python
import torch
import pytorch_vis as pv

def clone_rule(event, snapshots):
    n = snapshots[event["outputs"][0]]["numel"]
    if n > 128:
        return dict(kind="map", level="exact", note="Logical copy")
    return dict(
        kind="lookup", level="exact", expression="copy",
        sources=[[[[0, i, "source"]] for i in range(n)]],
    )

pv.register_semantics("aten.clone.default", clone_rule)
with pv.trace() as session:
    x = torch.tensor([7., 7.])
    y = x.clone()
    session.watch(y, "y")
pv.export_html(session, "clone.html")
```

The map is indexed by output slot and output flat index. Each entry is a list of input slot, logical flat index and role triples. Use a symbolic rule for large domains. A new primitive should declare its stages, implement a bounded lineage rule, add scalar steps when needed and include a PyTorch reference case in the browser interpreter tests.

## Transport

`POST /api/run?stream=true` streams the completed result in JSON chunks and accepts `capture_mode` (`full`, `selected`, `metadata`, or `profile`, which wraps execution in `torch.profiler.profile` to capture CPU/CUDA event rows alongside `environment` metadata). `GET /api/coverage` returns the discovered ATen dispatcher surface. The WebSocket protocol retains the usual sequence-numbered run messages. A retained run supplies detail at `GET /api/traces/{run_id}/{tid}?start=0&count=256`. This reads the recorded run, including its random outcomes. No slice request reruns the program. Standalone HTML embeds scripts and data and disables the editor's execution controls.

