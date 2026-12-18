# What a trace establishes

The [coverage report](COVERAGE.md) lists the overloads observed in the bundled programs. The **Ops** tab reports coverage for the open trace and can query `GET /api/coverage` to inspect the currently loaded `torch.ops.aten` overloads in the active PyTorch process (the live count grows as lazy ATen namespaces are resolved). Neither is a guarantee about every PyTorch backend or unregistered custom operator.

| Viewer label | Meaning |
|---|---|
| Exact | An operation-specific mapping or an observed creation. Random generation records the outcome. |
| Compositional | A mathematical explanation built from scalar steps. The execution order, fusion and machine precision of backend kernels can differ. |
| Symbolic | A structural domain or index rule. Candidates, selectors, written values and gradients have distinct roles. |
| Partial | Some inputs, values, solver internals or dependencies are unavailable. |
| Unsupported | Only observed objects and event metadata are shown. There is no invented scalar path. |

## Boundaries

- The code runner executes Python locally with the user's permissions. It is for trusted programs on a local machine. It has no sandbox or resource isolation.
- Eager dispatch observes executed calls. Operands created outside tracing can appear as external inputs. Compiled graphs, custom CUDA kernels, external calls and fused kernels can conceal internal operations. Distributed packet schedules, allocator addresses, cache behavior and unexecuted branches are unavailable.
- Softmax and attention animations illustrate the mathematical identity. The kernel schedule is unobserved. Fused attention handling is limited to recognized schemas without unobserved dropout. QR, SVD, Cholesky, inverse, solve, and symmetric eigendecomposition (`eigh`) provide reconstruction identity checks without implying the backend's internal solver algorithm. Other numerical algorithms, general tensor decompositions, nested tensors and many sparse and quantized paths have limited or no scalar coverage.
- Gradient capture uses tensor and node hooks when enabled. VJPs are grouped by autograd input slot. Detached paths, checkpointed work, implicit saved state, some fused backward operations and higher derivatives can have gaps. The graph does not measure causal influence. Optimizer inspection follows executed dispatches. Opaque fused optimizer steps cannot be expanded automatically.
- A known empty allocation is marked unknown. Aliased or partially initialized storage is handled conservatively. PyTorch does not expose general initialized-byte provenance. A tensor passed in from outside the session may have no known initialization history. Writes through external libraries or untracked storage can bypass version checks.
- Browser-side conceptual arithmetic uses JavaScript numbers and display rounding. Fused arithmetic, low precision, integer overflow, nonfinite values and reduction order can differ from conceptual arithmetic. The captured values remain authoritative. Large integer snapshots use decimal strings. Small dense snapshots expose bytes of resolved logical values, including resolved conjugates.
- Sparse structures are recorded within budget. Dense expansion is limited to small shapes. The storage display sorts observed logical references and compresses omitted gaps. It is not a picture of physical hardware.
- The default snapshot budget is 16,384 values per tensor and one million across a session. The live server may retain up to 200,000 extra values for each of the two most recent runs. These budgets count elements. Python process memory remains unbounded. Graph preview, index enumeration, path counts and voxels have separate bounds. Advanced integer tagging is limited to small tensors. A dependency preview starts at 1,024 references and can be expanded up to 8,192 when data permits. A parallel overview can be limited even when an individual scalar is available.
- The live WebSocket returns completed runs. HTTP streaming chunks the serialized trace after execution. Trace overhead, synchronization for snapshots, host dispatch timings, and `torch.profiler` rows recorded under `capture_mode="profile"` reflect the traced run and should not be used as bare-metal GPU performance measurements. The **HW** tab strictly separates recorded telemetry (`ACTUALLY RECORDED`), unobservable hardware state (`UNOBSERVABLE`), and conceptual tile/SIMD mappings (`EDUCATIONAL SIMULATION`).
- Chrome integration tests use local Chrome with WebGL2. CUDA validation requires a CUDA-capable PyTorch installation.

