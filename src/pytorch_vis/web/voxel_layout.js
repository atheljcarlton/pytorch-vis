/**
 * Recursive N-D Voxel Layout & PyTorch Operation Animation Choreographer.
 *
 * Spatial tiling conventions:
 *  0D scalar       -> 1 voxel
 *  1D [N]          -> N voxels tiled along +X
 *  2D [R, C]       -> R rows (-Y) of C columns (+X)
 *  3D [D, R, C]    -> D matrices stacked along -Z (with slice gap)
 *  4D [B, D, R, C] -> B cuboids tiled along +X (with hierarchical gap)
 *  5D+             -> recursively alternates -Y, -Z, +X with growing gap
 */
(function(global) {
  "use strict";

  const PITCH = 1.16; // voxel size (1.0) + micro gap (0.16)

  function getDisplayShape(tensor) {
    if (!tensor) return [1];
    const shp = tensor.display_shape && tensor.display_shape.length ?
      tensor.display_shape :
      tensor.shape;
    if (!shp || shp.length === 0) return [1];
    return shp;
  }

  const FACTOR_MODES = [{
    id: "nested",
    label: "NESTED"
  }, {
    id: "grid_x",
    label: "GRID-X"
  }, {
    id: "stack_y",
    label: "STACK-Y"
  }, {
    id: "rotate_axes",
    label: "ROT-XYZ"
  }, {
    id: "factor",
    label: "FACTOR"
  }, {
    id: "mem_1d",
    label: "FLAT"
  }, ];

  function getFactorModeLabel(modeId) {
    const found = FACTOR_MODES.find((m) => m.id === modeId);
    return found ? found.label : "NESTED";
  }

  function nextFactorMode(modeId) {
    const idx = FACTOR_MODES.findIndex((m) => m.id === modeId);
    return FACTOR_MODES[(idx + 1) % FACTOR_MODES.length].id;
  }

  function best2DFactor(n) {
    if (n <= 1) return [1, 1];
    let bestR = 1;
    const root = Math.floor(Math.sqrt(n));
    for (let r = root; r >= 2; r--) {
      if (n % r === 0) {
        bestR = r;
        break;
      }
    }
    return [bestR, n / bestR];
  }

  function best3DFactor(r, c) {
    // Factor a 2D [r, c] into [slices, rows, cols] when composite
    if (r >= 4 && r % 2 === 0) return [2, r / 2, c];
    if (c >= 4 && c % 2 === 0) return [2, r, c / 2];
    for (let k = 3; k <= 5; k++) {
      if (r >= k * 2 && r % k === 0) return [k, r / k, c];
      if (c >= k * 2 && c % k === 0) return [k, r, c / k];
    }
    return [c, r]; // fallback transpose shape
  }

  function resolveVisualPlan(shape, mode) {
    const ndim = shape.length;
    const total = shape.reduce((a, b) => a * Math.max(b, 0), 1);
    if (!ndim) return {
      vShape: [],
      dimOrder: [],
      dirCycle: [],
      tag: "scalar"
    };
    if (total === 0) {
      return {
        vShape: shape,
        dimOrder: shape.map((_, i) => ndim - 1 - i),
        dirCycle: [
          [1, 0, 0]
        ],
        tag: ""
      };
    }

    if (mode === "mem_1d") {
      if (total > 16) {
        const cols = 16;
        const rows = Math.ceil(total / cols);
        // If not exact multiple, keep 1D pure strip for exact row-major index safety, or pad-free virtual wrap:
        if (total % cols === 0) {
          return {
            vShape: [rows, cols],
            dimOrder: [1, 0],
            dirCycle: [
              [1, 0, 0],
              [0, -1, 0]
            ],
            tag: `MEM ${rows}×${cols}`
          };
        }
      }
      return {
        vShape: [total],
        dimOrder: [0],
        dirCycle: [
          [1, 0, 0]
        ],
        tag: `MEM 1×${total}`
      };
    }

    if (mode === "factor") {
      if (ndim === 1) {
        const [r, c] = best2DFactor(shape[0]);
        return {
          vShape: [r, c],
          dimOrder: [1, 0],
          dirCycle: [
            [1, 0, 0],
            [0, -1, 0]
          ],
          tag: `FACTOR ${r}×${c}`
        };
      }
      if (ndim === 2) {
        if (shape[0] === 1 || shape[1] === 1) {
          const [r, c] = best2DFactor(total);
          return {
            vShape: [r, c],
            dimOrder: [1, 0],
            dirCycle: [
              [1, 0, 0],
              [0, -1, 0]
            ],
            tag: `FACTOR ${r}×${c}`
          };
        }
        const f3 = best3DFactor(shape[0], shape[1]);
        if (f3.length === 3) {
          return {
            vShape: f3,
            dimOrder: [2, 1, 0],
            dirCycle: [
              [1, 0, 0],
              [0, -1, 0],
              [0, 0, -1]
            ],
            tag: `FACTOR ${f3.join("×")}`,
          };
        }
        return {
          vShape: shape,
          dimOrder: [0, 1],
          dirCycle: [
            [1, 0, 0],
            [0, -1, 0]
          ],
          tag: `FACTOR ${shape[1]}×${shape[0]}`,
        };
      }
      // 3D+ -> merge outer dims into 2D [prod(head), last]
      const last = shape[ndim - 1];
      const rows = Math.max(1, Math.floor(total / Math.max(last, 1)));
      return {
        vShape: [rows, last],
        dimOrder: [1, 0],
        dirCycle: [
          [1, 0, 0],
          [0, -1, 0]
        ],
        tag: `FACTOR ${rows}×${last}`,
      };
    }

    if (mode === "grid_x") {
      if (ndim === 1) {
        const [r, c] = best2DFactor(shape[0]);
        return {
          vShape: [r, c],
          dimOrder: [1, 0],
          dirCycle: [
            [1, 0, 0],
            [1, 0, 0]
          ],
          tag: "GRID-X"
        };
      }
      const dimOrder = Array.from({
        length: ndim
      }, (_, k) => ndim - 1 - k);
      const dirCycle = dimOrder.map((_, k) => {
        if (k === 0) return [1, 0, 0];
        if (k === 1) return [0, -1, 0];
        return [1, 0, 0]; // All outer slices side-by-side along +X!
      });
      return {
        vShape: shape,
        dimOrder,
        dirCycle,
        tag: "GRID-X"
      };
    }

    if (mode === "stack_y") {
      if (ndim === 1) {
        return {
          vShape: shape,
          dimOrder: [0],
          dirCycle: [
            [0, -1, 0]
          ],
          tag: "STACK-Y"
        };
      }
      const dimOrder = Array.from({
        length: ndim
      }, (_, k) => ndim - 1 - k);
      const dirCycle = dimOrder.map((_, k) => {
        if (k === 0) return [1, 0, 0];
        if (k === 1) return [0, -1, 0];
        return [0, -1, 0]; // All outer slices stacked vertically along -Y!
      });
      return {
        vShape: shape,
        dimOrder,
        dirCycle,
        tag: "STACK-Y"
      };
    }

    if (mode === "rotate_axes") {
      if (ndim === 1) {
        return {
          vShape: shape,
          dimOrder: [0],
          dirCycle: [
            [0, 0, -1]
          ],
          tag: "ROT-Z"
        };
      }
      if (ndim === 2) {
        return {
          vShape: shape,
          dimOrder: [0, 1],
          dirCycle: [
            [1, 0, 0],
            [0, -1, 0]
          ],
          tag: "ROT-XY"
        };
      }
      // Rotate innermost 3 dims: (d_{-3}, d_{-2}, d_{-1}) -> (Z, X, Y) mapping
      const base = Array.from({
        length: ndim
      }, (_, k) => ndim - 1 - k);
      const rot = base.slice();
      rot[0] = base[1];
      rot[1] = base[2];
      rot[2] = base[0];
      return {
        vShape: shape,
        dimOrder: rot,
        dirCycle: [
          [1, 0, 0],
          [0, -1, 0],
          [0, 0, -1],
          [1, 0, 0],
          [0, -1, 0],
          [0, 0, -1],
        ],
        tag: "ROT-XYZ",
      };
    }

    // Default "nested"
    const dimOrder = Array.from({
      length: ndim
    }, (_, k) => ndim - 1 - k);
    return {
      vShape: shape,
      dimOrder,
      dirCycle: [
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
      ],
      tag: "",
    };
  }

  /**
   * Compute recursive axis basis vectors for any tensor rank N and visual plan.
   */
  function computeAxisBasis(vShape, plan = null) {
    const ndim = vShape.length;
    if (ndim === 0) return [];
    const axes = new Array(ndim);

    const dimOrder = plan ? plan.dimOrder : Array.from({
      length: ndim
    }, (_, k) => ndim - 1 - k);
    const dirCycle = plan ? plan.dirCycle : [
      [1, 0, 0],
      [0, -1, 0],
      [0, 0, -1],
      [1, 0, 0],
      [0, -1, 0],
      [0, 0, -1],
    ];

    const extent = [PITCH, PITCH, PITCH];
    const gapTable = [0, 0, 0.72, 1.55, 2.4, 3.2];

    for (let k = 0; k < ndim; k++) {
      const dimIdx = dimOrder[k];
      const dimSize = Math.max(vShape[dimIdx], 1);
      const dir = dirCycle[k % dirCycle.length];
      const axisComponent = dir[0] !== 0 ? 0 : (dir[1] !== 0 ? 1 : 2);
      const gap = plan?.gaps?.[dimIdx] ?? (k < gapTable.length ? gapTable[k] : 3.2 + (k - 5) * 0.9);
      const stepMag = extent[axisComponent] + gap;

      axes[dimIdx] = {
        dim: dimIdx,
        size: dimSize,
        vec: [dir[0] * stepMag, dir[1] * stepMag, dir[2] * stepMag],
        stepMag,
        axisComponent,
      };

      extent[axisComponent] = dimSize * stepMag - gap;
    }

    return axes;
  }

  /** Color palettes for scalar voxel values */
  const PALETTES = {
    retro: {
      negFar: [0.16, 0.72, 1.0], // Phosphor cyan
      negNear: [0.10, 0.25, 0.45],
      zero: [0.14, 0.17, 0.24], // Dark obsidian slate
      posNear: [0.65, 0.35, 0.08],
      posFar: [1.0, 0.72, 0.12], // Warm amber/gold
    },
    thermal: {
      negFar: [0.22, 0.32, 0.95],
      negNear: [0.14, 0.16, 0.32],
      zero: [0.16, 0.16, 0.22],
      posNear: [0.88, 0.22, 0.38],
      posFar: [1.0, 0.92, 0.42],
    },
    crt: {
      negFar: [0.06, 0.35, 0.18],
      negNear: [0.08, 0.22, 0.12],
      zero: [0.08, 0.13, 0.10],
      posNear: [0.20, 0.65, 0.28],
      posFar: [0.45, 1.0, 0.55],
    },
  };

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-6)));
    return t * t * (3 - 2 * t);
  }

  function easeInOutCubic(t) {
    t = Math.max(0, Math.min(1, t));
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function valueToColor(val, minVal, maxVal, paletteName = "retro") {
    const pal = PALETTES[paletteName] || PALETTES.retro;
    const absMax = Math.max(Math.abs(minVal), Math.abs(maxVal), 1e-5);
    const norm = Math.max(-1, Math.min(1, val / absMax));

    if (Math.abs(norm) < 0.02) {
      return [pal.zero[0], pal.zero[1], pal.zero[2]];
    }
    if (norm < 0) {
      const k = Math.pow(-norm, 0.72);
      if (k < 0.5) {
        const u = k * 2;
        return [
          lerp(pal.zero[0], pal.negNear[0], u),
          lerp(pal.zero[1], pal.negNear[1], u),
          lerp(pal.zero[2], pal.negNear[2], u),
        ];
      }
      const u = (k - 0.5) * 2;
      return [
        lerp(pal.negNear[0], pal.negFar[0], u),
        lerp(pal.negNear[1], pal.negFar[1], u),
        lerp(pal.negNear[2], pal.negFar[2], u),
      ];
    } else {
      const k = Math.pow(norm, 0.72);
      if (k < 0.5) {
        const u = k * 2;
        return [
          lerp(pal.zero[0], pal.posNear[0], u),
          lerp(pal.zero[1], pal.posNear[1], u),
          lerp(pal.zero[2], pal.posNear[2], u),
        ];
      }
      const u = (k - 0.5) * 2;
      return [
        lerp(pal.posNear[0], pal.posFar[0], u),
        lerp(pal.posNear[1], pal.posFar[1], u),
        lerp(pal.posNear[2], pal.posFar[2], u),
      ];
    }
  }

  const G = global.Geometry,
    L = global.Lineage;
  const dimColor = [0.23, 0.88, 1],
    outColor = [0.4, 1, 0.55],
    gold = [1, 0.7, 0.1];
  const vec = (v, w, sign = 1) => v.map((x, i) => x + sign * w[i]);

  function component(v, mode) {
    if (v === null) return NaN;
    if (typeof v !== "object") return Number(v);
    if (mode === "real") return Number(v.re);
    if (mode === "imag") return Number(v.im);
    if (mode === "phase") return Math.atan2(v.im, v.re);
    return Math.hypot(v.re, v.im);
  }

  function layoutTensor(tensor, origin = [0, 0, 0], mode = "nested", options = {}) {
    const config = options.config ?? {},
      shape = tensor.shape;
    const storage = options.view === "storage" && tensor.storage_id;
    const custom = config.shape || shape;
    let plan = resolveVisualPlan(shape, mode);
    if (config.shape) plan = resolveVisualPlan(config.perm.map(d => custom[d]), "nested");
    if (options.view === "matrix") plan = resolveVisualPlan([G.product(shape.slice(0, -1)), shape.at(-1) ?? 1],
      "nested");
    if (options.view === "attention") plan = resolveVisualPlan(shape, "grid_x");
    if (options.view === "vector") plan = resolveVisualPlan([tensor.numel], "nested");
    const items = [],
      limit = options.limit ?? 4096;
    const selected = options.selection?.id === tensor.id ? options.selection.i : null;
    const count = tensor.values.length;
    const useCustom = config.shape && !storage && !["matrix", "vector"].includes(options.view);
    const baseShape = useCustom ? custom : plan.vShape;
    const pick = (i, slot) => {
      const logical = G.coords(i, shape);
      if (config.slice?.some((v, k) => v !== null && v !== logical[k])) return;
      items.push({
        i,
        slot,
        logical,
        addr: G.offset(tensor, logical),
        c: G.visual(i, baseShape, config.order, useCustom ? config.perm : null)
      });
    };
    for (let j = 0; j < count; j++) pick(G.logical(tensor, j), j);
    if (tensor.page)
      for (const i of Object.keys(tensor.page).map(Number))
        if (G.slot(tensor, i) < 0) pick(i, -1);
    if (selected != null && !items.some(v => v.i === selected)) pick(selected, G.slot(tensor, selected));
    if (storage) {
      items.sort((a, b) => a.addr - b.addr || a.i - b.i);
      // The vertical axis enumerates logical aliases of one storage element.
      let last = null,
        rank = -1,
        row = 0,
        height = 1;
      for (const v of items) {
        if (v.addr !== last) {
          last = v.addr;
          rank++;
          row = 0;
        }
        v.c = [row++, rank];
        height = Math.max(row, height);
      }
      plan = resolveVisualPlan([height, rank + 1], "nested");
      plan.tag = "storage ↑ aliases";
    }
    const filtered = items.length;
    if (filtered > limit) {
      const start = Math.min(filtered - limit, Math.max(0, items.findIndex(v => v.i === selected) - Math.floor(
        limit / 2)));
      items.splice(0, start);
      items.length = limit;
    }
    // Compact gaps in a sampled or sliced region, never renumber the logical slots.
    const vShape = plan.vShape.slice();
    if (tensor.sampled || filtered > limit || config.slice) {
      for (let k = 0; k < vShape.length; k++) {
        const vals = [...new Set(items.map(v => v.c[k]))].sort((a, b) => a - b);
        const map = new Map(vals.map((v, j) => [v, j]));
        vShape[k] = vals.length;
        for (const v of items) v.c[k] = map.get(v.c[k]);
      }
    }
    if (useCustom) {
      plan.dirCycle = plan.dimOrder.map(k => ({
        X: [1, 0, 0],
        Y: [0, -1, 0],
        Z: [0, 0, -1]
      })[config.dirs[k]]);
      plan.gaps = config.gaps;
    }
    if (options.view === "explode") plan.gaps = vShape.map((_, k) => (plan.gaps?.[k] ?? 0) + 1.8);
    const axes = computeAxisBasis(vShape, plan),
      positions = new Float32Array(3 * items.length);
    let min = [Infinity, Infinity, Infinity],
      max = min.map(x => -x);
    items.forEach(v => {
      const p = [0, 0, 0];
      v.c.forEach((a, k) => axes[k].vec.forEach((delta, j) => p[j] += a * delta));
      v.pos = p;
      p.forEach((a, k) => {
        min[k] = Math.min(min[k], a);
        max[k] = Math.max(max[k], a);
      });
    });
    if (!items.length) min = max = [0, 0, 0];
    const center = vec(min, max).map(v => v / 2),
      delta = vec(origin, center, -1);
    items.forEach((v, j) => {
      v.pos = vec(v.pos, delta);
      positions.set(v.pos, 3 * j);
    });
    min = vec(min, delta).map(v => v - .55);
    max = vec(max, delta).map(v => v + .55);
    return {
      min,
      max,
      axes,
      center: origin,
      size: vec(max, min, -1),
      positions,
      items,
      shape,
      count: items.length,
      vShape: plan.vShape,
      filtered,
      factorTag: plan.tag
    };
  }

  // One cache per trace, never keyed by numerical value. Layout changes invalidate geometry only.
  const cache = new WeakMap();

  const toNum = v => typeof v === "boolean" ? Number(v) : typeof v === "number" ? v : v === "-inf" ? -Infinity : v === "inf" ? Infinity : (v && typeof v === "object" && "re" in v) ? Number(v.re) : NaN;
  const badgeFmt = v => (typeof v === "number" && !Number.isInteger(v) && Number.isFinite(v)) ? String(+v.toPrecision(3)) : L.fmt(v);
  const opGlyph = n => ({ add: "+", sub: "−", mul: "×", div: "÷", true_divide: "÷", pow: "^", neg: "−", abs: "|x|", exp: "eˣ", exp2: "2ˣ", log: "ln", log2: "log₂", log10: "log₁₀", sqrt: "√", rsqrt: "1/√", relu: "ReLU", gelu: "GELU", silu: "SiLU", sigmoid: "σ", tanh: "tanh", erf: "erf", glu: "GLU", where: "?:", clamp: "clamp", eq: "==", ne: "≠", gt: ">", ge: "≥", lt: "<", le: "≤" }[n] || n);

  function addComputeBox(boxes, minX, maxX, minY, maxY, minZ, maxZ, color, minor = true) {
    boxes.push({ min: [minX, minY, minZ], max: [maxX, maxY, maxZ], color, minor });
  }

  function makeLane(layouts, ids, T, anchorX, vGap = 2.4) {
    const offsets = new Array(ids.length);
    if (!ids.length) return offsets;
    const totalH = layouts.reduce((s, l) => s + l.size[1], 0) + vGap * Math.max(0, layouts.length - 1);
    let cy = totalH * 0.5;
    for (let k = 0; k < ids.length; k++) {
      const l = layouts[k];
      const yMid = cy - l.size[1] * 0.5;
      offsets[k] = [anchorX, yMid, 0];
      cy -= l.size[1] + vGap;
    }
    return offsets;
  }

  function prepare(trace, opIndex, opts) {
    const T = trace.tensors,
      op = trace.ops[opIndex],
      sel = opts.selection;
    const focus = opts.view === "solo" || opts.view === "storage" || opts.view === "gradient";
    let ids = focus && sel ? [sel.id] : op ? [...new Set([...op.inputs, ...op.outputs])] : Object.keys(T);
    if (opts.view === "gradient" && sel) ids.push(...[T[sel.id].grad_id, ...T[sel.id].incoming_grads ?? []]
      .filter(Boolean));
    const hidden = Math.max(0, ids.length - 24);
    ids = [...new Set(ids)];
    if (ids.length > 24) {
      const start = Math.max(0, Math.min(ids.length - 24, ids.indexOf(sel?.id) - 12));
      ids = ids.slice(start, start + 24);
    }
    const limit = Math.max(1, Math.floor((opts.budget ?? 3000) / Math.max(1, ids.length)));
    const boxes = [],
      base = [],
      lookup = new Map(),
      links = [],
      out = [],
      inList = [],
      groups = new Map();
    const layouts = ids.map(id => layoutTensor(T[id], [0, 0, 0], opts.getFactorMode?.(id) ?? opts.factorMode, {
      view: opts.view,
      selection: sel,
      limit,
      config: opts.configs?.[id]
    }));

    const kind = op?.ir?.kind;
    const move = ["map", "assemble"].includes(kind);
    const twoLane = op && !focus && kind !== "opaque" && op.inputs.length >= 1 && op.outputs.length >= 1;
    const deltas = new Array(ids.length);
    let computeX = 0;

    if (twoLane) {
      const inIndices = [], outIndices = [];
      ids.forEach((id, idx) => (op.outputs.includes(id) ? outIndices : inIndices).push(idx));
      const inLayouts = inIndices.map(i => layouts[i]);
      const outLayouts = outIndices.map(i => layouts[i]);
      const maxInW = Math.max(1.2, ...inLayouts.map(l => l.size[0]));
      const maxOutW = Math.max(1.2, ...outLayouts.map(l => l.size[0]));
      const computeGap = move ? 4.4 : 6.4;
      const inCenterX = -computeGap * 0.5 - maxInW * 0.5;
      const outCenterX = computeGap * 0.5 + maxOutW * 0.5;
      computeX = 0;
      const inPos = makeLane(inLayouts, inIndices, T, inCenterX, 2.2);
      const outPos = makeLane(outLayouts, outIndices, T, outCenterX, 2.2);
      inIndices.forEach((idx, k) => { deltas[idx] = inPos[k]; });
      outIndices.forEach((idx, k) => { deltas[idx] = outPos[k]; });
    } else {
      let cursor = -layouts.reduce((v, l) => v + l.size[0] + 3.2, 0) / 2 + 1.6;
      ids.forEach((_, idx) => {
        deltas[idx] = [cursor + layouts[idx].size[0] / 2, 0, 0];
        cursor += layouts[idx].size[0] + 3.2;
      });
    }

    let limited = !!hidden;
    ids.forEach((id, index) => {
      const y = T[id],
        l = layouts[index],
        isOut = !!op?.outputs.includes(id) && !focus;
      const delta = deltas[index];
      const color = isOut ? outColor : dimColor;
      const samples = y.sampled || l.count < l.filtered;
      limited ||= samples;
      const tag = opts.view === "storage" ? y.storage_id : "[" + l.vShape.join("×") + "]";
      boxes.push({
        min: vec(l.min, delta),
        max: vec(l.max, delta),
        center: delta,
        tensorId: id,
        label: (isOut ? "→ " : "") + (y.name || id),
        color,
        sublabel: (tag ?? "no storage") + (samples ? " · " + l.count + " shown" : y.unknown ? " · ?" : "")
      });
      const max = opts.component === "phase" ? Math.PI : Math.max(Math.abs(y.stats?.min ?? 0), Math.abs(y.stats?.max ?? 0), 1e-9);
      for (const item of l.items) {
        const value = G.value(y, item.i),
          v = component(value, opts.component);
        const selected = sel?.id === id && sel.i === item.i;
        const instance = {
          tensorId: id,
          tensorName: y.name || id,
          flatIdx: item.i,
          shape: y.shape,
          pos: vec(item.pos, delta),
          scale: [1, 1, 1],
          alpha: 1,
          highlight: selected ? 1 : 0,
          value,
          text: typeof value === "object" && value !== null ? L.fmt(v) : L.fmt(value),
          color: Number.isFinite(v) ? valueToColor(v, -max, max, opts.palette) : [.56, .36, .72]
        };
        if (l.axes.length > 3 && groups.size < 64) {
          const key = id + "/" + item.c.slice(0, -3).join();
          const group = groups.get(key) ?? {
            min: instance.pos.map(x => x - .63),
            max: instance.pos.map(x => x + .63),
            color,
            minor: true
          };
          instance.pos.forEach((x, j) => {
            group.min[j] = Math.min(group.min[j], x - .63);
            group.max[j] = Math.max(group.max[j], x + .63);
          });
          groups.set(key, group);
        }
        lookup.set(id + ":" + item.i, base.length);
        if (isOut) out.push(base.length);
        else inList.push(base.length);
        base.push(instance);
      }
    });
    boxes.push(...groups.values());

    let capped = false;
    let pathNote = "";
    let activeOutIdx = null;
    let activeDep = null;
    let activeTarget = null;
    const targetLinks = [];

    if (op && !focus && kind && kind !== "opaque" && kind !== "source") {
      const explicitTargets = opts.scope === "all" ? [] : out.filter(j => {
        const v = base[j],
          width = Math.max(1, v.shape.at(-1) ?? 1);
        return v.highlight || (opts.scope === "group" && sel?.id === v.tensorId && Math.floor(sel.i / width) === Math.floor(v.flatIdx / width));
      });
      // If user clicked an input voxel (not an output), find first consumer output element for focus
      let matchedOut = null;
      if (opts.scope !== "all" && !explicitTargets.length && sel && !op.outputs.includes(sel.id)) {
        for (const j of out.slice(0, 64)) {
          const dst = base[j];
          const probe = L.inspect(trace, dst.tensorId, dst.flatIdx, 128);
          if (probe.parents.some(p => p.id === sel.id && p.i === sel.i)) {
            matchedOut = j;
            break;
          }
        }
      }
      const anchorIdx = explicitTargets[0] ?? matchedOut ?? out[0] ?? null;
      let chosen;
      if (move) {
        chosen = out;
      } else if (explicitTargets.length) {
        chosen = explicitTargets;
      } else if (opts.scope === "all") {
        chosen = out.slice(0, 32);
        if (chosen.length < out.length) capped = true;
      } else if (opts.scope === "group" && anchorIdx != null) {
        const v0 = base[anchorIdx], width = Math.max(1, v0.shape.at(-1) ?? 1);
        chosen = out.filter(j => base[j].tensorId === v0.tensorId && Math.floor(base[j].flatIdx / width) === Math.floor(v0.flatIdx / width));
      } else {
        chosen = anchorIdx != null ? [anchorIdx] : [];
      }

      activeOutIdx = anchorIdx;
      if (activeOutIdx != null) {
        const dst = base[activeOutIdx];
        activeDep = L.inspect(trace, dst.tensorId, dst.flatIdx, 256);
        activeTarget = { id: dst.tensorId, i: dst.flatIdx, tensorName: dst.tensorName, c: G.coords(dst.flatIdx, T[dst.tensorId].shape) };
        base[activeOutIdx].highlight = Math.max(base[activeOutIdx].highlight, 0.88);
      }

      pathNote = move ? "Index map" : opts.scope === "all" ? "All outputs" : chosen.length === 1 ? "Scalar breakdown" : chosen.length + " targets";
      for (const j of chosen) {
        const dst = base[j];
        const dep = (j === activeOutIdx && activeDep) ? activeDep : L.inspect(trace, dst.tensorId, dst.flatIdx, move ? 4 : 256);
        if (dep.truncated) capped = true;
        for (const p of dep.parents) {
          const k = lookup.get(p.id + ":" + p.i);
          if (k === undefined) {
            capped = true;
            continue;
          }
          if (links.length >= 256 && !move) {
            capped = true;
            break;
          }
          const linkObj = { k, j, move: move && dep.parents.length === 1, role: p.role, parent: p };
          links.push(linkObj);
          if (j === activeOutIdx) targetLinks.push(linkObj);
        }
        if (links.length >= 256 && !move) break;
      }
      // Always inspect targetLinks cleanly for activeOutIdx even if move
      if (activeOutIdx != null && !targetLinks.length && activeDep) {
        for (const p of activeDep.parents) {
          const k = lookup.get(p.id + ":" + p.i);
          if (k !== undefined) targetLinks.push({ k, j: activeOutIdx, move: false, role: p.role, parent: p });
        }
      }
    }

    if (opts.view === "gradient" && sel) {
      for (const id of ids.slice(1)) {
        const k = lookup.get(sel.id + ":" + sel.i),
          j = lookup.get(id + ":" + sel.i);
        if (k != null && j != null) links.push({ k, j, role: "gradient" });
      }
    }

    const writeCounts = new Map();
    if (["scatter", "backscatter"].includes(kind)) {
      for (const l of links) {
        if (l.role === "write" || l.role === "incoming") writeCounts.set(l.j, (writeCounts.get(l.j) ?? 0) + 1);
      }
    }
    const collisions = new Set([...writeCounts.entries()].filter(([, cnt]) => cnt > 1).map(([j]) => j));

    if (kind === "opaque") pathNote = "Observed tensors only";
    else if (opts.view === "storage") pathNote = "Sorted slots · aliases stacked";
    else if (opts.view === "gradient") pathNote = links.length ? "Observed gradient" : "No matching gradient";
    else if (op?.writes?.length) pathNote = (pathNote ? pathNote + " · " : "") + "in-place write";
    else if (op?.ir?.aliases?.length) pathNote = (pathNote ? pathNote + " · " : "") + "zero-copy alias";

    return {
      boxes,
      base,
      links,
      targetLinks,
      collisions,
      limited,
      capped,
      hidden,
      out,
      inList,
      kind,
      move,
      focus,
      op,
      computeX,
      activeOutIdx,
      activeDep,
      activeTarget,
      pathNote
    };
  }

  function pushCarrier(instances, baseCount, template, pos, color, badge, alpha = 0.92, scale = [0.62, 0.62, 0.62]) {
    if (instances.length >= baseCount + 140) return null;
    const item = {
      ...template,
      tensorId: "__stage_fx__",
      ghost: true,
      pos: pos.slice(),
      color,
      alpha,
      scale,
      highlight: 0.72,
      showText: Boolean(badge),
      badge
    };
    instances.push(item);
    return item;
  }

  function stageMoveAnimation(prep, instances, beams, annotations, boxes, t, u) {
    const { base, out, links, activeOutIdx, activeTarget, op } = prep;
    const reveal = smoothstep(0.68, 0.98, t);
    for (const j of out) {
      const v = instances[j];
      v.alpha = 0.12 + 0.88 * reveal;
      v.scale = [0.8 + 0.2 * reveal, 0.8 + 0.2 * reveal, 0.8 + 0.2 * reveal];
    }
    const fly = easeInOutCubic(smoothstep(0.05, 0.88, t));
    const isAlias = Boolean(op?.ir?.aliases?.length);
    let stepText = "";
    for (let idx = 0; idx < links.length; idx++) {
      const { k, j } = links[idx];
      const src = instances[k], dst = instances[j];
      const isFocus = j === activeOutIdx;
      const mid = [(src.pos[0] + dst.pos[0]) * 0.5, Math.max(src.pos[1], dst.pos[1]) + (isFocus ? 1.65 : 0.75 + (idx % 3) * 0.18), (src.pos[2] + dst.pos[2]) * 0.5];
      if (isFocus && beams.length < 4) {
        beams.push({
          from: src.pos,
          to: dst.pos,
          via: mid,
          arrow: true,
          color: gold,
          alpha: 0.9
        });
        stepText = `${isAlias ? "alias" : "move"} [${G.coords(src.flatIdx, src.shape).join(",")}] → [${activeTarget ? activeTarget.c.join(",") : "?"}] = ${badgeFmt(toNum(src.value))}`;
      }
      src.highlight = Math.max(src.highlight, isFocus ? 0.95 : 0.22 * Math.sin(t * Math.PI));
      const oneMinus = 1 - fly;
      const arcPos = [
        oneMinus * oneMinus * src.pos[0] + 2 * oneMinus * fly * mid[0] + fly * fly * dst.pos[0],
        oneMinus * oneMinus * src.pos[1] + 2 * oneMinus * fly * mid[1] + fly * fly * dst.pos[1],
        oneMinus * oneMinus * src.pos[2] + 2 * oneMinus * fly * mid[2] + fly * fly * dst.pos[2],
      ];
      if (isFocus || idx < 48) {
        pushCarrier(instances, base.length, src, arcPos, isFocus ? gold : src.color, isFocus ? badgeFmt(toNum(src.value)) : null, isFocus ? 0.96 : 0.78, isFocus ? [0.78, 0.78, 0.78] : [0.68, 0.68, 0.68]);
      }
    }
    return stepText;
  }

  function stageBroadcastOverlay(trace, prep, instances, beams, t, factorMode) {
    const { op, base, computeX } = prep;
    const bcast = op?.attrs?.broadcast;
    const isExpand = op?.op_name === "expand" || op?.op_name === "expand_as" || op?.op_name === "broadcast_to";
    if (!(bcast?.has_broadcast || isExpand) || t >= 0.62) return;
    const outId = op.outputs[0], outSnap = trace.tensors[outId];
    if (!outSnap) return;
    const fade = (1 - smoothstep(0.42, 0.62, t)) * smoothstep(0.0, 0.12, t);
    const expandU = easeInOutCubic(smoothstep(0.02, 0.36, t));
    const operands = bcast?.operands?.filter(o => o.broadcast_dims?.length) || (isExpand ? [{ tensor_id: op.inputs[0], input_shape: trace.tensors[op.inputs[0]]?.shape }] : []);
    let shownAny = false;
    for (const opnd of operands.slice(0, 2)) {
      const srcBox = prep.boxes.find(b => b.tensorId === opnd.tensor_id);
      const srcSnap = trace.tensors[opnd.tensor_id];
      if (!srcBox || !srcSnap || outSnap.values.length > 64) continue;
      const ghostOrigin = [lerp(srcBox.center[0], computeX, expandU * 0.42), srcBox.center[1], srcBox.center[2] + 0.5];
      const layout = layoutTensor(outSnap, ghostOrigin, factorMode);
      for (const item of layout.items) {
        const srcCoords = item.logical.map((v, k) => {
          const offsetK = item.logical.length - srcSnap.shape.length;
          const sk = k - offsetK;
          if (sk < 0) return null;
          return srcSnap.shape[sk] === 1 ? 0 : v;
        }).filter(v => v !== null);
        const srcFlat = G.flat(srcCoords, srcSnap.shape);
        const srcVal = G.value(srcSnap, srcFlat);
        const srcInst = base.find(v => v.tensorId === srcSnap.id && v.flatIdx === srcFlat);
        const pos = srcInst ? srcInst.pos.map((v, m) => lerp(v, item.pos[m], expandU)) : item.pos;
        if (instances.length < base.length + 140) {
          instances.push({
            tensorId: "__stage_fx__",
            ghost: true,
            pos,
            color: dimColor,
            alpha: 0.38 * Math.max(0.25, fade),
            scale: [0.68, 0.68, 0.68],
            highlight: 0.3,
            value: srcVal,
            text: L.fmt(srcVal)
          });
          shownAny = true;
        }
      }
    }
    if (!shownAny && prep.links.length) {
      for (const link of prep.links.slice(0, 24)) {
        const src = instances[link.k], dst = instances[link.j];
        if (instances.length < base.length + 140) {
          instances.push({
            ...src,
            tensorId: "__stage_fx__",
            ghost: true,
            pos: src.pos.map((v, m) => lerp(v, dst.pos[m], expandU * 0.45)),
            color: dimColor,
            alpha: 0.38 * Math.max(0.25, fade),
            scale: [0.74, 0.74, 0.74],
            highlight: 0.3
          });
        }
      }
    }
  }

  function stageContractOrWindowSumProduct(prep, instances, beams, t) {
    const { base, targetLinks, activeOutIdx, computeX, kind, op } = prep;
    if (activeOutIdx == null) return false;
    const dst = instances[activeOutIdx];
    const terms = [];
    if (kind === "contract") {
      const byFactor = new Map();
      for (const l of targetLinks) {
        if (l.role.startsWith("factor ")) {
          const stepIdx = +l.role.split(" ")[1];
          if (!byFactor.has(stepIdx)) byFactor.set(stepIdx, []);
          byFactor.get(stepIdx).push(l);
        }
      }
      const keys = [...byFactor.keys()].sort((a, b) => a - b);
      for (const k of keys) {
        const pair = byFactor.get(k);
        if (pair.length >= 2) terms.push({ a: instances[pair[0].k], b: instances[pair[1].k], k });
        else if (pair.length === 1) terms.push({ a: instances[pair[0].k], b: null, k });
      }
    } else if (kind === "window" && op.op_name === "convolution") {
      const inputs = targetLinks.filter(l => l.role === "input").map(l => instances[l.k]);
      const weights = targetLinks.filter(l => l.role === "weight").map(l => instances[l.k]);
      const count = Math.min(inputs.length, weights.length);
      for (let k = 0; k < count; k++) terms.push({ a: inputs[k], b: weights[k], k });
    }
    if (!terms.length) return false;

    const biasLink = targetLinks.find(l => l.role === "bias");
    let runningSum = 0;
    const allProducts = terms.map(term => {
      const av = toNum(term.a.value), bv = term.b ? toNum(term.b.value) : 1;
      const prod = av * bv;
      runningSum += prod;
      return { ...term, av, bv, prod, acc: runningSum };
    });
    const displayed = terms.length <= 8 ? allProducts : [...allProducts.slice(0, 6), ...allProducts.slice(-2)];
    const N = displayed.length;
    const biasVal = biasLink ? toNum(instances[biasLink.k].value) : 0;
    const finalTotal = runningSum + biasVal;

    // Conv2D: align kernel weights directly in front of the receptive field patch!
    if (kind === "window" && op.op_name === "convolution") {
      const liftU = easeInOutCubic(smoothstep(0.0, 0.25, t));
      const mulPhase = smoothstep(0.25, 0.62, t) * N;
      const activeMul = Math.min(N - 1, Math.floor(mulPhase));
      const collapseU = easeInOutCubic(smoothstep(0.62, 0.86, t));
      const sendU = easeInOutCubic(smoothstep(0.84, 0.985, t));
      let center = [0, 0, 0];
      displayed.forEach(r => { center[0] += r.a.pos[0]; center[1] += r.a.pos[1]; center[2] += r.a.pos[2]; });
      center = center.map(v => v / N + 0);
      center[2] += 1.25;

      if (t < 0.86) {
        displayed.forEach((row, idx) => {
          row.a.highlight = Math.max(row.a.highlight, 0.65);
          if (row.b) row.b.highlight = Math.max(row.b.highlight, 0.65);
          const patchPos = [row.a.pos[0], row.a.pos[1], row.a.pos[2] + 1.05 * liftU];
          const wStart = row.b ? row.b.pos : patchPos;
          const wHover = wStart.map((v, m) => lerp(v, patchPos[m], liftU));
          if (t < 0.26) {
            pushCarrier(instances, base.length, row.b || row.a, wHover, [0.38, 0.78, 1.0], null, 0.85, [0.62, 0.62, 0.62]);
          } else if (t < 0.64) {
            const isCur = idx === activeMul;
            const fused = idx < activeMul || (isCur && (mulPhase - activeMul) > 0.45);
            const p = lerp(0, 1, collapseU);
            const curPos = patchPos.map((v, m) => lerp(v, center[m], p));
            pushCarrier(instances, base.length, row.a, curPos, fused ? gold : dimColor, isCur ? `${badgeFmt(row.av)}×${badgeFmt(row.bv)}=${badgeFmt(row.prod)}` : null, isCur ? 0.98 : 0.75, isCur ? [0.76, 0.76, 0.76] : [0.58, 0.58, 0.58]);
          } else {
            const pPos = patchPos.map((v, m) => lerp(v, center[m], collapseU));
            if (collapseU < 0.85) {
              pushCarrier(instances, base.length, row.a, pPos, gold, null, 0.8 * (1 - collapseU), [0.55, 0.55, 0.55]);
            }
          }
        });
      }
      if (t >= 0.62) {
        const flyPos = center.map((v, m) => lerp(v, dst.pos[m], sendU));
        pushCarrier(instances, base.length, dst, flyPos, outColor, `Σ ${badgeFmt(finalTotal)}`, 0.96, [0.78, 0.78, 0.78]);
        if (sendU > 0.05 && beams.length < 4) {
          beams.push({ from: center, to: dst.pos, via: [(center[0] + dst.pos[0]) * 0.5, Math.max(center[1], dst.pos[1]) + 1.4, (center[2] + dst.pos[2]) * 0.5], arrow: true, color: outColor, alpha: 0.9 });
        }
      }
      const r = displayed[Math.max(0, activeMul)];
      return t < 0.25 ? `Hover kernel onto ${N}-cell receptive field` : t < 0.62 ? `patch k=${r.k}: ${badgeFmt(r.av)} × ${badgeFmt(r.bv)} = ${badgeFmt(r.prod)}` : `Σ patch${biasLink ? " + bias" : ""} = ${badgeFmt(finalTotal)}`;
    }

    // Matmul / Einsum / Linear: align row beside col -> collide pairs into products -> fold sum into output!
    const stepY = 1.24;
    const topY = ((N - 1) * stepY) * 0.5;
    const alignU = easeInOutCubic(smoothstep(0.0, 0.26, t));
    const mulPhase = smoothstep(0.26, 0.60, t) * N;
    const activeMul = Math.min(N - 1, Math.floor(mulPhase));
    const sumPhase = smoothstep(0.60, 0.86, t) * N;
    const activeSum = Math.min(N - 1, Math.floor(sumPhase));
    const sendU = easeInOutCubic(smoothstep(0.85, 0.985, t));

    const midRowY = idx => topY - idx * stepY;

    if (t < 0.26) {
      // Stage 0: slide Row of A and Col of B seamlessly side-by-side in front of output!
      displayed.forEach((row, idx) => {
        const ry = midRowY(idx);
        const pA = [computeX - 0.72, ry, 0], pB = [computeX + 0.72, ry, 0];
        row.a.highlight = 0.85;
        if (row.b) row.b.highlight = 0.85;
        const posA = row.a.pos.map((v, m) => lerp(v, pA[m], alignU));
        pushCarrier(instances, base.length, row.a, posA, dimColor, alignU > 0.55 ? badgeFmt(row.av) : null, 0.92, [0.62, 0.62, 0.62]);
        if (row.b) {
          const posB = row.b.pos.map((v, m) => lerp(v, pB[m], alignU));
          pushCarrier(instances, base.length, row.b, posB, [0.38, 0.78, 1.0], alignU > 0.55 ? badgeFmt(row.bv) : null, 0.92, [0.62, 0.62, 0.62]);
        }
      });
      return `Align row × col (${terms.length} pairs)`;
    }

    if (t < 0.60) {
      // Stage 1: Each pair (a_k, b_k) smoothly collides inward at computeX into product p_k!
      displayed.forEach((row, idx) => {
        const ry = midRowY(idx);
        row.a.highlight = idx === activeMul ? 1.0 : 0.45;
        if (row.b) row.b.highlight = idx === activeMul ? 1.0 : 0.45;
        if (idx < activeMul) {
          pushCarrier(instances, base.length, row.a, [computeX, ry, 0], gold, `× ${badgeFmt(row.prod)}`, 0.88, [0.64, 0.64, 0.64]);
        } else if (idx === activeMul) {
          const subT = easeInOutCubic(Math.max(0, Math.min(1, mulPhase - activeMul)));
          if (subT < 0.55) {
            const kIn = subT / 0.55;
            const posA = [lerp(computeX - 0.72, computeX, kIn), ry, 0];
            const posB = [lerp(computeX + 0.72, computeX, kIn), ry, 0];
            pushCarrier(instances, base.length, row.a, posA, dimColor, badgeFmt(row.av), 0.96, [0.64, 0.64, 0.64]);
            if (row.b) pushCarrier(instances, base.length, row.b, posB, [0.38, 0.78, 1.0], badgeFmt(row.bv), 0.96, [0.64, 0.64, 0.64]);
          } else {
            const pop = 0.74 + 0.14 * Math.sin(((subT - 0.55) / 0.45) * Math.PI);
            pushCarrier(instances, base.length, row.a, [computeX, ry, 0], gold, `${badgeFmt(row.av)}×${badgeFmt(row.bv)}=${badgeFmt(row.prod)}`, 0.98, [pop, pop, pop]);
          }
        } else {
          pushCarrier(instances, base.length, row.a, [computeX - 0.72, ry, 0], dimColor, badgeFmt(row.av), 0.55, [0.54, 0.54, 0.54]);
          if (row.b) pushCarrier(instances, base.length, row.b, [computeX + 0.72, ry, 0], [0.38, 0.78, 1.0], badgeFmt(row.bv), 0.55, [0.54, 0.54, 0.54]);
        }
      });
      const r = displayed[activeMul];
      return `k=${r.k}: ${badgeFmt(r.av)} × ${badgeFmt(r.bv)} = ${badgeFmt(r.prod)}`;
    }

    // Stage 2: Accumulator voxel sweeps downward absorbing products one by one, then flies to dst!
    const sweepSub = Math.max(0, Math.min(1, sumPhase - activeSum));
    const curY = activeSum < N - 1 && t < 0.85
      ? lerp(midRowY(activeSum), midRowY(activeSum + 1), easeInOutCubic(sweepSub) * 0.2)
      : midRowY(N - 1);
    const curRow = displayed[activeSum];
    const startAccPos = [computeX, midRowY(N - 1), 0];
    const accPos = t < 0.85 ? [computeX, curY, 0] : startAccPos.map((v, m) => lerp(v, dst.pos[m], sendU));

    if (t < 0.85) {
      for (let idx = activeSum + 1; idx < N; idx++) {
        const row = displayed[idx];
        pushCarrier(instances, base.length, row.a, [computeX, midRowY(idx), 0], gold, badgeFmt(row.prod), 0.85, [0.60, 0.60, 0.60]);
      }
      if (biasLink) {
        const bInst = instances[biasLink.k];
        bInst.highlight = 0.75;
        const bDest = [computeX, midRowY(N - 1) - 1.15, 0];
        const bPos = bInst.pos.map((v, m) => lerp(v, bDest[m], Math.min(1, smoothstep(0.60, 0.80, t))));
        pushCarrier(instances, base.length, bInst, bPos, [1, 0.55, 0.25], `+b ${badgeFmt(biasVal)}`, 0.9, [0.58, 0.58, 0.58]);
      }
    } else if (beams.length < 4) {
      beams.push({ from: startAccPos, to: dst.pos, via: [(startAccPos[0] + dst.pos[0]) * 0.5, Math.max(startAccPos[1], dst.pos[1]) + 1.1, 0], arrow: true, color: outColor, alpha: 0.92 });
    }

    const shownSum = t >= 0.83 ? finalTotal : curRow.acc;
    pushCarrier(instances, base.length, dst, accPos, outColor, `Σ ${badgeFmt(shownSum)}`, 0.98, [0.78, 0.78, 0.78]);
    const prevAcc = activeSum > 0 ? displayed[activeSum - 1].acc : 0;
    return activeSum === 0
      ? `Σ start = ${badgeFmt(curRow.prod)}`
      : t >= 0.83 && biasLink
      ? `Σ ${badgeFmt(runningSum)} + bias ${badgeFmt(biasVal)} = ${badgeFmt(finalTotal)}`
      : `Σ = ${badgeFmt(prevAcc)} + ${badgeFmt(curRow.prod)} = ${badgeFmt(curRow.acc)}`;
  }

  function stagePointArithmetic(prep, instances, beams, t) {
    const { base, out, targetLinks, activeOutIdx, activeDep, computeX, op } = prep;
    if (activeOutIdx == null || !targetLinks.length) return false;
    const dst = instances[activeOutIdx];
    const inputs = targetLinks.slice(0, 3);
    const n = op.op_name;
    const sym = opGlyph(n);
    const resVal = activeDep && Number.isFinite(activeDep.calculated) ? activeDep.calculated : toNum(dst.value);

    // Unary ops (1 input, not glu): smooth morph wave directly from input to output!
    if (inputs.length === 1 && n !== "glu") {
      const waveU = easeInOutCubic(smoothstep(0.06, 0.92, t));
      const { k } = inputs[0];
      const src = instances[k];
      src.highlight = 0.9;
      const mid = [(src.pos[0] + dst.pos[0]) * 0.5, Math.max(src.pos[1], dst.pos[1]) + 1.0, (src.pos[2] + dst.pos[2]) * 0.5];
      const oneMinus = 1 - waveU;
      const pos = [
        oneMinus * oneMinus * src.pos[0] + 2 * oneMinus * waveU * mid[0] + waveU * waveU * dst.pos[0],
        oneMinus * oneMinus * src.pos[1] + 2 * oneMinus * waveU * mid[1] + waveU * waveU * dst.pos[1],
        oneMinus * oneMinus * src.pos[2] + 2 * oneMinus * waveU * mid[2] + waveU * waveU * dst.pos[2],
      ];
      const morphed = waveU >= 0.48;
      const label = morphed ? `${sym}=${badgeFmt(resVal)}` : badgeFmt(toNum(src.value));
      pushCarrier(instances, base.length, morphed ? dst : src, pos, morphed ? outColor : gold, label, 0.96, [0.76, 0.76, 0.76]);
      if (beams.length < 4) beams.push({ from: src.pos, to: dst.pos, via: mid, arrow: true, color: morphed ? outColor : gold, alpha: 0.85 });
      return `${sym}(${badgeFmt(toNum(src.value))}) = ${badgeFmt(resVal)}`;
    }

    // Binary / Ternary ops: operands smoothly glide inward to collide at computeX -> fuse into result -> land in dst!
    const gatherU = easeInOutCubic(smoothstep(0.04, 0.40, t));
    const fuseU = easeInOutCubic(smoothstep(0.40, 0.64, t));
    const sendU = easeInOutCubic(smoothstep(0.64, 0.96, t));
    const pCenter = [computeX, 0, 0];

    if (t < 0.58) {
      inputs.forEach((l, idx) => {
        const src = instances[l.k];
        src.highlight = 0.9;
        const spreadY = inputs.length === 2 ? (idx === 0 ? 0.68 : -0.68) : (1 - idx) * 0.9;
        const pHold = [computeX, spreadY, 0];
        const pos = t < 0.40 ? src.pos.map((v, m) => lerp(v, pHold[m], gatherU)) : pHold.map((v, m) => lerp(v, pCenter[m], fuseU));
        pushCarrier(instances, base.length, src, pos, l.role === "condition" || l.role === "mask" ? [0.8, 0.5, 1] : dimColor, badgeFmt(toNum(src.value)), 0.94, [0.66, 0.66, 0.66]);
      });
    }
    if (t >= 0.50) {
      const flyPos = pCenter.map((v, m) => lerp(v, dst.pos[m], sendU));
      pushCarrier(instances, base.length, dst, flyPos, outColor, `${sym} = ${badgeFmt(resVal)}`, 0.98, [0.78, 0.78, 0.78]);
      if (sendU > 0.05 && beams.length < 4) {
        beams.push({ from: pCenter, to: dst.pos, via: [(computeX + dst.pos[0]) * 0.5, dst.pos[1] + 0.9, 0], arrow: true, color: outColor, alpha: 0.9 });
      }
    }
    return activeDep ? `${activeDep.formula} = ${badgeFmt(resVal)}` : `${sym} = ${badgeFmt(resVal)}`;
  }

  function stageReduceSoftmaxNormScan(prep, instances, beams, t) {
    const { base, targetLinks, activeOutIdx, activeDep, computeX, kind, op } = prep;
    if (activeOutIdx == null || !targetLinks.length) return false;
    const dst = instances[activeOutIdx];
    const items = targetLinks.filter(l => !["scale", "bias", "running mean", "running variance"].includes(l.role));
    const shown = items.length <= 8 ? items : [...items.slice(0, 6), ...items.slice(-2)];
    const N = shown.length;
    const n = op.op_name;

    if (kind === "softmax") {
      const vals = items.map(l => toNum(instances[l.k].value));
      const m = vals.length ? Math.max(...vals) : 0;
      const exps = vals.map(v => Math.exp(v - m));
      const sumExp = exps.reduce((a, b) => a + b, 0);
      const stage = Math.min(4, Math.floor(t * 5));
      const stepX = 1.35, startX = computeX - ((N - 1) * stepX) * 0.5;
      const pullU = easeInOutCubic(smoothstep(0.0, 0.16, t));
      const sendU = easeInOutCubic(smoothstep(0.80, 0.98, t));

      shown.forEach((l, idx) => {
        const src = instances[l.k];
        const v = toNum(src.value);
        const isMax = Math.abs(v - m) < 1e-7;
        src.highlight = Math.max(src.highlight, stage === 0 && isMax ? 1.0 : 0.65);
        const rowSlot = [startX + idx * stepX, 0.5, 1.35];
        const basePos = t < 0.16 ? src.pos.map((x0, q) => lerp(x0, rowSlot[q], pullU)) : rowSlot;
        const pos = t >= 0.80 && l.k === targetLinks.find(x => Math.abs(toNum(instances[x.k].value) - toNum(dst.value)) >= 0)?.k
          ? basePos : basePos;
        let badge = badgeFmt(v), col = dimColor, sc = [0.64, 0.64, 0.64];
        if (stage === 0 && isMax) { col = gold; badge = `max ${badgeFmt(m)}`; sc = [0.78, 0.78, 0.78]; }
        else if (stage === 1) { badge = badgeFmt(v - m); col = gold; }
        else if (stage === 2) { const ev = Math.exp(v - m); badge = `e:${badgeFmt(ev)}`; col = [1, 0.45, 0.72]; const kS = Math.max(0.45, Math.min(0.92, 0.5 + 0.4 * (ev / Math.max(sumExp, 1e-5)))); sc = [kS, kS, kS]; }
        else if (stage === 3) { badge = `÷${badgeFmt(sumExp)}`; col = [1, 0.35, 0.65]; }
        else if (stage >= 4) { const prob = Math.exp(v - m) / Math.max(sumExp, 1e-9); badge = badgeFmt(prob); col = outColor; }
        pushCarrier(instances, base.length, src, t >= 0.82 && Math.abs(Math.exp(v - m) / Math.max(sumExp, 1e-9) - toNum(dst.value)) < 1e-4 ? basePos.map((x0, q) => lerp(x0, dst.pos[q], sendU)) : pos, col, badge, 0.94, sc);
      });
      if (stage === 3) {
        pushCarrier(instances, base.length, dst, [computeX, -1.1, 1.35], [1, 0.3, 0.6], `Σexp = ${badgeFmt(sumExp)}`, 0.98, [0.78, 0.78, 0.78]);
      }
      return [`find row max = ${badgeFmt(m)}`, `shift: x − ${badgeFmt(m)}`, `exp(x − m)`, `sum Σexp = ${badgeFmt(sumExp)}`, `normalize: exp ÷ ${badgeFmt(sumExp)} = ${badgeFmt(toNum(dst.value))}`][stage];
    }

    if (kind === "reduce" || kind === "normalize" || kind === "scan") {
      // Accumulation wave rolling through group elements
      const isMean = n === "mean" || n === "nanmean" || kind === "normalize";
      const isProd = n.includes("prod");
      const isMin = n.includes("min");
      const isMax = n.includes("max");
      const sym = isProd ? "Π" : isMin ? "min" : isMax ? "max" : "Σ";
      const vals = items.map(l => toNum(instances[l.k].value));
      let running = isProd ? 1 : isMin ? Infinity : isMax ? -Infinity : 0;
      const shownAccs = shown.map(l => {
        const v = toNum(instances[l.k].value);
        if (isProd) running *= v;
        else if (isMin) running = Math.min(running, v);
        else if (isMax) running = Math.max(running, v);
        else running += v;
        return running;
      });

      const sweep = smoothstep(0.08, 0.78, t) * (N - 1);
      const curIdx = Math.min(N - 1, Math.floor(sweep));
      const frac = sweep - curIdx;
      const sendU = easeInOutCubic(smoothstep(0.78, 0.98, t));

      shown.forEach((l, idx) => {
        const src = instances[l.k];
        if (idx > curIdx) {
          src.highlight = Math.max(src.highlight, idx === curIdx + 1 ? 0.9 : 0.55);
        } else {
          src.alpha = Math.min(src.alpha, 0.28);
        }
      });

      const p0 = instances[shown[curIdx].k].pos;
      const p1 = curIdx < N - 1 ? instances[shown[curIdx + 1].k].pos : p0;
      const rollPos = t < 0.78 ? p0.map((v, m) => lerp(v, p1[m], frac)) : p1.map((v, m) => lerp(v, dst.pos[m], sendU));
      const totalAll = vals.reduce((a, b) => isProd ? a * b : isMin ? Math.min(a, b) : isMax ? Math.max(a, b) : a + b, isProd ? 1 : isMin ? Infinity : isMax ? -Infinity : 0);
      const curVal = t >= 0.78 ? toNum(dst.value) : shownAccs[curIdx];
      const badge = t >= 0.78 && isMean
        ? (kind === "normalize" ? `(x−μ)/σ=${badgeFmt(curVal)}` : `÷${items.length}=${badgeFmt(curVal)}`)
        : `${sym} ${badgeFmt(curVal)}`;
      pushCarrier(instances, base.length, dst, [rollPos[0], rollPos[1] + 0.55 * Math.sin(frac * Math.PI), rollPos[2] + 0.65], t >= 0.78 ? outColor : gold, badge, 0.98, [0.78, 0.78, 0.78]);
      if (t >= 0.78 && beams.length < 4) beams.push({ from: p1, to: dst.pos, via: [(p1[0] + dst.pos[0]) * 0.5, Math.max(p1[1], dst.pos[1]) + 1.1, 0], arrow: true, color: outColor, alpha: 0.88 });
      return activeDep?.steps[Math.min((activeDep.steps.length || 1) - 1, Math.floor(t * (activeDep.steps.length || 1)))] || `${sym} = ${badgeFmt(t >= 0.78 ? toNum(dst.value) : totalAll)}`;
    }
    return false;
  }

  function buildOpScene(trace, opIndex, t, opts = {}) {
    const key = JSON.stringify([opIndex, opts.scope, trace.revision, opts.configs, opts.selection, opts.palette,
      opts.factorMode, opts.view, opts.component, opts.budget, opts.overrides
    ]);
    if (cache.get(trace)?.key !== key) cache.set(trace, {
      key,
      ...prepare(trace, opIndex, opts)
    });
    const prep = cache.get(trace);
    const {
      boxes: baseBoxes,
      base,
      links,
      targetLinks,
      collisions,
      limited,
      capped,
      hidden,
      out,
      inList,
      kind,
      move,
      focus,
      op,
      activeOutIdx,
      activeTarget,
      pathNote
    } = prep;
    const boxes = baseBoxes.slice(),
      instances = base.map(v => ({
        ...v,
        pos: v.pos.slice()
      })),
      beams = [],
      annotations = [];
    const u = easeInOutCubic(smoothstep(.10, .90, t)),
      stages = op?.ir?.stages ?? ["observed tensors"];
    const stage = Math.min(stages.length - 1, Math.floor(t * stages.length));
    const active = op && !focus && kind !== "opaque";
    const fxActive = active && t < 0.985;

    if (active && !move) {
      for (const j of out) {
        const v = instances[j],
          reveal = kind === "source" ? smoothstep(0, .8, t) : smoothstep(.62, .96, t);
        v.alpha = .2 + .8 * reveal;
        v.scale = Array(3).fill(.76 + .24 * reveal);
      }
    }

    // Broadcast expansion ghost plane overlay (clean sheet extrusion)
    if (fxActive) {
      stageBroadcastOverlay(trace, prep, instances, beams, t, opts.factorMode);
    }

    // Receptive field wireframe box for window (conv/pool) ops
    if (fxActive && kind === "window" && targetLinks.length) {
      const wMin = [Infinity, Infinity, Infinity], wMax = [-Infinity, -Infinity, -Infinity];
      let hasWin = false;
      for (const link of targetLinks) {
        if (["input", "winner", "candidate"].includes(link.role)) {
          hasWin = true;
          const p = instances[link.k].pos;
          for (let m = 0; m < 3; m++) {
            wMin[m] = Math.min(wMin[m], p[m] - .58);
            wMax[m] = Math.max(wMax[m], p[m] + .58);
          }
        }
      }
      if (hasWin) boxes.push({ min: wMin, max: wMax, color: gold, minor: true });
    }

    let handledExplicit = false;
    let activeStep = "";
    if (fxActive) {
      if (move && links.length) {
        const res = stageMoveAnimation(prep, instances, beams, annotations, boxes, t, u);
        handledExplicit = true;
        if (typeof res === "string") activeStep = res;
      } else if (["contract", "window"].includes(kind) && opts.scope !== "all") {
        const res = stageContractOrWindowSumProduct(prep, instances, beams, t);
        handledExplicit = Boolean(res);
        if (typeof res === "string") activeStep = res;
      } else if (kind === "point" && opts.scope !== "all") {
        const res = stagePointArithmetic(prep, instances, beams, t);
        handledExplicit = Boolean(res);
        if (typeof res === "string") activeStep = res;
      } else if (["reduce", "softmax", "normalize", "scan"].includes(kind) && opts.scope !== "all") {
        const res = stageReduceSoftmaxNormScan(prep, instances, beams, t);
        handledExplicit = Boolean(res);
        if (typeof res === "string") activeStep = res;
      }
    }

    // Dim non-participating input voxels cleanly when focused on one scalar
    if (fxActive && opts.scope === "selected" && activeOutIdx != null && !move && targetLinks.length) {
      const activeIn = new Set(targetLinks.map(l => l.k));
      for (const k of inList) {
        if (!activeIn.has(k)) instances[k].alpha = Math.min(instances[k].alpha, 0.24);
      }
    }

    // Clean fallback for pooling/order/index/scatter/attention/global scope
    if (!handledExplicit && active) {
      for (const link of links) {
        const { k, j, role } = link, src = instances[k], dst = instances[j];
        let pulse = Math.sin(Math.max(0.15, t) * Math.PI);
        if (kind === "index" || kind === "scatter") {
          if (role.includes("index") || role === "mask") pulse = stage === 0 ? 1 : .25;
          else if (stage === 0) pulse = 0.08;
        }
        if (kind === "attention") {
          if (role.startsWith("value") && stage < 3) pulse = 0.08;
          if (!role.startsWith("value") && stage >= 3) pulse *= .25;
        }
        if (["order", "window"].includes(kind)) {
          if (role === "winner") {
            pulse = 1;
            src.scale = [1.14, 1.14, 1.14];
          } else if (role === "candidate") {
            pulse *= .18;
            if (fxActive) src.alpha = .22;
          }
        }
        const isCollision = collisions.has(j);
        const color = role === "gradient" ? [1, .3, .6] : isCollision ? [1, .28, .58] :
          role.includes("index") || role === "mask" || role === "condition" ? [.8, .5, 1] :
          role === "winner" ? [1, .84, .2] : gold;
        const via = [(src.pos[0] + dst.pos[0]) * 0.5, Math.max(src.pos[1], dst.pos[1]) + 1.1, (src.pos[2] + dst.pos[2]) * 0.5];
        if (beams.length < 48 && (j === activeOutIdx || links.length <= 24 || role.includes("index") || isCollision)) {
          beams.push({ from: src.pos, to: dst.pos, via, arrow: true, color, alpha: .25 + .72 * pulse });
        }
        src.highlight = Math.max(src.highlight, pulse * .78);
        if (fxActive && isCollision && stage === 1) dst.highlight = Math.max(dst.highlight, .92);
        if (fxActive && pulse > .28 && (j === activeOutIdx || instances.length < base.length + 40)) {
          const oneMinus = 1 - u;
          const pos = [
            oneMinus * oneMinus * src.pos[0] + 2 * oneMinus * u * via[0] + u * u * dst.pos[0],
            oneMinus * oneMinus * src.pos[1] + 2 * oneMinus * u * via[1] + u * u * dst.pos[1],
            oneMinus * oneMinus * src.pos[2] + 2 * oneMinus * u * via[2] + u * u * dst.pos[2],
          ];
          pushCarrier(instances, base.length, src, pos, color, j === activeOutIdx ? badgeFmt(toNum(src.value)) : null, 0.9, j === activeOutIdx ? [0.7, 0.7, 0.7] : [0.45, 0.45, 0.45]);
        }
      }
    }

    // Highlight write collision targets explicitly
    if (fxActive && collisions.size) {
      for (const j of collisions) {
        const dst = instances[j];
        if (instances.length < base.length + 140) {
          instances.push({
            tensorId: "__stage_fx__",
            tensorName: "write collision",
            flatIdx: dst.flatIdx,
            shape: dst.shape,
            ghost: true,
            showText: true,
            pos: [dst.pos[0], dst.pos[1] + .82, dst.pos[2]],
            color: [1, .28, .58],
            alpha: .92,
            scale: [.48, .48, .48],
            highlight: .95,
            value: dst.value,
            text: "Σ!"
          });
        }
      }
    }

    return {
      instances,
      boxes,
      beams,
      annotations,
      stage,
      activeTarget,
      activeStep,
      pathNote,
      statusNote: [
        focus ? opts.view : op ? `${stages[stage]} (${stage + 1}/${stages.length})` : "overview",
        op?.ir?.level,
        collisions.size ? `${collisions.size} write collision${collisions.size > 1 ? "s" : ""}` : "",
        limited ? "sample / LOD" : "",
        hidden ? hidden + " tensors off page" : "",
        capped || links.length > 160 ? "paths limited" : ""
      ].filter(Boolean).join(" · ")
    };
  }
  global.PTVisLayout = {
    FACTOR_MODES,
    getFactorModeLabel,
    nextFactorMode,
    layoutTensor,
    buildOpScene,
    valueToColor,
    flatToCoords: G.coords,
    coordsToFlat: G.flat,
    getDisplayShape,
    component
  };
})(globalThis);