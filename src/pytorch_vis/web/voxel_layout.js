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
    const selected = tensor.numel && options.selection?.id === tensor.id ? options.selection.i : null;
    const count = tensor.values.length;
    const useCustom = config.shape && !storage && !["matrix", "vector", "attention"].includes(options.view);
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
      op = opts.contraction ?? trace.ops[opIndex],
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
    const move = ["map", "assemble"].includes(kind) && !["view_as_complex", "view_as_real", "_to_copy", "_conj"]
      .includes(op?.op_name);
    const twoLane = op && !focus && kind !== "opaque" && op.inputs.length >= 1 && op.outputs.length >= 1;
    const deltas = new Array(ids.length);
    let computeX = 0;

    if (twoLane) {
      const inIndices = [],
        outIndices = [];
      ids.forEach((id, idx) => (op.outputs.includes(id) ? outIndices : inIndices).push(idx));
      const inLayouts = inIndices.map(i => layouts[i]);
      const outLayouts = outIndices.map(i => layouts[i]);
      const maxInW = Math.max(1.2, ...inLayouts.map(l => l.size[0]));
      const maxOutW = Math.max(1.2, ...outLayouts.map(l => l.size[0]));
      const computeGap = move ? 4.4 : 7.2;
      const inCenterX = -computeGap * 0.5 - maxInW * 0.5;
      const outCenterX = computeGap * 0.5 + maxOutW * 0.5;
      computeX = 0;
      const inPos = makeLane(inLayouts, inIndices, T, inCenterX, 2.2);
      const outPos = makeLane(outLayouts, outIndices, T, outCenterX, 2.2);
      inIndices.forEach((idx, k) => {
        deltas[idx] = inPos[k];
      });
      outIndices.forEach((idx, k) => {
        deltas[idx] = outPos[k];
      });
    } else {
      let cursor = -layouts.reduce((v, l) => v + l.size[0] + 3.2, 0) / 2 + 1.6;
      ids.forEach((_, idx) => {
        deltas[idx] = [cursor + layouts[idx].size[0] / 2, 0, 0];
        cursor += layouts[idx].size[0] + 3.2;
      });
    }

    const pickedSet = new Set();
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
        size: l.size,
        tensorId: id,
        label: (isOut ? "→ " : "") + (y.name || id),
        color,
        sublabel: (tag ?? "no storage") + (samples ? " · " + l.count + " shown" : y.unknown ? " · ?" : "")
      });
      const max = opts.component === "phase" ? Math.PI : Math.max(Math.abs(y.stats?.min ?? 0), Math.abs(y.stats
        ?.max ?? 0), 1e-9);
      for (const item of l.items) {
        const value = G.value(y, item.i),
          v = component(value, opts.component);
        const selected = opts.selections ? opts.selections[id] === item.i : (opts.scope !== "all" && sel?.id ===
          id && sel.i === item.i);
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
        if (opts.selections?.[id] === item.i) pickedSet.add(base.length);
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
    const programs = new Map();
    const linksByOut = new Map();
    const spotlightOuts = new Set();

    if (op && !focus && kind && kind !== "opaque") {
      const explicitTargets = opts.scope === "all" ? [] : out.filter(j => {
        const v = base[j],
          width = Math.max(1, v.shape.at(-1) ?? 1);
        return (sel?.id === v.tensorId && sel.i === v.flatIdx) || (opts.scope === "group" && sel?.id === v
          .tensorId && Math.floor(sel.i / width) === Math.floor(v.flatIdx / width));
      });
      const pickedInputs = [...pickedSet].filter(k => !out.includes(k));
      const pickedOutputs = [...pickedSet].filter(j => out.includes(j));

      let matchedOut = null;
      if (!explicitTargets.length && (pickedInputs.length || (sel && !op.outputs.includes(sel.id))) && kind !==
        "decompose") {
        let bestMatch = -1;
        for (const j of out.slice(0, 64)) {
          const dst = base[j];
          const probe = L.inspect(trace, dst.tensorId, dst.flatIdx, 128, op);
          let hits = 0;
          if (pickedInputs.length) {
            for (const pk of pickedInputs) {
              const p = base[pk];
              if (probe.parents.some(par => par.id === p.tensorId && par.i === p.flatIdx)) hits++;
            }
          } else if (sel && probe.parents.some(par => par.id === sel.id && par.i === sel.i)) {
            hits = 1;
          }
          if (hits > bestMatch && hits > 0) {
            bestMatch = hits;
            matchedOut = j;
            if (hits === Math.max(1, pickedInputs.length)) break;
          }
        }
      }
      const requested = out.find(j => sel?.id === base[j].tensorId && sel.i === base[j].flatIdx);
      const anchorIdx = requested ?? matchedOut ?? pickedOutputs[0] ?? explicitTargets[0] ?? out[0] ?? null;
      let chosen;
      if (move) {
        chosen = out;
      } else if (explicitTargets.length) {
        chosen = explicitTargets;
      } else if (opts.scope === "all") {
        chosen = out.slice(0, 48);
        if (chosen.length < out.length) capped = true;
      } else if (opts.scope === "group" && anchorIdx != null) {
        const v0 = base[anchorIdx],
          width = Math.max(1, v0.shape.at(-1) ?? 1);
        chosen = out.filter(j => base[j].tensorId === v0.tensorId && Math.floor(base[j].flatIdx / width) === Math
          .floor(v0.flatIdx / width));
      } else {
        chosen = anchorIdx != null ? [anchorIdx] : [];
      }

      if (!move && anchorIdx != null) {
        const sorted = [anchorIdx, ...chosen.filter(j => j !== anchorIdx)];
        if (sorted.length > 64) capped = true;
        chosen = sorted.slice(0, 64);
      }
      activeOutIdx = anchorIdx;
      if (activeOutIdx != null) {
        const dst = base[activeOutIdx];
        activeDep = L.inspect(trace, dst.tensorId, dst.flatIdx, opts.depth ?? 1024, op);
        activeTarget = {
          id: dst.tensorId,
          i: dst.flatIdx,
          tensorName: dst.tensorName,
          c: G.coords(dst.flatIdx, T[dst.tensorId].shape)
        };
        if (opts.scope !== "all" || pickedSet.size) {
          base[activeOutIdx].highlight = Math.max(base[activeOutIdx].highlight, 0.88);
        }
      }

      pathNote = move ? "Index map" : opts.scope === "all" ? (pickedSet.size ?
          `${pickedSet.size} picked · parallel` : "All parallel") : chosen.length === 1 ? "Scalar breakdown" :
        chosen.length + " targets";
      for (const j of chosen) {
        const dst = base[j];
        const dep = (j === activeOutIdx && activeDep) ? activeDep : L.inspect(trace, dst.tensorId, dst.flatIdx,
          move ? 4 : 192, op);
        if (!move || j === activeOutIdx) programs.set(j, ScalarProgram.compile(op, dep));
        if (dep.truncated || dep.incomplete) capped = true;
        const jLinks = [];
        for (const p of dep.parents) {
          const k = lookup.get(p.id + ":" + p.i);
          if (k === undefined) {
            capped = true;
            continue;
          }
          if (links.length >= 4096 && !move) {
            capped = true;
            break;
          }
          const linkObj = {
            k,
            j,
            move: move && dep.parents.length === 1,
            role: p.role,
            parent: p
          };
          links.push(linkObj);
          jLinks.push(linkObj);
          if (j === activeOutIdx) targetLinks.push(linkObj);
        }
        linksByOut.set(j, jLinks);
        if (pickedOutputs.includes(j)) spotlightOuts.add(j);
        else if (pickedInputs.length && jLinks.some(l => pickedInputs.includes(l.k))) {
          if (pickedInputs.length === 1 || pickedInputs.every(pk => jLinks.some(l => l.k === pk))) {
            spotlightOuts.add(j);
          }
        }
        if (links.length >= 4096 && !move) break;
      }
      if (!spotlightOuts.size && pickedInputs.length) {
        for (const [j, jLinks] of linksByOut.entries()) {
          if (jLinks.some(l => pickedInputs.includes(l.k))) spotlightOuts.add(j);
        }
      }
      if (activeOutIdx != null && !targetLinks.length && activeDep) {
        for (const p of activeDep.parents) {
          const k = lookup.get(p.id + ":" + p.i);
          if (k !== undefined) targetLinks.push({
            k,
            j: activeOutIdx,
            move: false,
            role: p.role,
            parent: p
          });
        }
      }
    }

    if (opts.view === "gradient" && sel) {
      for (const id of ids.slice(1)) {
        const k = lookup.get(sel.id + ":" + sel.i),
          j = lookup.get(id + ":" + sel.i);
        if (k != null && j != null) links.push({
          k,
          j,
          role: "gradient"
        });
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
      lookup,
      programs,
      base,
      links,
      linksByOut,
      targetLinks,
      pickedSet,
      spotlightOuts,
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

  const teal = [.18, .95, .98],
    violet = [.74, .53, 1],
    coral = [1, .36, .57],
    mint = [.34, 1, .66];
  const compact = ScalarProgram.short;
  const mix = (a, b, u) => a.map((v, k) => v + (b[k] - v) * u);
  const blend = (a, b, u) => smoothstep(a, b, u);
  const path = (from, to, bend = .45) => {
    const via = mix(from, to, .5);
    via[1] += bend;
    return {
      from,
      to,
      via,
      arrow: true
    };
  };
  const along = ({
    from,
    via,
    to
  }, u) => mix(mix(from, via, u), mix(via, to, u), u);
  const keyOf = p => p.id + ":" + p.i;

  /** A frame is a pure function of the logical program and normalized time. */
  function buildOpScene(trace, opIndex, t, opts = {}) {
    const key = JSON.stringify([opIndex, opts.contraction?.outputs[0], trace.revision, opts.scope, opts.configs,
      opts.selection, opts.selections, opts.highlightIndex,
      opts.palette, opts.factorMode, opts.view, opts.component, opts.budget, opts.overrides, opts.depth
    ]);
    if (cache.get(trace)?.key !== key) cache.set(trace, {
      key,
      ...prepare(trace, opIndex, opts)
    });
    const prep = cache.get(trace);
    const {
      base,
      op,
      kind,
      focus,
      move,
      links,
      linksByOut,
      programs,
      lookup,
      activeOutIdx,
      activeTarget,
      out,
      inList,
      pickedSet,
      spotlightOuts,
      collisions,
      limited,
      hidden,
      pathNote
    } = prep;
    const instances = base.map(v => ({
        ...v,
        pos: v.pos.slice()
      })),
      boxes = prep.boxes.slice(),
      beams = [];
    const program = programs.get(activeOutIdx);
    const frame = ScalarProgram.sample(program, t);
    const steps = program?.steps ?? [];
    const all = opts.scope === "all",
      single = opts.scope === "selected";
    const stages = op?.ir?.stages ?? ["observed tensors"];
    const stage = Math.min(stages.length - 1, Math.floor(t * stages.length));
    let capped = prep.capped,
      activeStep = frame?.step.equation ?? "";
    let duration = move ? 3.4 : Math.max(3.6, Math.min(60, steps.length * 1.12 + 1.7));
    const active = op && !focus && kind && kind !== "opaque";
    const effectLimit = Math.min(6000, Math.max(280, opts.budget ?? 3000));
    const ghost = (pos, color, v, scale, alpha, badge, origin = null, text = null, derivedFrom = null) => {
      if (alpha <= .001 || scale <= 0) return;
      if (instances.length >= base.length + effectLimit) {
        capped = true;
        return;
      }
      instances.push({
        tensorId: "__stage_fx__",
        ghost: true,
        origin,
        derivedFrom,
        pos,
        color,
        value: v,
        shape: [],
        flatIdx: 0,
        scale: [scale, scale, scale],
        alpha,
        highlight: .18,
        badge,
        showText: !!badge,
        text: text ?? badge ?? compact(v)
      });
    };
    const beam = (curve, color, alpha) => {
      if (alpha < .002) return;
      if (beams.length < 96) beams.push({
        ...curve,
        color,
        alpha
      });
      else capped = true;
    };
    const light = (v, strength = 1) => {
      v.highlight = Math.max(v.highlight, strength);
      v.alpha = Math.max(v.alpha, .75 * strength);
    };

    // A read is a reference. Its trail always begins at the actual logical slot.
    function transit(ref, src, pos, u, color, marked, scale, fade, badge = null, bend = .5) {
      const arc = path(src.pos, pos, bend);
      const v = along(arc, u);
      if (marked) beam(arc, color, .55 * fade);
      ghost(v, color, ref.value, scale, fade, badge, {
        id: ref.id,
        i: ref.i
      });
    }

    if (focus && opts.view === "gradient") {
      for (const {
          k,
          j
        }
        of links) {
        const a = instances[k],
          b = instances[j];
        beam(path(b.pos, a.pos, 1), coral, .95);
        light(a);
        light(b);
      }
    }
    if (active && kind === "observe") {
      activeStep = op.op_name + " → " + L.fmt(op.scalar);
      if (inList.length === 1) light(instances[inList[0]]);
    }
    if (active && kind !== "decompose") {
      const reveal = blend(.80, .99, t);
      for (const j of out) {
        const v = instances[j],
          selected = j === activeOutIdx || spotlightOuts.has(j);
        const alpha = kind === "source" ? blend(v.flatIdx / Math.max(1, trace.tensors[v.tensorId].numel) * .62, .96,
          t) : reveal;
        v.alpha = (selected ? .25 : .105) + (selected ? .75 : .895) * alpha;
        v.scale = Array(3).fill(.74 + .26 * alpha);
        v.pending = alpha < .55;
      }
    }
    if (activeOutIdx != null) light(instances[activeOutIdx], .92);
    if (active && t < 1 && move) {
      // Animate every rendered reference, including repeats, at its own indexed destination.
      const fade = blend(0, .08, t) * (1 - blend(.86, 1, t));
      const fly = blend(.04, .94, t);
      for (const link of links) {
        const {
          k,
          j,
          parent
        } = link, src = instances[k], dst = instances[j];
        const marked = j === activeOutIdx || pickedSet.has(k) || pickedSet.has(j);
        const isView = (op.ir.aliases ?? []).some(([a, b]) => a === src.tensorId && b === dst.tensorId);
        const color = marked ? gold : isView ? teal : src.color;
        light(src, marked ? 1 : .12);
        if (marked) light(dst);
        const badge = marked && j === activeOutIdx ? compact(parent.value) : null;
        transit(parent, src, dst.pos, fly, color, marked, marked ? .85 : .62, fade * (marked ? 1 : single ? .19 :
            .72),
          badge, marked ? 1.36 : .4 + .12 * (j % 4));
      }
      const p = program?.dep.parents[0];
      if (p) activeStep = (op.ir.aliases.length ? "Shared storage · " : "") +
        (trace.tensors[p.id].name ?? p.id) + "[" + p.c + "] → " + activeTarget.tensorName + "[" + activeTarget.c +
        "]";
    } else if (active && kind !== "source" && t < 1 && program) {
      if (single && kind !== "decompose") {
        const involved = new Set((linksByOut.get(activeOutIdx) ?? []).map(l => l.k));
        for (const k of inList)
          if (!involved.has(k)) instances[k].alpha = .39 + .61 * blend(.86, 1, t);
      }
      // Same scalar program for single, row and parallel execution.
      for (const [j, plan] of programs) {
        if (kind === "decompose" && j !== activeOutIdx) continue;
        const state = ScalarProgram.sample(plan, t);
        if (!state) continue;
        const {
          step,
          index,
          u,
          send
        } = state;
        const anchor = j === activeOutIdx,
          spot = anchor || spotlightOuts.has(j);
        const dst = plan.check ? instances[lookup.get(keyOf(plan.check))] : instances[j];
        if (!dst) {
          capped = true;
          continue;
        }
        if (spot && pickedSet.size) light(dst);
        const box = boxes.find(b => b.tensorId === dst.tensorId);
        const dock = single || plan.check ? [kind === "softmax" ? 1.5 : 0, 0, 0] : dst.pos.map((v, k) => (v - box
          .center[k]) * Math.min(.87, 4.5 / Math.max(...box.size)));
        const fade = blend(.0, .07, t) * (1 - blend(.90, 1, t));
        const opacity = fade * (anchor ? 1 : spot ? .8 : pickedSet.size ? .18 : .48);
        const fly = blend(0, .55, u),
          fuse = blend(.40, .72, u);
        const isProduct = step.term !== undefined || step.badge?.includes("×");
        const members = step.refs;
        const stageColor = step.acc !== undefined ? gold : step.observed ? mint : teal;

        // Show the active operands without turning a group into a tangle of arrows.
        const cap = anchor ? 32 : 6;
        for (let h = 0; h < members.length; h++) {
          const ref = members[h],
            k = lookup.get(keyOf(ref));
          if (k == null) {
            capped = true;
            continue;
          }
          const src = instances[k];
          if (spot) light(src, pickedSet.has(k) ? 1 : .6 + .4 * Math.sin(Math.PI * u));
          if (plan.partial) continue;
          if (h >= cap) {
            capped = true;
            continue;
          }
          const color = /mask|condition|index|gate/.test(ref.role) ? violet : h % 2 ? gold : teal;
          const spread = ((Math.min(members.length, cap) - 1) / 2 - h) * Math.min(1, 4 / members.length);
          const hold = [dock[0], dock[1] + spread * (anchor && single ? 1.22 : .39), dock[2] + .12];
          const target = mix(hold, dock, fuse);
          const appear = kind === "softmax" && single && !plan.dep.softmax?.backward && plan.dep.parents.length <=
            12 ? 0 : blend(0, .12, u) * (1 - blend(.49, .71, u));
          const show = anchor && members.length <= 3 && single && fly > .12 && fuse < .2;
          if (appear > 0 && send === 0) transit(ref, src, target, fly, color, anchor, anchor ? .71 : .45,
            opacity * appear, show ? compact(ref.value) : null, .43 + Math.min(.55, h * .08));
          if (anchor && members.length <= 6 && kind !== "softmax") beam(path(src.pos, dock, .48), color, fade *
            .35 * (1 - send));
        }
        if (plan.partial) continue;
        if (anchor && kind === "window") {
          const coords = (linksByOut.get(j) ?? []).filter(l => ["input", "winner", "candidate"].includes(l.role))
            .map(l => base[l.k].pos);
          if (coords.length) {
            const bounds = (sign) => [0, 1, 2].map(k => sign * (Math.max(...coords.map(v => sign * v[k])) + .57));
            const lo = bounds(-1),
              hi = bounds(1);
            const inside = inList.filter(k => base[k].tensorId === op.inputs[0] && base[k].pos.every((v, m) => v >=
              lo[m] && v <= hi[m]));
            if (inside.length === coords.length) boxes.push({
              min: lo,
              max: hi,
              minor: true,
              color: gold
            });
            else
              for (const p of coords.slice(0, 64)) boxes.push({
                min: p.map(v => v - .5),
                max: p.map(v => v + .5),
                minor: true,
                color: gold
              });
          }
        }
        if (anchor && kind === "softmax" && !plan.dep.softmax?.backward) {
          // Show each column of the current row. The selected numerator is identified
          // by its logical index even when every probability is the same.
          const values = plan.dep.parents,
            stats = plan.dep.softmax;
          if (stats && single && values.length <= 12) {
            const width = values.length;
            for (let h = 0; h < width; h++) {
              const p = values[h],
                original = instances[lookup.get(keyOf(p))];
              if (!original) continue;
              const shifted = Number(p.value === "-inf" ? -Infinity : p.value) - stats.m;
              const val = [p.value, shifted, Math.exp(shifted), Math.exp(shifted), stats.den,
                stats.log ? shifted - Math.log(stats.den) : Math.exp(shifted) / stats.den
              ][index];
              const pos = [-1.35, ((width - 1) / 2 - h) * Math.min(1.24, 5.6 / width), 0];
              const sel = p.i === plan.dep.i;
              const position = mix(original.pos, pos, blend(.01, .13, t));
              if (index === 3 || sel) beam(path(position, dock, .1), sel ? gold : violet, (1 - send) * (sel ? .74 :
                .27));
              ghost(position, sel ? gold : violet, val, sel ? .8 : .61,
                fade * (1 - send), sel || width <= 6 ? compact(val) : null, null, null, {
                  id: p.id,
                  i: p.i
                });
            }
          }
        }
        if (spot && isProduct && send === 0) {
          const amt = blend(.25, .52, u) * (1 - blend(.83, 1, u));
          // The full expression stays legible in the equation panel between pulses.
          const progress = blend(.24, .50, u) * (1 - blend(.82, 1, u));
          if (anchor && all && members.length && u < .50) {
            // Operand label precedes the product itself in a parallel slice.
            ghost(dock, gold, null, .42, opacity * (1 - blend(.24, .50, u)), step.badge);
          }
          const accDock = single ? [dock[0], dock[1] - 1.55, dock[2]] : dock;
          ghost(mix(dock, accDock, blend(.70, 1, u)), gold, step.value, .62 + .25 * amt,
            opacity * progress, anchor ? step.badge : null);
        } else if (send === 0) {
          const amount = blend(.27, .52, u) * (1 - blend(.88, 1, u));
          const hold = index === state.count - 1 ? 1 : 1 - blend(.88, 1, u);
          ghost(dock, stageColor, step.value, .52 + .32 * amount, opacity * blend(.24, .44, u) * hold,
            anchor ? step.badge : null);
        }

        if (anchor && step.acc !== undefined && send === 0 && single && (step.term !== undefined || step.badge
            .includes("×"))) {
          const p = [dock[0], dock[1] - 1.55, dock[2]];
          const acc = u < .72 && step.prev !== undefined ? step.prev : step.acc;
          const prefix = step.term !== undefined || op.ir.kind === "contract" || kind === "window" && !plan.dep
            .pool ? "Σ " : "";
          ghost(p, mint, acc, .7 + .15 * Math.sin(blend(.64, .97, u) * Math.PI), fade, prefix + compact(acc));
          beam(path(dock, p, 0), mint, .66 * fade);
        }
        if (send > 0) {
          const begin = single && step.acc !== undefined && (step.term !== undefined || step.badge.includes("×")) ?
            [dock[0], dock[1] - 1.55, dock[2]] : dock;
          const arc = path(begin, dst.pos, 1);
          const val = plan.check ? plan.total : plan.observed;
          if (anchor) beam(arc, mint, .95 * fade);
          ghost(along(arc, blend(0, 1, send)), mint, val, .82, opacity,
            anchor ? (plan.total != null ? "Σ " : "") + compact(val) : null);
        }
        if (spot && kind === "contract" && all && op.ir.plan.inputs.length === 2 && op.ir.plan.contracted.length ===
          1 && send === 0 && anchor)
          activeStep = "Parallel outer-product · " + step.equation;
      }
    }
    if (active && collisions.size && t > .12 && t < .91) {
      const reduce = op.arguments.reduce ?? (op.op_name.endsWith("add") || op.arguments.accumulate || kind ===
        "backscatter" ? "sum" : "replace");
      const badge = reduce === "sum" || reduce === "add" ? "Σ!" : reduce === "replace" ? "?" : reduce;
      for (const j of [...collisions].slice(0, 8)) {
        const v = instances[j];
        light(v);
        ghost(vec(v.pos, [0, .86, 0]), coral, null, .45, blend(.12, .24, t) * (1 - blend(.80, .91, t)), badge, null,
          badge);
      }
    }
    if (program?.partial) activeStep = program.dep.note + " · " + activeStep;
    if (active && kind === "source" && activeOutIdx != null) {
      activeStep = frame?.step.equation ?? "Observed creation";
    }
    if (pickedSet.size)
      for (const k of pickedSet) light(instances[k]);
    if (opts.highlightIndex) {
      const callPlan = trace.calls?.find(z => z.output === op?.outputs?.[0] && z.plan)?.plan;
      const plan = op?.ir?.plan ?? callPlan;
      if (plan) {
        const ax = opts.highlightIndex;
        const hitIds = new Set();
        const inIds = (plan.inputs && plan.inputs.length ? plan.inputs : op?.inputs) ?? [];
        const axes = plan.operands ?? plan.input_axes ?? [];
        inIds.forEach((id, k) => {
          if ((axes[k] ?? []).includes(ax)) hitIds.add(id);
        });
        const outAxes = plan.free ?? plan.output_axes ?? [];
        const outId = plan.output ?? op?.outputs?.[0];
        if (outAxes.includes(ax) && outId) {
          hitIds.add(outId);
        }
        for (const v of instances) {
          if (!v.ghost && hitIds.has(v.tensorId)) {
            v.highlight = Math.max(v.highlight ?? 0, 0.78);
            v.color = [1.0, 0.82, 0.28];
          }
        }
        for (const b of boxes) {
          if (b.tensorId && hitIds.has(b.tensorId)) {
            b.sublabel = (b.sublabel ? b.sublabel + " · " : "") + "axis " + ax;
            b.color = [1.0, 0.82, 0.28];
          }
        }
      }
    }
    if (!focus && op?.ir?.kind === "opaque") activeStep = op.ir.note;
    if (t >= .98 && program) activeStep = (program.check ? "Reconstructed " + compact(program.total) +
      " · captured input " :
      program.observed == null ? "Unknown output · " : "Observed output · ") + L.fmt(program.observed);
    const stageLabel = frame ? (frame.send > 0 ? "Result" : frame.step.label) : stages[stage];
    return {
      instances,
      boxes,
      beams,
      annotations: [],
      stage,
      activeTarget,
      activeStep,
      program,
      frame,
      duration,
      pathNote,
      statusNote: [focus ? opts.view : op ? stageLabel : "overview", program?.level ?? op?.ir?.level,
        collisions.size ? collisions.size + " write collision" + (collisions.size > 1 ? "s" : "") : "",
        limited ? "sample / LOD" : "", hidden ? hidden + " tensors off page" : "", capped ? "paths limited" : ""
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