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
      groups = new Map();
    const layouts = ids.map(id => layoutTensor(T[id], [0, 0, 0], opts.getFactorMode?.(id) ?? opts.factorMode, {
      view: opts.view,
      selection: sel,
      limit,
      config: opts.configs?.[id]
    }));
    let cursor = -layouts.reduce((v, l) => v + l.size[0] + 3.2, 0) / 2 + 1.6;
    let limited = !!hidden;
    ids.forEach((id, index) => {
      const y = T[id],
        l = layouts[index],
        isOut = !!op?.outputs.includes(id) && !focus;
      const delta = [cursor + l.size[0] / 2, 0, 0];
      cursor += l.size[0] + 3.2;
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
        sublabel: (tag ?? "no storage") + (samples ? " · " + l.count + " shown" : y.unknown ? " · ?" :
          "")
      });
      const max = opts.component === "phase" ? Math.PI : Math.max(Math.abs(y.stats?.min ?? 0), Math.abs(y
        .stats?.max ?? 0), 1e-9);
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
        base.push(instance);
      }
    });
    boxes.push(...groups.values());
    const kind = op?.ir?.kind;
    let capped = false;
    let pathNote = "";
    if (op && !focus && kind && kind !== "opaque" && kind !== "source") {
      const targets = opts.scope === "all" ? [] : out.filter(j => {
        const v = base[j],
          width = v.shape.at(-1) ?? 1;
        return v.highlight || opts.scope === "group" && sel?.id === v.tensorId && Math.floor(sel.i /
          width) === Math.floor(v.flatIdx / width);
      });
      const move = ["map", "assemble"].includes(kind);
      const chosen = move ? out : targets.length ? targets : out.slice(0, 32);
      if (!move && !targets.length && chosen.length < out.length) capped = true;
      pathNote = move ? "Index map" : targets.length ? targets.length + " target" + (targets.length > 1 ? "s" :
        "") : "Output preview";
      for (const j of chosen) {
        const dst = base[j];
        const dep = L.inspect(trace, dst.tensorId, dst.flatIdx, move ? 4 : 256);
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
          links.push({
            k,
            j,
            move: move && dep.parents.length === 1,
            role: p.role
          });
        }
        if (links.length >= 256 && !move) break;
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
    for (const l of links) {
      writeCounts.set(l.j, (writeCounts.get(l.j) ?? 0) + 1);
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
      collisions,
      limited,
      capped,
      hidden,
      out,
      kind,
      focus,
      op,
      pathNote
    };
  }

  function buildOpScene(trace, opIndex, t, opts = {}) {
    const key = JSON.stringify([opIndex, opts.scope, trace.revision, opts.configs, opts.selection, opts.palette,
      opts.factorMode, opts.view, opts.component, opts.budget, opts.overrides
    ]);
    if (cache.get(trace)?.key !== key) cache.set(trace, {
      key,
      ...prepare(trace, opIndex, opts)
    });
    const {
      boxes: baseBoxes,
      base,
      links,
      collisions,
      limited,
      capped,
      hidden,
      out,
      kind,
      focus,
      op,
      pathNote
    } = cache.get(trace);
    const boxes = baseBoxes.slice(),
      instances = base.map(v => ({
        ...v,
        pos: v.pos.slice()
      })),
      beams = [];
    const u = easeInOutCubic(smoothstep(.12, .88, t)),
      stages = op?.ir?.stages ?? ["observed tensors"];
    const stage = Math.min(stages.length - 1, Math.floor(t * stages.length));
    const active = op && !focus && kind !== "opaque";
    const fxActive = active && t > .02 && t < .95;

    if (active)
      for (const j of out) {
        const v = instances[j],
          reveal = kind === "source" ? smoothstep(0, .8, t) : smoothstep(.55, .95, t);
        v.alpha = .28 + .72 * reveal;
        v.scale = Array(3).fill(.7 + .3 * reveal);
      }

    // Broadcast ghost expansion along singleton/missing dims before elementwise fusion
    if (fxActive && (op.attrs?.broadcast?.has_broadcast || op.op_name === "expand") && t < .72) {
      const bcastU = easeInOutCubic(smoothstep(.04, .48, t));
      const fade = 1 - smoothstep(.5, .72, t);
      const seenBcast = new Set();
      for (const link of links) {
        const src = instances[link.k], dst = instances[link.j];
        const keyB = link.k + ">" + link.j;
        if (seenBcast.has(keyB)) continue;
        seenBcast.add(keyB);
        if (instances.length < base.length + 96) {
          instances.push({
            ...src,
            tensorId: "__stage_fx__",
            ghost: true,
            pos: src.pos.map((v, m) => lerp(v, dst.pos[m], bcastU * .58)),
            color: dimColor,
            alpha: .36 * fade,
            scale: [.82, .82, .82],
            highlight: .35
          });
        }
      }
    }

    // Receptive field wireframe box for window (conv/pool) ops
    if (fxActive && kind === "window" && links.length) {
      const wMin = [Infinity, Infinity, Infinity], wMax = [-Infinity, -Infinity, -Infinity];
      let hasWin = false;
      for (const link of links) {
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

    // Intermediate aggregator hub for softmax (exp/sum/broadcast) & normalize (mean/var/scale)
    let hubPos = null;
    if (fxActive && ["softmax", "normalize"].includes(kind) && stage >= 1 && stage < stages.length - 1 && links.length) {
      const acc = [0, 0, 0];
      let n = 0;
      for (const link of links) {
        const s = instances[link.k].pos, d = instances[link.j].pos;
        for (let m = 0; m < 3; m++) acc[m] += (s[m] + d[m]) * .5;
        n++;
      }
      hubPos = acc.map((v, m) => v / n + (m === 1 ? .85 : 0));
      instances.push({
        tensorId: "__stage_fx__",
        tensorName: op.op_name + " (" + stages[stage] + ")",
        flatIdx: 0,
        shape: [1],
        ghost: true,
        pos: hubPos,
        color: [1, .3, .6],
        alpha: .9,
        scale: [.65, .65, .65],
        highlight: .85,
        value: stage + 1,
        text: stages[stage]
      });
    }

    for (const link of links) {
      const {
        k,
        j,
        role,
        move
      } = link, src = instances[k], dst = instances[j];
      let pulse = Math.sin(t * Math.PI);
      if (kind === "contract" && role.startsWith("factor")) {
        const step = +role.split(" ")[1],
          count = op.ir.plan.products;
        if (step === Math.min(count - 1, Math.floor(t * count))) pulse = 1;
        else pulse *= .18;
      }
      if (kind === "index" || kind === "scatter") {
        if (role.includes("index") || role === "mask") pulse = stage === 0 ? 1 : .25;
        else if (stage === 0) pulse = 0;
      }
      if (kind === "attention") {
        if (role.startsWith("value") && stage < 3) pulse = 0;
        if (!role.startsWith("value") && stage >= 3) pulse *= .2;
      }
      if (["order", "window"].includes(kind)) {
        if (role === "winner") {
          pulse = 1;
          src.scale = [1.14, 1.14, 1.14];
        } else if (role === "candidate") {
          pulse *= .22;
          if (fxActive) src.alpha = .38;
        }
      }
      if (move) {
        dst.pos = dst.pos.map((v, m) => lerp(src.pos[m], v, u));
        dst.alpha = .35 + .65 * u;
        dst.scale = [1, 1, 1];
      }
      const isCollision = collisions.has(j);
      const color = role === "gradient" ? [1, .3, .6] : isCollision ? [1, .28, .58] :
        role.includes("index") || role === "mask" || role === "condition" ? [.8, .5, 1] :
        role === "winner" ? [1, .84, .2] : gold;
      if (beams.length < 160) {
        if (hubPos) {
          beams.push({ from: src.pos, to: hubPos, color: dimColor, alpha: .18 + .7 * pulse });
          beams.push({ from: hubPos, to: dst.pos, color: [1, .3, .6], alpha: .18 + .7 * pulse });
        } else {
          beams.push({
            from: src.pos,
            to: dst.pos,
            color,
            alpha: .12 + .85 * pulse
          });
        }
      }
      src.highlight = Math.max(src.highlight, pulse * .72);
      if (fxActive && isCollision && stage === 1) {
        dst.highlight = Math.max(dst.highlight, .92);
      }
      if (!move && pulse > .4 && fxActive && instances.length < base.length + 64) {
        const pos = hubPos
          ? (u < .5 ? src.pos.map((v, m) => lerp(v, hubPos[m], u * 2)) : hubPos.map((v, m) => lerp(v, dst.pos[m], (u - .5) * 2)))
          : src.pos.map((v, m) => lerp(v, dst.pos[m], u));
        instances.push({
          ...src,
          tensorId: "__stage_fx__",
          ghost: true,
          pos,
          color,
          alpha: .75,
          scale: [.36, .36, .36]
        });
      }
    }

    // Highlight write collision targets explicitly
    if (fxActive && collisions.size) {
      for (const j of collisions) {
        const dst = instances[j];
        if (instances.length < base.length + 96) {
          instances.push({
            tensorId: "__stage_fx__",
            tensorName: "write collision",
            flatIdx: dst.flatIdx,
            shape: dst.shape,
            ghost: true,
            pos: [dst.pos[0], dst.pos[1] + .72, dst.pos[2]],
            color: [1, .28, .58],
            alpha: .85,
            scale: [.42, .42, .42],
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
      stage,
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