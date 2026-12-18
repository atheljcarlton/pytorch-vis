/** Lazy interpreter for the serialized IR. Geometry never enters an index rule. */
(function(global) {
  "use strict";
  const {
    coords,
    flat,
    offset,
    product,
    value
  } = global.Geometry;
  const mod = (k, d) => ((k % d) + d) % d;
  const axis = (d, r) => mod(d ?? 0, Math.max(1, r));
  const range = n => Array.from({
    length: n
  }, (_, i) => i);
  const broadcast = (c, s) => s.map((d, i) => d === 1 ? 0 : c[c.length - s.length + i]);
  const fmt = v => v === null || v === undefined ? "?" : typeof v === "object" ? fmt(v.re) + " + (" + fmt(v.im) +
    ")i" :
    typeof v === "number" && !Number.isInteger(v) ? String(+v.toPrecision(6)) : String(v);
  const real = v => typeof v === "boolean" ? Number(v) : typeof v === "number" ? v : v === "-inf" ? -Infinity :
    v === "inf" ? Infinity : NaN;
  const sum = xs => xs.reduce((a, b) => a + b, 0);
  const erfApprox = x => {
    const sign = x < 0 ? -1 : 1;
    const ax = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * ax);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t * Math.exp(-ax * ax);
    return sign * y;
  };
  const STOP = Symbol("limited");
  const requireIndex = v => {
    if (!Number.isSafeInteger(v)) throw Error("Index not captured");
    return v;
  };

  function reindex(n, a, x, y, c, i) {
    const r = x.shape.length,
      d = axis(a.dim, r);
    const u = c.slice(),
      at = k => axis(k, r);
    if (n.endsWith("_copy") && n !== "_to_copy") n = n.slice(0, -5);
    switch (n) {
      case "t":
        return u.reverse();
      case "transpose":
      case "swapaxes":
      case "swapdims": {
        const j = at(a.dim0),
          k = at(a.dim1);
        [u[j], u[k]] = [u[k], u[j]];
        return u;
      }
      case "permute":
        a.dims.forEach((v, j) => u[at(v)] = c[j]);
        return u;
      case "movedim":
      case "moveaxis": {
        const src = [a.source].flat().map(at),
          dest = [a.destination].flat().map(at);
        const rest = range(r).filter(i => !src.includes(i));
        for (let j = 0; j < r; j++) u[dest.includes(j) ? src[dest.indexOf(j)] : rest.shift()] = c[j];
        return u;
      }
      case "flip":
      case "fliplr":
      case "flipud":
        for (const j of (a.dims ?? [n === "flipud" ? 0 : 1]).map(at)) u[j] = x.shape[j] - 1 - u[j];
        return u;
      case "rot90": {
        const [j, k] = a.dims.map(at);
        switch (mod(a.k, 4)) {
          case 1:
            u[j] = c[k];
            u[k] = x.shape[k] - 1 - c[j];
            break;
          case 2:
            u[j] = x.shape[j] - 1 - c[j];
            u[k] = x.shape[k] - 1 - c[k];
            break;
          case 3:
            u[j] = x.shape[j] - 1 - c[k];
            u[k] = c[j];
        }
        return u;
      }
      case "roll":
        if (!a.dims?.length) return coords(mod(i - a.shifts[0], x.numel), x.shape);
        a.dims.map(at).forEach((k, j) => u[k] = mod(u[k] - a.shifts[j], x.shape[k]));
        return u;
      case "slice":
      case "narrow": {
        const start = Number(a.start ?? 0);
        u[d] = Math.max(0, start < 0 ? start + x.shape[d] : start) + c[d] * (a.step ?? 1);
        return u;
      }
      case "select":
        u.splice(d, 0, mod(a.index, x.shape[d]));
        return u;
      case "repeat":
      case "tile":
        return x.shape.map((v, k) => c[c.length - r + k] % v);
      case "expand":
      case "expand_as":
      case "broadcast_to":
      case "copy":
        return broadcast(c, x.shape);
      case "tril":
      case "triu":
        return (c.at(-1) - c.at(-2) - a.diagonal) * (n === "tril" ? 1 : -1) > 0 ? null : c;
      case "diagonal": {
        const j = at(a.dim1),
          k = at(a.dim2),
          diag = u.pop();
        return range(r).map(l => l === j ? diag + Math.max(0, -a.offset) : l === k ? diag + Math.max(0, a
          .offset) : u.shift());
      }
      case "diag_embed": {
        const j = axis(a.dim1, c.length),
          k = axis(a.dim2, c.length);
        return c[k] - c[j] === a.offset ? [...c.filter((_, l) => l !== j && l !== k), Math.min(c[j], c[k])] :
          null;
      }
      case "unfold": {
        if (!r) return [];
        const j = at(a.dimension),
          delta = u.pop();
        u[j] = u[j] * a.step + delta;
        return u;
      }
      case "channel_shuffle": {
        const size = x.shape[1] / a.groups;
        u[1] = c[1] % a.groups * size + Math.floor(c[1] / a.groups);
        return u;
      }
      case "pixel_shuffle":
      case "pixel_unshuffle": {
        const [ch, h, w] = u.splice(-3), s = a.upscale_factor ?? a.downscale_factor;
        return n === "pixel_shuffle" ? [...u, ch * s * s + h % s * s + w % s, Math.floor(h / s), Math.floor(w /
          s)] : [...u, Math.floor(ch / s / s), s * h + Math.floor(ch / s) % s, s * w + ch % s];
      }
      case "view_as_real":
        return u.slice(0, -1);
      case "view":
      case "_unsafe_view":
      case "_reshape_alias":
      case "reshape":
      case "squeeze":
      case "unsqueeze":
      case "flatten":
      case "unflatten":
      case "ravel":
        return coords(i, x.shape);
      case "clone":
      case "detach":
      case "_to_copy":
      case "alias":
      case "contiguous":
      case "lift_fresh":
      case "_conj":
        return c;
      default:
        throw Error("No coordinate rule for " + n);
    }
  }

  function inspect(trace, id, i, limit = 1024, override = null) {
    const T = trace.tensors,
      y = T[id],
      c = coords(i, y.shape);
    const op = override ?? trace.ops[y.producer],
      ir = op?.ir;
    const result = {
      id,
      i,
      c,
      value: value(y, i),
      dtype: y.dtype,
      offset: offset(y, c),
      parents: [],
      steps: [],
      records: [],
      level: ir?.level ?? "observed",
      formula: op?.op_name ?? "External input",
      note: ir?.note ?? ""
    };
    const step = s => result.steps.push(s);

    function read(t, u, role = "data") {
      if (result.parents.length >= limit) throw STOP;
      const j = flat(u, t.shape),
        v = value(t, j);
      result.parents.push({
        id: t.id,
        i: j,
        c: u,
        value: v,
        role
      });
      return v;
    }

    function each(shape, fn) {
      const n = product(shape);
      for (let j = 0; j < n; j++) {
        if (j >= limit) throw STOP;
        fn(coords(j, shape), j);
      }
    }

    function overlap(x) {
      if (result.offset === null || x.storage_id !== y.storage_id) throw Error("No shared storage");
      const start = result.offset * y.element_size;
      if (x.contiguous) {
        const lo = Math.floor(start / x.element_size) - x.storage_offset;
        const hi = Math.ceil((start + y.element_size) / x.element_size) - x.storage_offset;
        for (let j = Math.max(0, lo); j < Math.min(hi, x.numel); j++) read(x, coords(j, x.shape), "storage");
      } else {
        for (let j = 0; j < x.numel; j++) {
          if (j >= 32768) throw STOP;
          const u = coords(j, x.shape),
            b = offset(x, u) * x.element_size;
          if (b < start + y.element_size && b + x.element_size > start) read(x, u, "storage");
        }
      }
    }
    try {
      if (!op) {
        if (y.alias_refresh) {
          result.formula = "Observed alias after write";
          overlap(T[y.alias_refresh]);
          if (!result.parents.length) result.note = "Location outside written view";
        }
        return result;
      }
      if (!ir || ir.kind === "opaque") {
        result.level = ir?.level ?? "unsupported";
        result.formula = "Observed result only";
        return result;
      }
      const a = op.arguments ?? {},
        n = op.op_name,
        ins = op.inputs.map(k => T[k]),
        [x, b, z] = ins;
      const output = op.outputs.indexOf(id),
        r = x?.shape.length ?? 0,
        d = axis(a.dim, r);
      const ref = arg => T[arg?.tensor];
      const scalar = arg => ref(arg) ? read(ref(arg), broadcast(c, ref(arg).shape)) : arg;
      const parameters = Object.entries(a).filter(([, v]) => v != null && typeof v !== "object")
        .map(([k, v]) => k + "=" + fmt(v));
      switch (ir.kind) {
        case "lookup": {
          const entries = ir.sources?.[output]?.[i];
          if (!entries) throw Error("Unspecified custom index");
          result.formula = ir.expression ?? n;
          for (const [k, j, role] of entries) read(ins[k], coords(j, ins[k].shape), role);
          break;
        }
        case "backscatter": {
          let total = 0;
          if (n === "embedding_dense_backward") {
            if (b.numel > 32768) throw Error("Index scan exceeds budget");
            const matches = [];
            if (c[0] !== a.padding_idx)
              for (let j = 0; j < b.numel; j++) {
                const index = requireIndex(value(b, j));
                if (index === c[0]) {
                  const u = coords(j, b.shape);
                  read(b, u, "index");
                  matches.push(u);
                }
              }
            for (const u of matches) total += real(read(x, [...u, c[1]], "incoming")) / (a.scale_grad_by_freq ?
              matches.length : 1);
          } else if (n.startsWith("max_pool")) {
            const dims = n.includes("3d") ? 3 : 2,
              idx = ref(a.indices);
            const q = flat(c.slice(-dims), y.shape.slice(-dims));
            each(idx.shape.slice(-dims), u => {
              const v = [...c.slice(0, -dims), ...u];
              if (requireIndex(value(idx, flat(v, idx.shape))) === q) {
                read(idx, v, "index");
                total += real(read(x, v, "incoming"));
              }
            });
          } else {
            const k = axis(a.dim, c.length),
              u = c.slice();
            if (n === "select_backward") {
              if (c[k] === mod(a.index, y.shape[k])) {
                u.splice(k, 1);
                total = real(read(x, u, "incoming"));
              }
            } else {
              const start = a.start < 0 ? Math.max(0, y.shape[k] + a.start) : a.start;
              u[k] = (c[k] - start) / a.step;
              if (Number.isInteger(u[k]) && u[k] >= 0 && u[k] < x.shape[k]) total = real(read(x, u, "incoming"));
            }
          }
          result.formula = "Σ routed gradients";
          result.calculated = total;
          break;
        }
        case "decompose": {
          const qr = n === "linalg_qr",
            chol = n === "linalg_cholesky_ex" || n === "cholesky",
            inv = n === "linalg_inv_ex" || n === "linalg_inv",
            solve = n === "linalg_solve_ex" || n === "_linalg_solve_ex" || n === "linalg_solve",
            eig = n === "linalg_eigh" || n === "_linalg_eigh" || n === "linalg_eig";
          result.formula = qr ? "A = Q R" : chol ? "A = L Lᵀ" : inv ? "A A⁻¹ = I" : solve ? "A X = B" : eig ? "A V = V diag(λ)" : "A = U diag(S) Vᴴ";
          const batch = x.shape.slice(0, -2),
            prefix = c.slice(0, batch.length);
          const m = x.shape.at(-2),
            cols = x.shape.at(-1);
          if (chol) {
            const L = T[op.outputs[0]], row = c.at(-2), col = c.at(-1);
            if (!L.numel || !m || row >= m || col >= cols) break;
            const check = { id: x.id, c: [...prefix, row, col], i: flat([...prefix, row, col], x.shape), terms: [] };
            check.observed = value(x, check.i);
            result.check = check;
            for (let j = 0; j < cols; j++) {
              if (j >= limit) throw STOP;
              const u0 = [...prefix, row, j], u1 = [...prefix, col, j];
              const i0 = flat(u0, L.shape), i1 = flat(u1, L.shape);
              const prod = [
                { id: L.id, i: i0, c: u0, role: "factor " + j, value: value(L, i0) },
                { id: L.id, i: i1, c: u1, role: "factor " + j, value: value(L, i1) },
              ];
              check.terms.push(prod);
              step(prod.map(p => fmt(p.value)).join(" × "));
            }
            step("Compare with captured " + x.id + "[" + check.c + "] = " + fmt(check.observed));
            break;
          }
          if (inv || solve) {
            const right = T[op.outputs[0]], target = inv ? null : b;
            const row = c.at(-2), col = c.at(-1);
            if (!right.numel || !m || !cols) break;
            const check = inv
              ? { id: "I", c: [...prefix, row, col], i: 0, observed: row === col ? 1 : 0, terms: [] }
              : { id: target.id, c: [...prefix, row, col], i: flat([...prefix, row, col], target.shape), observed: value(target, flat([...prefix, row, col], target.shape)), terms: [] };
            result.check = check;
            for (let j = 0; j < cols; j++) {
              if (j >= limit) throw STOP;
              const u0 = [...prefix, row, j], u1 = [...prefix, j, col];
              const i0 = flat(u0, x.shape), i1 = flat(u1, right.shape);
              const prod = [
                { id: x.id, i: i0, c: u0, role: "factor " + j, value: value(x, i0) },
                { id: right.id, i: i1, c: u1, role: "factor " + j, value: value(right, i1) },
              ];
              check.terms.push(prod);
              step(prod.map(p => fmt(p.value)).join(" × "));
            }
            step("Compare with " + (inv ? "identity I" : target.id) + "[" + check.c + "] = " + fmt(check.observed));
            break;
          }
          if (eig) {
            const evals = T[op.outputs[0]], vecs = T[op.outputs[1]];
            if (!vecs?.numel || !evals?.numel || n === "linalg_eig") break;
            const row = output === 1 ? c.at(-2) : 0, col = output === 1 ? c.at(-1) : 0;
            const check = { id: x.id, c: [...prefix, row, col], i: flat([...prefix, row, col], x.shape), observed: value(x, flat([...prefix, row, col], x.shape)), terms: [] };
            result.check = check;
            for (let j = 0; j < cols; j++) {
              if (j >= limit) throw STOP;
              const refs = [[vecs, [...prefix, row, j]], [evals, [...prefix, j]], [vecs, [...prefix, col, j]]];
              const product = refs.map(([t, u]) => { const index = flat(u, t.shape); return { id: t.id, i: index, c: u, role: "factor " + j, value: value(t, index) }; });
              check.terms.push(product);
              step(product.map(p => fmt(p.value)).join(" × "));
            }
            step("Compare with captured " + x.id + "[" + check.c + "] = " + fmt(check.observed));
            break;
          }
          // An identity check, never edges from A into a particular singular vector.
          const left = T[op.outputs[0]],
            right = T[op.outputs.at(-1)];
          const middle = qr ? null : T[op.outputs[1]];
          const k = qr ? right.shape.at(-2) : middle.shape.at(-1);
          const row = output === 0 ? c.at(-2) : 0,
            col = id === right.id ? c.at(-1) : 0;
          if (!left.numel || !m || !cols || row >= m || col >= cols) break;
          const check = {
            id: x.id,
            c: [...prefix, row, col],
            terms: []
          };
          check.i = flat(check.c, x.shape);
          check.observed = value(x, check.i);
          result.check = check;
          for (let j = 0; j < k; j++) {
            if (j >= limit) throw STOP;
            const refs = [
              [left, [...prefix, row, j]], ...(qr ? [] : [
                [middle, [...prefix, j]]
              ]), [right, [...prefix, j, col]]
            ];
            const product = refs.map(([t, u]) => {
              const index = flat(u, t.shape);
              return {
                id: t.id,
                i: index,
                c: u,
                role: "factor " + j,
                value: value(t, index)
              };
            });
            check.terms.push(product);
            step(product.map(p => fmt(p.value)).join(" × "));
          }
          step("Compare with captured " + x.id + "[" + check.c + "] = " + fmt(check.observed));
          break;
        }
        case "sparsify": {
          read(x, c);
          const indices = y.sparse.indices;
          const stored = indices.findIndex(u => u.every((k, j) => c[j] === k));
          result.formula = stored < 0 ? "implicit zero" : "stored entry " + stored;
          break;
        }
        case "repeats": {
          let end = 0;
          for (let j = 0; j < x.numel; j++) {
            const count = requireIndex(read(x, coords(j, x.shape), "count"));
            end += count;
            step("prefix " + end);
            if (i < end) {
              result.calculated = j;
              result.formula = "first prefix > " + i + " at " + j;
              break;
            }
          }
          break;
        }
        case "nonzero": {
          if (!r) break;
          const u = range(r).map(k => requireIndex(value(y, c[0] * r + k)));
          const end = flat(u, x.shape);
          result.formula = "coordinate " + c[1] + " of nonzero #" + c[0];
          for (let j = 0; j <= end; j++) read(x, coords(j, x.shape), j === end ? "match" : "prefix");
          break;
        }
        case "dropout": {
          const mask = value(T[op.outputs[1]], i);
          if (output) {
            result.formula = "observed Bernoulli mask";
            break;
          }
          const input = read(x, c);
          result.formula = "mask " + fmt(mask) + " × " + fmt(input) + (a.train === false || a.p === 1 ? "" :
            " ÷ " + fmt(1 - a.p));
          break;
        }
        case "sparse": {
          if (n === "_sparse_addmm") {
            let total = 0;
            const columns = new Set(b.sparse.indices.filter(u => u[0] === c[0]).map(u => u[1]));
            for (const k of columns) {
              const left = read(b, [c[0], k], "stored sum"),
                right = read(z, [k, c[1]], "factor");
              total += real(left) * real(right);
              step(fmt(left) + " × " + fmt(right) + "   Σ " + fmt(total));
            }
            result.calculated = a.alpha * total + (a.beta ? a.beta * real(read(x, broadcast(c, x.shape),
              "bias")) : 0);
            result.formula = "α Σ stored × dense + β bias";
            break;
          }
          const structure = n === "_sparse_coo_tensor_with_dims_and_tensors" ? y : x;
          const slots = structure.sparse.indices.flatMap((u, j) => u.every((v, k) => v === c[k]) ? [j] : []);
          result.formula = slots.length ? "stored sum · " + slots.map(j => fmt(structure.sparse.values[j])).join(
            " + ") : "implicit zero";
          if (structure === y) {
            for (const j of slots) {
              for (let k = 0; k < c.length; k++) read(x, [k, j], "COO index");
              read(b, [j], "stored");
            }
          } else read(x, c, slots.length ? "stored sum" : "implicit");
          break;
        }
        case "source":
          result.formula = y.unknown ?? n + "(" + parameters.join(", ") + ")";
          break;
        case "bytes":
          overlap(x);
          break;
        case "map": {
          if (n === "repeat_interleave" && op.attrs?.repeat_map) {
            const k = op.attrs.repeat_map[i];
            const u = coords(k, x.shape);
            read(x, u);
            result.formula = "repeat_interleave(" + x.id + "[" + u.join() + "])";
            break;
          }
          if (n === "view_as_complex") {
            read(x, [...c, 0], "real");
            read(x, [...c, 1], "imaginary");
            break;
          }
          const source = n === "copy" ? b : x;
          const u = reindex(n, a, source, y, c, i);
          if (u) {
            read(source, u);
            result.formula = n + "(" + source.id + "[" + u.join() + "])";
            if (n === "view_as_real") result.formula += c.at(-1) ? " imaginary" : " real";
          } else result.formula = "zero outside retained region";
          break;
        }
        case "point": {
          if (n === "fill") {
            result.formula = "fill " + fmt(scalar(a.value));
            break;
          }
          if (n === "where") {
            const test = read(x, broadcast(c, x.shape), "condition");
            if (test === null) throw Error("Unknown condition");
            const chosen = scalar(test ? a.self : a.other);
            result.formula = "where(" + test + ") → " + fmt(chosen);
            if (typeof chosen === "number") result.calculated = chosen;
            break;
          }
          if (n === "glu") {
            const k = axis(a.dim ?? -1, x.rank),
              half = y.shape[k];
            const u0 = c.slice(),
              u1 = c.slice();
            u1[k] += half;
            const v0 = real(read(x, u0, "linear")),
              v1 = real(read(x, u1, "gate"));
            result.formula = fmt(v0) + " × σ(" + fmt(v1) + ")";
            result.calculated = v0 / (1 + Math.exp(-v1));
            break;
          }
          if (n === "quantize_per_tensor" || n === "dequantize") {
            const qt = n === "dequantize" ? x : y;
            const code = qt.integer_codes?.[i],
              scale = qt.quantization?.scale;
            if (code != null && scale != null) result.quant = {
              code,
              scale,
              zero: qt.quantization.zero_point
            };
          }
          const vs = ins.map(t => read(t, broadcast(c, t.shape)));
          const grad = real(vs[0]),
            saved = real(vs[1]);
          if (n === "tanh_backward" || n === "sigmoid_backward" || n === "threshold_backward") {
            const derivative = n === "tanh_backward" ? 1 - saved ** 2 : n === "sigmoid_backward" ? saved * (1 -
              saved) : Number(saved > a.threshold);
            const rule = n === "tanh_backward" ? "1 − y²" : n === "sigmoid_backward" ? "y(1 − y)" : "1[x > " + fmt(a
              .threshold) + "]";
            result.formula = "g × " + rule;
            result.calculated = grad * derivative;
            result.derivative = derivative;
            step(rule + " = " + fmt(derivative));
            step(fmt(grad) + " × " + fmt(derivative));
            break;
          }
          if (n === "mse_loss_backward") {
            const scale = a.reduction === 1 ? 2 / b.numel : 2;
            result.formula = fmt(grad) + " × " + fmt(scale) + " × (" + fmt(saved) + " − " + fmt(vs[2]) + ")";
            result.calculated = grad * scale * (saved - real(vs[2]));
            break;
          }
          const symbols = {
            add: "+",
            sub: "−",
            mul: "×",
            div: "÷",
            pow: "^"
          };
          const left = fmt(a.self?.tensor ? vs[0] : a.self ?? vs[0]);
          const right = fmt(a.exponent?.tensor ? vs.at(-1) : a.exponent ?? vs[1]);
          const x0 = real(a.self?.tensor ? vs[0] : a.self ?? vs[0]);
          const x1 = real(a.exponent?.tensor ? vs.at(-1) : a.exponent?.tensor === undefined && a.exponent != null ?
            a.exponent : a.other?.tensor ? vs[1] : a.other ?? vs[1]);
          if (n === "addcmul" || n === "addcdiv") {
            const [u, v, w] = vs.map(real);
            result.formula = fmt(u) + " + " + a.value + " × " + fmt(v) + (n === "addcmul" ? " × " : " ÷ ") + fmt(w);
            result.calculated = u + a.value * (n === "addcmul" ? v * w : v / w);
          } else if (n === "lerp") {
            const weight = a.weight?.tensor ? vs[2] : a.weight;
            result.formula = fmt(vs[0]) + " + " + fmt(weight) + " × (" + fmt(vs[1]) + " − " + fmt(vs[0]) + ")";
            result.calculated = real(vs[0]) + real(weight) * (real(vs[1]) - real(vs[0]));
          } else if (symbols[n] && !a.rounding_mode) {
            const alpha = a.alpha ?? 1;
            const rhs = n === "pow" ? right : fmt(a.other?.tensor ? vs[1] : a.other);
            result.formula = left + " " + symbols[n] + " " + (alpha === 1 ? "" : fmt(alpha) + " × ") + rhs;
            if (!ins.some(t => t.dtype.startsWith("complex"))) {
              if (n === "add") result.calculated = x0 + real(alpha) * x1;
              else if (n === "sub") result.calculated = x0 - real(alpha) * x1;
              else if (n === "mul") result.calculated = x0 * x1;
              else if (n === "div" && x1 !== 0) result.calculated = x0 / x1;
              else if (n === "pow") result.calculated = Math.pow(x0, x1);
            }
          } else {
            result.formula = n + "(" + [...vs.map(fmt), ...parameters].join(", ") + ")";
            const cVal = evalScalarPoint(n, a, vs, x0, x1, ins);
            if (cVal && typeof cVal === "object") result.complex = cVal;
            else if (typeof cVal === "boolean" || (typeof cVal === "number" && Number.isFinite(cVal))) result
              .calculated = cVal;
          }
          break;
        }
        case "assemble": {
          const u = c.slice();
          if (n === "cat" || n === "hstack" || n === "vstack" || n === "dstack" || n === "column_stack" || n ===
            "row_stack") {
            const k = n === "cat" ? axis(a.dim, c.length) : n === "hstack" ? (ins[0].rank === 1 ? 0 : 1) : n ===
              "dstack" ? 2 : 0;
            let j = 0;
            while (j < ins.length - 1 && (ins[j].numel === 0 || (u[k] ?? 0) >= (ins[j].shape[k] ?? 1))) {
              if (ins[j].numel) u[k] -= (ins[j].shape[k] ?? 1);
              j++;
            }
            read(ins[j], u);
          } else if (n === "stack") {
            const [j] = u.splice(axis(a.dim, c.length), 1);
            read(ins[j], u);
          } else if (n === "unbind") {
            u.splice(d, 0, output);
            read(x, u);
          } else if (n.includes("split") || n.includes("chunk")) {
            const k = n === "hsplit" ? (x.rank === 1 ? 0 : 1) : n === "vsplit" ? 0 : n === "dsplit" ? 2 : d;
            u[k] += sum(op.outputs.slice(0, output).map(id2 => T[id2].shape[k]));
            read(x, u);
          } else {
            const pad = a.pad ?? a.padding;
            for (let k = 0; k < pad.length / 2; k++) {
              const j = r - 1 - k,
                m = x.shape[j];
              u[j] -= pad[2 * k];
              if (u[j] < 0 || u[j] >= m) {
                if (n.startsWith("constant")) {
                  result.formula = "pad " + fmt(a.value ?? 0);
                  return result;
                }
                u[j] = n.startsWith("reflection") ? (u[j] < 0 ? -u[j] : 2 * m - 2 - u[j]) : Math.min(m - 1, Math
                  .max(0, u[j]));
              }
            }
            read(x, u);
          }
          break;
        }
        case "index": {
          const u = c.slice();
          if (n === "masked_fill") {
            const test = read(b, broadcast(c, b.shape), "mask");
            if (test === null) throw Error("Unknown mask");
            if (test) result.formula = "fill " + fmt(scalar(a.value));
            else read(x, broadcast(c, x.shape));
          } else if (n === "index" || n === "masked_select") {
            read(x, coords(op.attrs.index_map[i], x.shape));
            const indexed = a.indices?.flatMap((v, k) => v ? [k] : []) ?? [];
            const start = indexed.at(-1) - indexed[0] === indexed.length - 1 ? indexed[0] : 0;
            const rank = c.length - (r - indexed.length);
            const boolean = ins.slice(1).some(t => ["bool", "uint8"].includes(t.dtype));
            for (const t of ins.slice(1)) {
              if (boolean) each(t.shape, v => read(t, v, "mask domain"));
              else read(t, broadcast(c.slice(start, start + rank), t.shape), "index");
            }
          } else if (n === "take") {
            const k = requireIndex(read(b, c, "index"));
            read(x, coords(mod(k, x.numel), x.shape));
          } else if (n === "embedding") {
            const k = requireIndex(read(b, c.slice(0, -1), "index"));
            read(x, [k, c.at(-1)]);
          } else {
            const k = requireIndex(read(b, n === "index_select" ? (b.rank ? [c[d] ?? 0] : []) : c, "index"));
            if (r) u[d] = k;
            read(x, u);
          }
          break;
        }
        case "order": {
          const j = requireIndex(value(T[op.outputs[1]], i)),
            u = c.slice();
          if (n === "kthvalue" && !a.keepdim && r) u.splice(d, 0, j);
          else if (r) u[d] = j;
          result.formula = (output ? "index of " : "") + n + " → " + j;
          if (!r) read(x, [], "winner");
          else each([x.shape[d]], ([k]) => {
            u[d] = k;
            read(x, u.slice(), k === j ? "winner" : "candidate");
          });
          break;
        }
        case "scatter": {
          if (n === "index_put") {
            const values = ref(a.values),
              hits = [];
            for (const [j, k] of op.attrs.index_map.entries())
              if (k === i) {
                const u = coords(j, op.attrs.index_shape);
                hits.push(read(values, broadcast(u, values.shape), "write"));
              }
            let base = 0;
            if (a.accumulate || !hits.length) base = real(read(x, c, "base"));
            result.formula = (a.accumulate ? "sum" : "replace") + " · " + hits.length + " writes";
            if (!a.accumulate && hits.length > 1) {
              result.level = "partial";
              result.note = "Collision · no winner inferred";
            } else result.calculated = base + sum(hits.map(real));
            for (const v of a.indices)
              if (v) each(ref(v).shape, u => read(ref(v), u, "index domain"));
            break;
          }
          const idx = ref(a.index),
            src = ref(a.src) ?? ref(a.source);
          if (idx.numel > 32768) throw Error("Index scan exceeds budget");
          const hits = [];
          for (let j = 0; j < idx.numel; j++) {
            const u = coords(j, idx.shape),
              k = requireIndex(value(idx, j));
            if ((n === "index_fill" ? mod(k, y.shape[d]) : k) !== (c[d] ?? 0) || (!n.startsWith("index") && u
                .some((v, l) => l !== d && v !== c[l]))) continue;
            read(idx, u, "index");
            const v = n.startsWith("index") ? c.slice() : u.slice();
            if (n.startsWith("index") && v.length) v[d] = j;
            hits.push(src ? read(src, v, "write") : a.value);
          }
          const method = a.reduce ?? (n.endsWith("add") ? "sum" : "replace");
          const inputs = hits.map(v => real(v) * (a.alpha ?? 1));
          if (!hits.length || (method !== "replace" && a.include_self !== false)) inputs.unshift(real(read(x, c,
            "base")));
          if (inputs.length === 1) result.calculated = inputs[0];
          else if (method === "sum" || method === "add") result.calculated = sum(inputs);
          else if (method === "prod" || method === "multiply") result.calculated = product(inputs);
          else if (method === "mean" && y.dtype.includes("float")) result.calculated = sum(inputs) / inputs
            .length;
          else if (method === "amax") result.calculated = Math.max(...inputs);
          else if (method === "amin") result.calculated = Math.min(...inputs);
          result.formula = hits.length ? method + " · " + hits.length + " writes" : "unchanged";
          if (hits.length > 1) step("collision · " + hits.map(fmt).join(", "));
          if (method === "replace" && hits.length > 1) result.level = "partial";
          if (a.alpha != null) step("source scale " + a.alpha);
          break;
        }
        case "contract": {
          const p = ir.plan,
            env = Object.fromEntries(p.free.map((v, k) => [v, c[k]]));
          let acc = 0;
          result.formula = p.equation + " · Σ over [" + p.contracted.join() + "]";
          each(p.contracted.map(k => p.sizes[k]), (u, j) => {
            p.contracted.forEach((v, k) => env[v] = u[k]);
            const vs = p.operands.map((labels, l) => read(T[p.inputs[l]], labels.map((v, k) => p.shapes[l][
              k
            ] === 1 ? 0 : env[v]), "factor " + j));
            const term = vs.reduce((v, f) => v * real(f), 1);
            acc += term;
            step((n === "vdot" ? "conj(first) · " : "") + vs.map(fmt).join(" × ") + (Number.isNaN(acc) ? "" :
              " = " + fmt(term) + "   Σ " + fmt(acc)));
          });
          let bias = 0;
          if (p.bias && a.beta !== 0) {
            const t = T[p.bias];
            bias = real(read(t, broadcast(c, t.shape), "bias"));
          }
          result.calculated = (a.alpha ?? 1) * acc + (a.beta ?? 1) * bias;
          if (p.bias) step("α " + fmt(a.alpha ?? 1) + " × sum + β " + fmt(a.beta ?? 1) + " × " + fmt(bias));
          break;
        }
        default:
          domain({
            T,
            y,
            i,
            c,
            n,
            a,
            x,
            b,
            z,
            r,
            d,
            ins,
            op,
            ir,
            output,
            result,
            read,
            each,
            step,
            ref
          });
      }
    } catch (err) {
      result.level = "partial";
      result.note = err === STOP ? "Dependency preview capped" : err.message;
      result.truncated = true;
    }
    // Unknown operands must never become numeric zeros or NaNs in a displayed derivation.
    if (result.parents.some(p => p.value === null) || result.check?.terms.some(term => term.some(p => p.value ===
        null))) {
      delete result.calculated;
      delete result.complex;
      result.level = "partial";
      result.note = "Missing operand values · " + result.note;
      result.steps = [];
      result.incomplete = true;
    }
    if (Number.isFinite(result.calculated) && Number.isFinite(result.value)) {
      const error = Math.abs(result.calculated - result.value);
      if (error > 1e-5 * Math.max(1, Math.abs(result.value))) {
        result.difference = error;
        result.note = (result.note ? result.note + " · " : "") +
          "Conceptual arithmetic differs from captured output by " + fmt(error);
      }
    }
    return result;
  }

  function domain(ctx) {
    const {
      T,
      y,
      i,
      c,
      n,
      a,
      x,
      b,
      z,
      r,
      d,
      ins,
      op,
      ir,
      output,
      result,
      read,
      each,
      step,
      ref
    } = ctx;
    const kind = ir.kind;
    if (["conv_vjp", "norm_vjp", "loss", "patch", "grid", "route", "prelu"].includes(kind)) {
      // Subexpressions retain occurrence references into this dependency list.
      result.program = [];
      let previous = 0;
      const emit = (label, expression, v, extra = {}) => {
        const refs = result.parents.slice(previous);
        previous = result.parents.length;
        result.program.push({
          label,
          refs,
          equation: expression + " = " + fmt(v),
          value: v,
          ...extra
        });
        step(expression + " = " + fmt(v));
      };
      result.calculated = global.TensorDomains.evaluate(ctx, emit);
      return;
    }
    if (kind === "window") return windowRule(ctx);
    if (kind === "attention") return attention(ctx);
    if (kind === "interpolate") {
      const dims = a.output_size.length,
        linear = n.includes("linear"),
        pos = [];
      for (let k = 0; k < dims; k++) {
        const j = r - dims + k,
          s = x.shape[j],
          m = y.shape[j],
          scale = a[["scales_d", "scales_h", "scales_w"][3 - dims + k]] ?? a.scales;
        const ratio = scale ? 1 / scale : s / m;
        const f = linear ? (a.align_corners ? (m === 1 ? 0 : c[j] * (s - 1) / (m - 1)) : Math.max(0, ratio * (c[
          j] + 0.5) - 0.5)) : Math.floor(c[j] * ratio);
        pos.push(f);
      }
      let total = 0;
      each(pos.map(() => linear ? 2 : 1), u => {
        let weight = 1;
        const q = pos.map((f, j) => {
          const l = Math.floor(f);
          weight *= u[j] ? f - l : 1 - f + l;
          return Math.min(x.shape[r - dims + j] - 1, l + u[j]);
        });
        if (weight !== 0) {
          const v = read(x, [...c.slice(0, -dims), ...q]);
          result.records.push({
            weight,
            v,
            total: total + weight * real(v)
          });
          step(fmt(weight) + " × " + fmt(v));
          total += weight * real(v);
        }
      });
      result.calculated = total;
      return;
    }
    if (kind === "normalize") {
      const group = n === "native_group_norm",
        batch = n === "native_batch_norm",
        rms = n.includes("rms_norm"),
        inst = n === "instance_norm",
        norm = a.normalized_shape;
      const axes = batch ? range(r).filter(k => k !== 1) : inst ? range(r).slice(2) : group ? range(r).slice(1) :
        range(r).slice(-(norm?.length ?? 1));
      result.formula = n + " · axes [" + axes.join() + "]";
      const channel = batch ? (output ? c[0] : c[1]) : c[1];
      const width = group ? x.shape[1] / a.group : 0;
      const g = group ? (output ? c[1] : Math.floor(channel / width)) : 0;
      const base = batch ? range(r).map(k => k === 1 ? channel : 0) : group ? [c[0], ...Array(r - 1).fill(0)] : c
        .slice();
      let mean = 0,
        inv;
      if (rms) {
        const vs = [];
        each(axes.map(k => x.shape[k]), u => {
          const v = base.slice();
          axes.forEach((k, j) => v[k] = u[j]);
          vs.push(real(read(x, v)));
        });
        const msq = sum(vs.map(v => v * v)) / vs.length;
        inv = 1 / Math.sqrt(msq + (a.eps ?? 1e-5));
        step("rms² " + fmt(msq) + " · reciprocal rms " + fmt(inv));
        const weight = ref(a.weight) ? real(read(ref(a.weight), c.slice(-(norm?.length ?? 1)), "scale")) : 1;
        result.norm = {
          mean,
          inv,
          weight,
          variance: msq,
          eps: a.eps,
          rms: true,
          input: value(x, i),
          bias: 0
        };
        result.calculated = real(value(x, i)) * inv * weight;
        return;
      }
      result.norm = {
        eps: a.eps
      };
      if (batch && !a.training) {
        read(x, c, "normalized input");
        mean = real(read(ref(a.running_mean), [channel], "running mean"));
        result.norm.variance = real(read(ref(a.running_var), [channel], "running variance"));
        inv = 1 / Math.sqrt(result.norm.variance + a.eps);
      } else {
        const vs = [];
        each(axes.map(k => group && k === 1 ? width : x.shape[k]), u => {
          const v = base.slice();
          axes.forEach((k, j) => v[k] = u[j] + (group && k === 1 ? g * width : 0));
          vs.push(real(read(x, v)));
        });
        mean = sum(vs) / vs.length;
        const variance = sum(vs.map(v => (v - mean) ** 2)) / vs.length;
        result.norm.variance = variance;
        step("variance " + fmt(variance) + " · ε " + fmt(a.eps));
        inv = 1 / Math.sqrt(variance + a.eps);
      }
      Object.assign(result.norm, {
        mean,
        inv,
        output
      });
      step("mean " + fmt(mean) + " · reciprocal std " + fmt(inv) + (group ? " · group " + g : ""));
      if (output) {
        result.calculated = output === 1 ? mean : inv;
        return;
      }
      const tail = batch || group ? [channel] : c.slice(-norm.length);
      const weight = ref(a.weight) ? real(read(ref(a.weight), tail, "scale")) : 1;
      const bias = ref(a.bias) ? real(read(ref(a.bias), tail, "bias")) : 0;
      Object.assign(result.norm, {
        weight,
        bias,
        input: value(x, i)
      });
      result.calculated = (real(value(x, i)) - mean) * inv * weight + bias;
      step("(x − mean) × rstd × " + fmt(weight) + " + " + fmt(bias));
      return;
    }
    if (n === "trace") {
      each([Math.min(...x.shape)], ([k]) => read(x, [k, k]));
      return;
    }
    const loss = n.endsWith("_loss");
    const raw = loss && a.reduction === 0 ? [] : a.dim;
    const axes = !r ? [] : loss && a.reduction === 0 ? [] : raw == null || Array.isArray(raw) && !raw.length ?
      range(r) : [raw].flat().map(k => axis(k, r));
    const keep = a.keepdim || ["scan", "softmax", "fourier"].includes(kind);
    let tail = 0;
    const base = x.shape.map((_, k) => axes.includes(k) ? 0 : c[keep ? k : tail++]);
    const sizes = axes.map(k => kind === "scan" ? c[k] + 1 : x.shape[k]);
    result.formula = n + " · axes [" + axes.join() + "]" + (output ? " · output " + output : "");
    if (kind === "fourier") step("Normalization code " + a.normalization + " · " + (a.forward === false || n ===
      "_fft_c2r" ? "inverse" : "forward"));
    if (kind === "fourier" && n !== "_fft_c2r") {
      const count = product(sizes),
        scale = a.normalization === 1 ? 1 / Math.sqrt(count) : a.normalization === 2 ? 1 / count : 1;
      let re = 0,
        im = 0;
      each(sizes, u => {
        const q = base.slice();
        axes.forEach((k, j) => q[k] = u[j]);
        const v = read(x, q),
          theta = (a.forward === false ? 2 : -2) * Math.PI * sum(axes.map((k, j) => u[j] * c[k] / sizes[j]));
        const ar = real(v?.re ?? v),
          ai = real(v?.im ?? 0);
        re += scale * (ar * Math.cos(theta) - ai * Math.sin(theta));
        im += scale * (ar * Math.sin(theta) + ai * Math.cos(theta));
        result.records.push({
          theta,
          scale,
          re,
          im
        });
        step(fmt(v) + " × exp(i × " + fmt(theta) + ") × " + fmt(scale));
      });
      result.complex = {
        re,
        im
      };
      step("DFT sum ≈ " + fmt(result.complex));
      return;
    }
    const vs = [],
      ys = [];
    each(sizes, u => {
      const q = base.slice();
      axes.forEach((k, j) => q[k] = u[j]);
      const v = real(read(x, q));
      if (loss) {
        const diff = v - real(read(b, q));
        vs.push(n === "mse_loss" ? diff * diff : Math.abs(diff));
      } else vs.push(v);
      if (kind === "softmax" && b) ys.push(real(read(b, q, "saved output")));
    });
    if (kind === "softmax") {
      const log = n.includes("log"),
        input = real(value(x, i));
      if (b) {
        const total = log ? sum(vs) : sum(vs.map((v, k) => v * ys[k]));
        result.calculated = log ? input - Math.exp(real(value(b, i))) * total : real(value(b, i)) * (input -
          total);
        result.softmax = {
          backward: true,
          total,
          log,
          input,
          saved: value(b, i)
        };
        step(log ? "g − exp(y) × Σg" : "y × (g − Σ(g × y))");
        return;
      }
      const m = Math.max(...vs),
        den = sum(vs.map(v => Math.exp(v - m)));
      result.softmax = {
        m,
        den,
        log,
        input
      };
      step("max " + fmt(m));
      step(fmt(input) + " − " + fmt(m) + " = " + fmt(input - m));
      step("exp " + fmt(Math.exp(input - m)));
      step("sum of exponentials " + fmt(den));
      step("reuse denominator across axis " + d);
      result.calculated = log ? input - m - Math.log(den) : Math.exp(input - m) / den;
      step(log ? "shifted − log(sum)" : "exp(shifted) ÷ sum");
    } else if (["sum", "mean", "prod", "cumsum", "cumprod", "nansum", "nanmean"].includes(n) || loss && n !==
      "smooth_l1_loss") {
      const mul = n.includes("prod");
      const clean = n.startsWith("nan") ? vs.filter(v => !Number.isNaN(v)) : vs;
      let acc = mul ? 1 : 0;
      for (const v of clean) {
        acc = mul ? acc * v : acc + v;
        step("partial " + fmt(acc));
      }
      result.calculated = (n === "mean" || n === "nanmean" || (loss && a.reduction === 1)) ? acc / clean.length :
        acc;
    } else if (["amax", "amin", "max", "min", "cummax", "cummin", "argmax", "argmin"].includes(n)) {
      const isMin = n.includes("min");
      let best = isMin ? Infinity : -Infinity,
        bestIdx = 0;
      vs.forEach((v, idx) => {
        if (isMin ? v < best : v > best) {
          best = v;
          bestIdx = idx;
        }
      });
      if (vs.some(Number.isNaN)) return;
      if (vs.length) {
        step((isMin ? "min " : "max ") + fmt(best) + " at " + bestIdx);
        if (!output) result.calculated = (n === "argmax" || n === "argmin") ? bestIdx : best;
      }
    } else if (["var", "std", "var_mean", "std_mean"].includes(n) && vs.length) {
      const m = sum(vs) / vs.length;
      const corr = a.correction ?? (a.unbiased === false ? 0 : 1);
      const v = sum(vs.map(x0 => (x0 - m) ** 2)) / Math.max(0, vs.length - corr);
      step("mean " + fmt(m) + " · var " + fmt(v));
      if (!output) result.calculated = n.startsWith("std") ? Math.sqrt(v) : v;
      else if (output === 1) result.calculated = m;
    } else if ((n === "norm" || n === "linalg_vector_norm") && vs.length) {
      const p = real(a.ord ?? a.p ?? 2);
      result.calculated = p === Infinity ? Math.max(...vs.map(Math.abs)) : p === -Infinity ? Math.min(...vs.map(Math
        .abs)) : p === 0 ? vs.filter(v => v !== 0).length : Math.pow(sum(vs.map(v => Math.pow(Math.abs(v), p))),
        1 / p);
    } else if (n === "logsumexp" || n === "logcumsumexp") {
      if (vs.length) {
        const m = Math.max(...vs);
        result.calculated = m + Math.log(sum(vs.map(v => Math.exp(v - m))));
      }
    } else if (n === "count_nonzero") {
      result.calculated = vs.filter(v => v !== 0).length;
    }
  }

  function evalScalarPoint(n, a, vs, x0, x1, ins) {
    if (vs.some(v => v === null || typeof v === "string" && /^-?\d+$/.test(v))) return null;
    if (n.startsWith("bitwise_") && ins.some(t => t.dtype !== "int32" && t.dtype !== "bool")) return null;
    if (ins.some(t => t.dtype.startsWith("complex"))) {
      if (n === "real") return vs[0]?.re;
      if (n === "imag") return vs[0]?.im;
      if (n === "abs") return vs[0] && Math.hypot(vs[0].re, vs[0].im);
      if (n === "angle") return vs[0] && Math.atan2(vs[0].im, vs[0].re);
      if (n === "_conj" || n === "conj") return vs[0] && {
        re: vs[0].re,
        im: -vs[0].im
      };
      return null;
    }
    switch (n) {
      case "complex":
        return {
          re: x0, im: x1
        };
      case "polar":
        return {
          re: x0 * Math.cos(x1), im: x0 * Math.sin(x1)
        };
      case "div":
      case "true_divide":
        return a.rounding_mode === "floor" ? Math.floor(x0 / x1) : a.rounding_mode === "trunc" ? Math.trunc(x0 /
          x1) : x0 / x1;
      case "eq":
        return x0 === x1;
      case "ne":
        return x0 !== x1;
      case "lt":
        return x0 < x1;
      case "le":
        return x0 <= x1;
      case "gt":
        return x0 > x1;
      case "ge":
        return x0 >= x1;
      case "logical_and":
        return Boolean(x0 && x1);
      case "logical_or":
        return Boolean(x0 || x1);
      case "logical_xor":
        return Boolean(x0) !== Boolean(x1);
      case "logical_not":
        return !x0;
      case "bitwise_and":
        return (x0 | 0) & (x1 | 0);
      case "bitwise_or":
        return (x0 | 0) | (x1 | 0);
      case "bitwise_xor":
        return (x0 | 0) ^ (x1 | 0);
      case "bitwise_not":
        return typeof vs[0] === "boolean" ? !vs[0] : ~(x0 | 0);
      case "bitwise_left_shift":
        return (x0 | 0) << (x1 | 0);
      case "bitwise_right_shift":
        return (x0 | 0) >> (x1 | 0);
      case "isnan":
        return Number.isNaN(x0);
      case "isinf":
        return x0 === Infinity || x0 === -Infinity;
      case "isfinite":
        return Number.isFinite(x0);
      case "rsub":
        return x1 - real(a.alpha ?? 1) * x0;
      case "floor_divide":
        return Math.floor(x0 / x1);
      case "remainder":
        return ((x0 % x1) + x1) % x1;
      case "fmod":
        return x0 % x1;
      case "neg":
      case "negative":
        return -x0;
      case "positive":
        return x0;
      case "abs":
        return Math.abs(x0);
      case "sign":
      case "sgn":
        return Math.sign(x0);
      case "reciprocal":
        return 1 / x0;
      case "square":
        return x0 * x0;
      case "sqrt":
        return Math.sqrt(x0);
      case "rsqrt":
        return 1 / Math.sqrt(x0);
      case "exp":
        return Math.exp(x0);
      case "exp2":
        return Math.pow(2, x0);
      case "expm1":
        return Math.expm1(x0);
      case "log":
        return Math.log(x0);
      case "log2":
        return Math.log2(x0);
      case "log10":
        return Math.log10(x0);
      case "log1p":
        return Math.log1p(x0);
      case "sin":
        return Math.sin(x0);
      case "cos":
        return Math.cos(x0);
      case "tan":
        return Math.tan(x0);
      case "asin":
        return Math.asin(x0);
      case "acos":
        return Math.acos(x0);
      case "atan":
        return Math.atan(x0);
      case "atan2":
        return Math.atan2(x0, x1);
      case "hypot":
        return Math.hypot(x0, x1);
      case "sinh":
        return Math.sinh(x0);
      case "cosh":
        return Math.cosh(x0);
      case "tanh":
        return Math.tanh(x0);
      case "asinh":
        return Math.asinh(x0);
      case "acosh":
        return Math.acosh(x0);
      case "atanh":
        return Math.atanh(x0);
      case "floor":
        return Math.floor(x0);
      case "ceil":
        return Math.ceil(x0);
      case "round": {
        if (a.decimals) return null;
        const lo = Math.floor(x0);
        return x0 - lo === .5 ? lo + (Math.abs(lo) % 2) : Math.round(x0);
      }
      case "trunc":
        return Math.trunc(x0);
      case "frac":
        return x0 - Math.trunc(x0);
      case "deg2rad":
        return x0 * (Math.PI / 180);
      case "rad2deg":
        return x0 * (180 / Math.PI);
      case "erf":
      case "special_erf":
        return erfApprox(x0);
      case "erfc":
      case "special_erfc":
        return 1 - erfApprox(x0);
      case "sinc":
        return x0 === 0 ? 1 : Math.sin(Math.PI * x0) / (Math.PI * x0);
      case "maximum":
      case "fmax":
        return Math.max(x0, x1);
      case "minimum":
      case "fmin":
        return Math.min(x0, x1);
      case "copysign":
        return Math.abs(x0) * (x1 < 0 ? -1 : 1);
      case "logaddexp":
        return Math.max(x0, x1) + Math.log1p(Math.exp(-Math.abs(x0 - x1)));
      case "logaddexp2":
        return Math.max(x0, x1) + Math.log2(1 + Math.pow(2, -Math.abs(x0 - x1)));
      case "clamp":
      case "clip": {
        const lo = a.min != null ? real(a.min) : -Infinity;
        const hi = a.max != null ? real(a.max) : Infinity;
        return Math.min(hi, Math.max(lo, x0));
      }
      case "clamp_min":
        return Math.max(real(a.min), x0);
      case "clamp_max":
        return Math.min(real(a.max), x0);
      case "relu":
        return Math.max(0, x0);
      case "relu6":
        return Math.min(6, Math.max(0, x0));
      case "leaky_relu":
        return x0 > 0 ? x0 : x0 * real(a.negative_slope ?? 0.01);
      case "elu": {
        const al = real(a.alpha ?? 1),
          sc = real(a.scale ?? 1),
          isc = real(a.input_scale ?? 1);
        return x0 > 0 ? sc * x0 : sc * al * Math.expm1(x0 * isc);
      }
      case "celu": {
        const al = real(a.alpha ?? 1);
        return Math.max(0, x0) + Math.min(0, al * Math.expm1(x0 / al));
      }
      case "selu":
        return 1.0507009873554805 * (x0 > 0 ? x0 : 1.6732632423543773 * Math.expm1(x0));
      case "sigmoid":
        return 1 / (1 + Math.exp(-x0));
      case "hardsigmoid":
        return Math.min(1, Math.max(0, x0 / 6 + 0.5));
      case "hardswish":
        return x0 <= -3 ? 0 : x0 >= 3 ? x0 : x0 * (x0 + 3) / 6;
      case "hardtanh":
        return Math.min(real(a.max_val ?? 1), Math.max(real(a.min_val ?? -1), x0));
      case "silu":
        return x0 / (1 + Math.exp(-x0));
      case "gelu":
        if (a.approximate === "tanh") {
          return 0.5 * x0 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x0 + 0.044715 * x0 * x0 * x0)));
        }
        return 0.5 * x0 * (1 + erfApprox(x0 / Math.SQRT2));
      case "mish":
        return x0 * Math.tanh(Math.log1p(Math.exp(x0)));
      case "softplus": {
        const beta = real(a.beta ?? 1),
          thr = real(a.threshold ?? 20);
        return x0 * beta > thr ? x0 : Math.log1p(Math.exp(beta * x0)) / beta;
      }
      case "softsign":
        return x0 / (1 + Math.abs(x0));
      case "threshold":
        return x0 > real(a.threshold ?? 0) ? x0 : real(a.value ?? 0);
      case "tanh_backward":
        return x0 * (1 - x1 * x1);
      case "sigmoid_backward":
        return x0 * x1 * (1 - x1);
      case "threshold_backward":
        return x1 > real(a.threshold ?? 0) ? x0 : 0;
      case "silu_backward": {
        const s = 1 / (1 + Math.exp(-x1));
        return x0 * s * (1 + x1 * (1 - s));
      }
      default:
        return null;
    }
  }

  function windowRule({
    T,
    y,
    i,
    c,
    n,
    a,
    x,
    b,
    z,
    r,
    op,
    output,
    result,
    read,
    each,
    step
  }) {
    const pool = n.includes("pool"),
      adaptive = n.includes("adaptive"),
      max = n.includes("max");
    const dims = pool ? Number(n.match(/(\d)d/)[1]) : b.shape.length - 2;
    const kernel = pool ? a.kernel_size : b.shape.slice(2);
    const out = c.slice(-dims),
      space = x.shape.slice(-dims);
    const stride = a.stride?.length ? a.stride : kernel;
    const start = out.map((v, k) => adaptive ? Math.floor(v * space[k] / y.shape.at(k - dims)) :
      v * stride[k] - (a.padding?.[k] ?? 0));
    const size = adaptive ? out.map((v, k) => Math.ceil((v + 1) * space[k] / y.shape.at(k - dims)) - start[k]) :
      kernel;
    const channels = x.shape[r - dims - 1],
      oc = c.at(-dims - 1),
      groups = a.groups ?? 1;
    const first = pool ? oc : Math.floor(oc / (y.shape.at(-dims - 1) / groups)) * (channels / groups);
    const prefix = c.slice(0, -dims - 1);
    const winner = max && op.outputs[1] ? value(T[op.outputs[1]], i) : null;
    let total = 0,
      den = 0,
      peak = -Infinity;
    result.formula = pool ? n : "Σ input × kernel" + (z ? " + bias" : "");
    each([pool ? 1 : channels / groups, ...size], ([ch, ...u]) => {
      const pos = u.map((v, k) => {
        const delta = v * (a.dilation?.[k] ?? 1);
        return a.transposed ? (out[k] + a.padding[k] - delta) / stride[k] : start[k] + delta;
      });
      if (pos.some((v, k) => !Number.isInteger(v) || v < 0 || v >= space[k])) {
        if (pool && a.count_include_pad && pos.every((v, k) => v >= -a.padding[k] && v < space[k] + a
            .padding[k])) den++;
        return;
      }
      den++;
      const v = read(x, [...prefix, first + ch, ...pos], max ? (winner === flat(pos, space) ? "winner" :
        "candidate") : "input");
      if (pool) {
        total += real(v);
        peak = Math.max(peak, real(v));
      } else {
        const w = read(b, a.transposed ? [first + ch, oc % b.shape[1], ...u] : [oc, ch, ...u], "weight");
        total += real(v) * real(w);
        step(fmt(v) + " × " + fmt(w) + "   Σ " + fmt(total));
      }
    });
    if (!pool && z) {
      const bias = read(z, [oc], "bias");
      step("bias " + fmt(bias));
      total += real(bias);
    }
    if (pool) result.pool = {
      winner,
      max,
      output,
      divisor: a.divisor_override ?? den
    };
    if (pool && !max) step("divisor " + (a.divisor_override ?? den));
    result.calculated = max ? (output ? winner : peak) : pool ? total / (a.divisor_override ?? den) : total;
  }

  function attention({
    y,
    c,
    a,
    x,
    b,
    z,
    output,
    result,
    read,
    each,
    step,
    ref
  }) {
    const prefix = c.slice(0, output ? -1 : -2),
      row = c.at(output ? -1 : -2);
    const width = x.shape.at(-1),
      tokens = b.shape.at(-2),
      scale = a.scale ?? 1 / Math.sqrt(width);
    const mask = ref(a.attn_mask),
      scores = [],
      values = [];
    const q = [];
    result.formula = output ? "log Σ exp(score)" : "softmax(Q Kᵀ × scale + mask) V";
    each([width], ([k]) => q.push(real(read(x, [...prefix, row, k], "query"))));
    const kv = prefix.slice();
    if (a.enable_gqa) kv[kv.length - 1] = Math.floor(kv.at(-1) * b.shape.at(-3) / x.shape.at(-3));
    each([tokens], ([j]) => {
      if (a.is_causal && j > row) {
        step("token " + j + " · masked");
        return;
      }
      const m = mask ? read(mask, broadcast([...prefix, row, j], mask.shape), "mask") : 0;
      let dot = 0;
      for (let k = 0; k < width; k++) dot += q[k] * real(read(b, broadcast([...kv, j, k], b.shape), "key " +
        j));
      const score = dot * scale + (typeof m === "boolean" ? (m ? 0 : -Infinity) : real(m));
      scores.push(score);
      result.records.push({
        token: j,
        score,
        dot,
        scale,
        mask: m
      });
      step("token " + j + " · " + fmt(dot) + " × " + fmt(scale) + " + mask → " + fmt(score));
      if (!output) values.push(real(read(z, broadcast([...kv, j, c.at(-1)], z.shape), "value " + j)));
    });
    const peak = Math.max(...scores),
      exps = scores.map(s => Math.exp(s - peak)),
      den = sum(exps);
    if (output) {
      result.calculated = peak + Math.log(den);
      return;
    }
    let acc = 0;
    exps.forEach((e, j) => {
      acc += e / den * values[j];
      Object.assign(result.records[j], {
        p: e / den,
        v: values[j],
        acc
      });
      step("p " + fmt(e / den) + " × " + fmt(values[j]) + "   Σ " + fmt(acc));
    });
    result.calculated = acc;
  }

  /** Forward inversion with an explicit, resumable work budget. */
  function consumers(trace, id, i, cursor = 0, budget = 128) {
    const matches = [],
      gaps = new Set();
    let pos = 0;
    for (const k of trace.tensors[id].consumers ?? [])
      for (const dest of trace.ops[k].outputs) {
        const t = trace.tensors[dest];
        if (pos + t.numel <= cursor) {
          pos += t.numel;
          continue;
        }
        if (trace.ops[k].ir?.kind === "opaque") {
          gaps.add(k);
          pos += t.numel;
          continue;
        }
        for (let j = Math.max(0, cursor - pos); j < t.numel; j++) {
          if (budget-- <= 0) return {
            matches,
            next: pos + j,
            gaps: [...gaps]
          };
          const dep = inspect(trace, dest, j);
          if (dep.truncated) gaps.add(k);
          if (dep.parents.some(p => p.id === id && p.i === i)) matches.push({
            id: dest,
            i: j,
            op: k
          });
        }
        pos += t.numel;
      }
    return {
      matches,
      next: null,
      gaps: [...gaps]
    };
  }
  global.Lineage = {
    inspect,
    consumers,
    fmt,
    broadcast
  };
})(globalThis);