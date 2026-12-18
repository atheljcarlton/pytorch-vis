/** Spatial domains, indexed losses and vector–Jacobian products. */
(function(global) {
  "use strict";
  const {
    flat,
    coords,
    product
  } = Geometry;
  const {
    broadcast,
    fmt: f
  } = Lineage;
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const sum = a => a.reduce((x, y) => x + y, 0);
  const inside = (p, shape) => p.every((x, d) => Number.isInteger(x) && x >= 0 && x < shape[d]);
  const readNumber = (read, t, p, role) => {
    const v = read(t, p, role);
    if (v === null || typeof v === "object") throw Error("Operand unavailable or non-real");
    return v === "inf" ? Infinity : v === "-inf" ? -Infinity : Number(v);
  };
  const outputSlot = ({
    a,
    output
  }) => a.output_mask.flatMap((keep, i) => keep ? [i] : [])[output];

  function conv_vjp(ctx, emit) {
    const {
      x: dy,
      b: x,
      z: w,
      a,
      c,
      read,
      result,
      each
    } = ctx;
    const slot = outputSlot(ctx),
      kernel = w.shape.slice(2),
      spatial = x.shape.slice(2),
      out = dy.shape.slice(2);
    const ci = w.shape[1],
      co = w.shape[0] / a.groups;
    let acc = 0;
    result.formula = ["∂x = Σ g × kernel", "∂W = Σ g × input", "∂b = Σ g"][slot];

    function add(grad, weight) {
      const term = grad * weight,
        prev = acc;
      acc += term;
      const badge = slot === 2 ? f(grad) : f(grad) + " × " + f(weight);
      emit("Accumulate", f(prev) + " + " + badge, acc, {
        prev,
        acc,
        term,
        badge
      });
    }
    if (slot === 0) {
      const group = Math.floor(c[1] / ci);
      each([co, ...kernel], ([o, ...k]) => {
        const pos = k.map((v, d) => (c[d + 2] + a.padding[d] - v * a.dilation[d]) / a.stride[d]);
        if (!inside(pos, out)) return;
        const oc = group * co + o;
        add(readNumber(read, dy, [c[0], oc, ...pos], "upstream"),
          readNumber(read, w, [oc, c[1] % ci, ...k], "kernel"));
      });
    } else {
      each([dy.shape[0], ...out], ([batch, ...q]) => {
        if (slot === 2) {
          add(readNumber(read, dy, [batch, c[0], ...q], "upstream"), 1);
          return;
        }
        const pos = q.map((v, d) => v * a.stride[d] - a.padding[d] + c[d + 2] * a.dilation[d]);
        if (!inside(pos, spatial)) return;
        const channel = Math.floor(c[0] / co) * ci + c[1];
        add(readNumber(read, dy, [batch, c[0], ...q], "upstream"),
          readNumber(read, x, [batch, channel, ...pos], "input"));
      });
    }
    return acc;
  }

  function norm_vjp(ctx, emit) {
    const {
      n,
      x: dy,
      b: x,
      a,
      c,
      read,
      result,
      each,
      ref
    } = ctx;
    const slot = outputSlot(ctx),
      batch = n.includes("batch_norm");
    const rank = batch ? 1 : a.normalized_shape.length;
    const channel = q => batch ? [q[1]] : q.slice(-rank);
    const group = q => batch ? [q[1]] : q.slice(0, -rank).concat(Array(rank).fill(0));
    const training = !batch || a.train;
    const mu = ref(batch ? training ? a.save_mean : a.running_mean : a.mean);
    const rstd = ref(batch ? training ? a.save_invstd : a.running_var : a.rstd);
    const grads = [],
      normalized = [];
    let target = 0,
      inverse = 0;
    const domain = slot === 0 ? (batch ? [x.shape[0], ...x.shape.slice(2)] : a.normalized_shape) :
      batch ? [x.shape[0], ...x.shape.slice(2)] : x.shape.slice(0, -rank);
    result.formula = ["rstd × (gγ − mean(gγ) − x̂ mean(gγx̂))", "Σ g x̂", "Σ g"][slot];
    if (!training && !slot) result.formula = "g γ × running rstd";
    each(!training && !slot ? [] : domain, u => {
      const q = !training && !slot ? c : batch ? [u[0], c[slot === 0 ? 1 : 0], ...u.slice(1)] :
        slot === 0 ? [...c.slice(0, -rank), ...u] : [...u, ...c];
      const g = readNumber(read, dy, q, "upstream");
      if (slot === 2) {
        grads.push(g);
        emit("Bias", f(g) + " + previous", sum(grads));
        return;
      }
      const raw = readNumber(read, rstd, group(q), training ? "rstd" : "variance");
      inverse = training ? raw : 1 / Math.sqrt(raw + a.eps);
      const weight = slot === 0 && ref(a.weight) ? readNumber(read, ref(a.weight), channel(q), "scale") : 1;
      grads.push(g * weight);
      if (!training && !slot) {
        emit("Scale", f(g) + " × " + f(weight) + " × " + f(inverse), g * weight * inverse);
        return;
      }
      const v = readNumber(read, x, q, "input"),
        m = readNumber(read, mu, group(q), "mean");
      const h = (v - m) * inverse;
      normalized.push(h);
      if (!slot && q.every((v, j) => v === c[j])) target = grads.length - 1;
      emit("Standardize", "(" + f(v) + " − " + f(m) + ") × " + f(inverse), h);
      const term = g * weight * h;
      emit("Product", f(g * weight) + " × " + f(h), term);
    });
    if (slot === 2) return sum(grads);
    if (!training && !slot) return grads[0] * inverse;
    const total = dot(grads, normalized);
    if (slot === 1) {
      emit("Sum", "Σ g × x̂", total);
      return total;
    }
    const m = sum(grads) / grads.length,
      mh = total / grads.length;
    emit("Center", "mean(gγ)", m);
    emit("Project", "mean(gγx̂)", mh);
    const v = (grads[target] - m - normalized[target] * mh) * inverse;
    emit("Rescale", "(" + f(grads[target]) + " − " + f(m) + " − " + f(normalized[target]) + " × " + f(mh) + ") × " +
      f(inverse), v);
    return v;
  }

  function loss({
    n,
    a,
    c,
    read,
    each,
    ref,
    output,
    result
  }, emit) {
    const x = ref(a.self),
      target = ref(a.target),
      w = ref(a.weight),
      grad = ref(a.grad_output);
    const bce = n.startsWith("binary"),
      reduce = a.reduction,
      mean = reduce === 1;
    const spatial = x.rank > 1;
    let total = 0,
      weightSum = 0;
    result.formula = bce ? "Binary cross entropy" : "Negative log likelihood";
    if (!bce && output === 1 && !reduce) {
      result.formula = "Observed auxiliary total_weight";
      return result.value;
    }
    const point = (q) => {
      const k = readNumber(read, target, q, "target");
      if (!bce && k === a.ignore_index) {
        emit("Ignore", "Ignored class", 0);
        return;
      }
      const weight = w ? readNumber(read, w, bce ? broadcast(q, w.shape) : [k], "weight") : 1;
      weightSum += weight;
      if (output === 1) {
        emit("Weight", "Σ weights", weightSum);
        return;
      }
      if (grad && !bce && (spatial ? c[1] : c[0]) !== k) {
        emit("Outside class", "No selected class gradient", 0);
        return;
      }
      const g = grad ? readNumber(read, grad, reduce ? [] : q, "upstream") : 1;
      const u = bce ? q : spatial ? [q[0], k, ...q.slice(1)] : [k];
      let term;
      if (!bce) {
        term = -weight * (grad ? g : readNumber(read, x, u, "log probability"));
        emit("Class " + k, "−" + f(weight) + " × " + (grad ? "g" : "log p[" + k + "]"), term);
      } else {
        const p = readNumber(read, x, u, "probability");
        term = grad ? g * weight * (p - k) / Math.max(p * (1 - p), 1e-12) :
          -weight * (k * Math.max(-100, Math.log(p)) + (1 - k) * Math.max(-100, Math.log1p(-p)));
        emit(grad ? "Local VJP" : "Log loss", "p = " + f(p) + "  target = " + f(k) + "  contribution", term);
      }
      total += term;
    };
    if (grad || !reduce) point(grad && !bce ? (spatial ? [c[0], ...c.slice(2)] : []) : c);
    else each(target.shape, point);
    if (output === 1) return weightSum;
    if (mean) {
      const den = bce ? x.numel : grad ? readNumber(read, ref(a.total_weight), [], "total weight") : weightSum;
      total = grad && total === 0 && den === 0 ? 0 : total / den;
      emit("Mean", "Σ loss ÷ " + f(den), total);
    } else if (reduce) emit("Sum", "Σ loss", total);
    return total;
  }

  function patch({
    n,
    x,
    y,
    c,
    a,
    read,
    each,
    result
  }, emit) {
    const fold = n === "col2im",
      k = a.kernel_size;
    const shape = (fold ? y : x).shape.slice(-2);
    const windows = shape.map((v, j) => Math.floor((v + 2 * a.padding[j] - a.dilation[j] * (k[j] - 1) - 1) / a
      .stride[j]) + 1);
    const prefix = c.slice(0, fold ? -3 : -2);
    const area = product(k);
    if (!fold) {
      const channel = Math.floor(c.at(-2) / area),
        pos = coords(c.at(-1), windows);
      const pixel = coords(c.at(-2) % area, k).map((v, j) => pos[j] * a.stride[j] - a.padding[j] + v * a.dilation[
        j]);
      result.formula = "Patch " + pos + " → pixel " + pixel;
      if (!inside(pixel, shape)) {
        emit("Pad", "Outside image", 0);
        return 0;
      }
      const v = readNumber(read, x, [...prefix, channel, ...pixel], "pixel");
      emit("Extract", result.formula, v);
      return v;
    }
    result.formula = "Σ overlapping patches";
    let acc = 0;
    each(k, (u, j) => {
      const q = u.map((v, h) => (c.at(h - 2) + a.padding[h] - v * a.dilation[h]) / a.stride[h]);
      if (!inside(q, windows)) return;
      const value = readNumber(read, x, [...prefix, c.at(-3) * area + j, flat(q, windows)], "patch");
      const prev = acc;
      acc += value;
      emit("Fold", f(prev) + " + " + f(value), acc, {
        acc,
        prev
      });
    });
    return acc;
  }

  function grid({
    x,
    b,
    c,
    a,
    read,
    each,
    result
  }, emit) {
    const dims = x.rank - 2,
      shape = x.shape.slice(2),
      align = a.align_corners;
    const nearest = a.interpolation_mode === 1;
    const pos = shape.map((size, j) => {
      const norm = readNumber(read, b, [c[0], ...c.slice(2), dims - 1 - j], "coordinate");
      if (!Number.isFinite(norm)) throw Error("Non-finite grid coordinate");
      let v = align ? (norm + 1) * (size - 1) / 2 : ((norm + 1) * size - 1) / 2;
      emit("Coordinate", "Axis " + (j + 2) + " · unnormalize " + f(norm), v);
      if (a.padding_mode === 2) {
        const lo = align ? 0 : -.5,
          span = align ? size - 1 : size;
        const dist = Math.abs(v - lo);
        v = span === 0 ? 0 : lo + (Math.floor(dist / span) % 2 ? span - dist % span : dist % span);
      }
      if (a.padding_mode) v = Math.max(0, Math.min(size - 1, v));
      const floor = Math.floor(v);
      return nearest ? (v - floor === .5 ? floor + Math.abs(floor) % 2 : Math.round(v)) : v;
    });
    result.formula = "Σ sample × interpolation weight";
    let acc = 0;
    each(Array(dims).fill(nearest ? 1 : 2), u => {
      const q = pos.map((v, d) => Math.floor(v) + u[d]);
      const weight = product(q.map((v, d) => 1 - Math.abs(pos[d] - v)));
      if (weight === 0) return;
      const v = inside(q, shape) ? readNumber(read, x, [c[0], c[1], ...q], "sample") : 0;
      const term = v * weight,
        prev = acc;
      acc += term;
      const badge = f(v) + " × " + f(weight);
      emit("Neighbor", f(prev) + " + " + badge, acc, {
        term,
        prev,
        acc,
        badge
      });
    });
    return acc;
  }

  function route({
    n,
    a,
    c,
    i,
    x,
    b,
    z,
    ref,
    read,
    result
  }, emit) {
    if (n === "masked_scatter") {
      const test = read(b, broadcast(c, b.shape), "mask");
      if (!test) return read(x, c, "unchanged");
      let cursor = 0;
      if (i > 32768) throw Error("Mask prefix exceeds preview budget");
      for (let j = 0; j < i; j++)
        if (read(b, broadcast(coords(j, x.shape), b.shape), "mask prefix")) cursor++;
      emit("Prefix", "Earlier true entries", cursor);
      const v = read(z, coords(cursor, z.shape), "source");
      emit("Write", "Source[" + cursor + "]", v);
      return v;
    }
    const sorted = ref(a.sorted_sequence) ?? ref(a.boundaries);
    const target = ref(a.self);
    const v = target ? readNumber(read, target, c, "key") : a.self;
    const prefix = sorted.rank === 1 ? [] : c.slice(0, -1);
    let low = 0,
      high = sorted.shape.at(-1);
    const right = a.right || a.side === "right";
    result.formula = right ? "Upper bound" : "Lower bound";
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      const cut = readNumber(read, sorted, [...prefix, mid], "boundary");
      if (right ? cut > v : cut >= v) high = mid;
      else low = mid + 1;
      emit("Compare", f(v) + " against " + f(cut) + " · lower index", low);
    }
    emit("Insert", "Insertion position", low);
    return low;
  }

  function prelu({
    n,
    a,
    c,
    ref,
    read,
    output
  }, emit) {
    const x = ref(a.self),
      w = ref(a.weight);
    const v = readNumber(read, x, c, "input"),
      slope = readNumber(read, w, broadcast(c, w.shape), "slope");
    const gradient = ref(a.grad_output);
    const g = gradient ? readNumber(read, gradient, c, "gradient") : 1;
    const out = gradient ? output ? g * (v > 0 ? 0 : v) : g * (v > 0 ? 1 : slope) : v > 0 ? v : v * slope;
    emit("Branch", n + "(" + f(v) + ", " + f(slope) + ")", out);
    return out;
  }
  global.TensorDomains = {
    evaluate: (ctx, emit) => ({
      conv_vjp,
      norm_vjp,
      loss,
      patch,
      grid,
      route,
      prelu
    })[ctx.ir.kind](ctx, emit)
  };
})(globalThis);