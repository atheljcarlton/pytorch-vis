/** Linked scalar, geometry, graph and coverage panels. All trace content is text. */
(function(global) {
  "use strict";
  const $ = id => document.getElementById(id);
  const {
    fmt
  } = Lineage, G = Geometry;
  const parse = s => s.trim() ? s.trim().split(/[x×,\s]+/).map(Number) : [];
  const dims = s => "[" + s.join("×") + "]";

  function node(root, tag, text, cls) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    root.append(el);
    return el;
  }
  const line = (r, text, cls = "detail") => node(r, "div", text, cls);
  const card = (r, title) => {
    const box = line(r, null, "insp-card");
    line(box, title, "caption");
    return box;
  };
  const row = r => line(r, null, "controls");

  function btn(r, label, act, id) {
    const b = node(r, "button", label, "retro-btn");
    if (id) b.id = id;
    b.onclick = act;
    return b;
  }

  function field(r, label, v, id, type = "text", size = 6) {
    const l = node(r, "label", label),
      e = node(l, "input");
    e.type = type;
    e.id = id;
    e.value = v;
    e.style.width = size + "em";
    return e;
  }

  function choose(r, label, options, v, id) {
    const l = node(r, "label", label),
      sel = node(l, "select", null, "retro-select");
    sel.id = id;
    options.forEach(x => sel.add(new Option(x, x)));
    sel.value = v;
    return sel;
  }

  function attach(s, {
    select,
    jump,
    morph,
    fit
  }) {
    let maxRank = 6,
      ones = true,
      prefix = "",
      rank = "",
      precision = 6;

    function tensorButton(root, id, i = 0, label = null) {
      if (!s.trace.tensors[id]) return;
      return btn(root, label ?? id, () => select(id, i, true));
    }

    function renderLayout(t) {
      const root = $("tab-layout");
      root.replaceChildren();
      const cfg = s.configs[t.id] ?? {},
        shape = cfg.shape ?? t.shape;
      const info = card(root, "VISUAL SHAPE  /  " + t.numel + " elements");
      line(info, "Logical " + dims(t.shape) + "   →   " + dims(shape));
      if (!t.numel) {
        line(info, "Empty tensor · no positive factorization");
        return;
      }
      if (t.numel < 1e11) {
        line(info, "Primes   " + (G.primes(t.numel).join(" × ") || "unit"));
        line(info, "Axes   " + shape.map(d => d + " = " + (G.primes(d).join("×") || "1")).join(" · "));
      }
      const message = line(info, "Visual only · tensor data and strides stay fixed", "notice");
      const protect = f => () => {
        try {
          f();
        } catch (e) {
          message.textContent = e.message;
          message.className = "warning";
        }
      };
      const perm = cfg.perm ?? shape.map((_, i) => i);
      const defaults = shape.map((_, i) => "XYZ" [(shape.length - i - 1) % 3]);
      const controls = row(info);
      const custom = field(controls, "Shape", shape.join(","), "custom-shape", "text", 12);

      function commit(config) {
        morph();
        s.configs[t.id] = config;
        if (["storage", "matrix", "vector", "gradient"].includes($("view").value)) $("view").value = "nested";
        renderLayout(t);
        fit();
      }

      function applyShape(next) {
        G.check(next, t.numel, maxRank);
        commit({
          shape: next,
          perm: next.map((_, i) => i),
          dirs: next.map((_, i) => "XYZ" [(next.length - i - 1) % 3]),
          gaps: next.map((_, i) => Math.max(0, next.length - i - 2) * .8),
          slice: cfg.slice,
          order: cfg.order
        });
      }
      btn(controls, "Apply", protect(() => applyShape(parse(custom.value))), "apply-shape");
      const singleton = field(controls, "At", 0, "singleton", "number", 4);
      btn(controls, "Insert 1", protect(() => {
        const j = Number(singleton.value);
        if (!Number.isInteger(j) || j < 0 || j > shape.length) throw Error(
          "Choose a position in this shape");
        applyShape(shape.toSpliced(j, 0, 1));
      }));
      btn(controls, "Reset", () => {
        delete s.configs[t.id];
        morph();
        renderLayout(t);
        fit();
      });
      const settings = card(root, "AXES  /  outer → inner");
      const top = row(settings),
        order = choose(top, "Order", ["row", "column"], cfg.order ?? "row", "display-order");
      const permute = field(top, "Axes", perm.join(","), "permute", "text", 9);
      const inputs = shape.map((_, k) => {
        const area = row(settings);
        const j = perm[k];
        const dir = choose(area, "d" + j + " ×" + shape[j], ["X", "Y", "Z"], cfg.dirs?.[k] ?? defaults[k],
          "direction-" + k);
        const gap = field(area, "Gap", cfg.gaps?.[k] ?? Math.max(0, shape.length - k - 2) * .8, "gap-" + k,
          "number", 4);
        gap.step = .2;
        gap.min = 0;
        const list = [...G.divisors(shape[j])].filter(f => f > 1 && f < shape[j]);
        if (list.length) {
          const divisor = choose(area, "÷", list, list[0], "divisor-" + j);
          btn(area, "Split", protect(() => applyShape(G.split(shape, j, [+divisor.value, shape[j] / +divisor
            .value
          ], maxRank))));
        }
        if (j < shape.length - 1) btn(area, "Merge →", protect(() => applyShape(G.merge(shape, j, 2))));
        if (shape[j] === 1) btn(area, "−1", protect(() => applyShape(shape.toSpliced(j, 1))));
        return {
          dir,
          gap
        };
      });
      const slice = field(settings, "Slice · * keeps axis ", (cfg.slice ?? t.shape.map(() => null)).map(v => v ??
        "*").join(","), "slice", "text", 11);
      btn(settings, "Update axes & slice", protect(() => {
        const cut = slice.value ? slice.value.split(",").map(v => v.trim() === "*" ? null : Number(v)) :
      [];
        if (cut.length !== t.shape.length || cut.some((v, i) => v !== null && (!Number.isInteger(v) || v <
            0 || v >= t.shape[i]))) throw Error("Use one valid index or * per logical dimension");
        const gaps = inputs.map(v => Number(v.gap.value));
        if (gaps.some(v => !Number.isFinite(v) || v < 0 || v > 100)) throw Error(
          "Choose gaps from 0 to 100");
        commit({
          shape,
          perm: G.permutation(parse(permute.value), shape.length),
          dirs: inputs.map(v => v.dir.value),
          gaps,
          order: order.value,
          slice: cut.some(v => v !== null) ? cut : null
        });
      }), "apply-axes");
      const explore = card(root, "ORDERED FACTORIZATIONS");
      const filters = row(explore);
      const hi = field(filters, "Max rank", maxRank, "max-rank", "number", 4);
      const exact = field(filters, "Rank", rank, "rank", "number", 4);
      const start = field(filters, "Prefix", prefix, "prefix", "text", 6);
      const unit = field(filters, "Include 1", 1, "ones", "checkbox", 1);
      unit.checked = ones;
      const results = row(explore);
      let generator;
      const more = btn(explore, "Next 12", () => page(), "more-shapes");

      function page() {
        results.replaceChildren();
        for (let i = 0; i < 12; i++) {
          const {
            done,
            value
          } = generator.next();
          if (done) {
            more.disabled = true;
            if (!i) line(results, "End of results");
            break;
          }
          btn(results, value.join("×"), protect(() => applyShape(value)));
        }
      }

      function search() {
        if (!Number.isInteger(+hi.value) || +hi.value < 1 || +hi.value > 64) {
          message.textContent = "Rank limit must be 1–64";
          return;
        }
        maxRank = +hi.value;
        prefix = start.value;
        rank = exact.value;
        ones = unit.checked;
        generator = G.shapes(t.numel, maxRank, {
          ones,
          prefix: parse(prefix),
          rank: rank ? Number(rank) : null
        });
        more.disabled = false;
        page();
      }
      [hi, exact, start, unit].forEach(e => e.onchange = search);
      search();
    }

    function renderScalar(t) {
      const root = $("tab-inspect");
      root.replaceChildren();
      const i = s.selection.i,
        T = s.trace.tensors,
        op = s.trace.ops[t.producer];
      const info = card(root, (t.name || t.id) + "  " + dims(t.shape) + "  ·  " + t.dtype + " / " + t.device);
      line(info, "Rank " + t.shape.length + "   ·   " + t.numel + " elements   ·   " + (t.layout ?? ""));
      if (t.sampled) line(info, "SAMPLED · " + t.values.length + " captured · steps " + dims(t.sample_steps),
        "warning");
      if (t.unknown) line(info, t.unknown, "warning");
      if (t.sparse) line(info, "Implicit zeros · stored COO " + JSON.stringify(t.sparse).slice(0, 1200));
      if (t.compressed) line(info, t.compressed.format + " major " + JSON.stringify(t.compressed.major) + " minor " + JSON.stringify(t.compressed.minor));
      if (!t.numel) {
        s.explanation = null;
        line(info, "No logical elements");
        return;
      }
      const dep = Lineage.inspect(s.trace, t.id, i);
      s.explanation = dep;
      const format = v => typeof v === "number" ? String(+v.toPrecision(precision)) : fmt(v);
      const controls = row(info);
      const index = field(controls, "Flat", i, "flat-index", "number", 6);
      index.min = 0;
      index.max = t.numel - 1;
      index.onchange = () => {
        if (Number.isInteger(+index.value) && +index.value >= 0 && +index.value < t.numel) select(t.id, +index
          .value);
      };
      const coord = field(controls, "Index", dep.c.join(","), "coordinate", "text", 8);
      coord.onchange = () => {
        try {
          select(t.id, G.flat(parse(coord.value), t.shape));
        } catch {
          coord.value = dep.c.join();
        }
      };
      const pretty = choose(controls, "Digits", [3, 6, 12, 17], precision, "precision");
      pretty.onchange = () => {
        precision = +pretty.value;
        renderScalar(t);
      };
      line(info, t.id + "[" + dep.c.join() + "]  =  " + format(dep.value), "formula");
      const slot = G.slot(t, i);
      if (slot < 0 && t.page?.[i] === undefined) {
        const status = line(info, "Not in this snapshot · value unknown", "warning");
        if (t.detail_available && s.trace.run_id && !window.__PYTORCH_VIS_BOOTSTRAP__) {
          btn(info, "Fetch 256 nearby values", async () => {
            const tr = s.trace;
            const res = await fetch("/api/traces/" + tr.run_id + "/" + t.id + "?start=" + Math.max(0, i -
              128));
            if (!res.ok) {
              status.textContent = "Detail expired or unavailable";
              return;
            }
            const data = await res.json();
            t.page = Object.fromEntries(data.values.map((v, j) => [j + data.start, v]));
            tr.revision = (tr.revision ?? 0) + 1;
            if (tr === s.trace) {
              refresh();
              fit();
            }
          }, "fetch-page");
        }
      }
      const bits = t.bytes_hex?.[slot];
      if (bits) {
        const details = node(info, "details");
        node(details, "summary", "Precision · " + t.element_size * 8 + " bits");
        line(details, JSON.stringify(dep.value) + " · bytes " + bits.match(/../g).join(" "));
        line(details, bits.match(/../g).map(h => parseInt(h, 16).toString(2).padStart(8, "0")).join(" "));
      }
      if (t.quantization) line(info, JSON.stringify(t.quantization) + " · code " + t.integer_codes?.[slot]);
      const links = row(info);
      btn(links, "Layout", () => document.querySelector('[data-tab="layout"]').click());
      for (const name of ["storage", "gradient", "solo"]) btn(links, name, () => {
        $("view").value = name;
        fit();
      });

      const formula = card(root, (op?.op_full ?? "Origin") + " · " + dep.level);
      line(formula, dep.formula, "formula");
      if (dep.note) line(formula, dep.note, "notice");
      if (Number.isFinite(dep.calculated) || typeof dep.calculated === "boolean") line(formula, "Conceptual result ≈ " + format(dep.calculated));
      if (dep.steps.length) {
        const block = line(formula, null, "steps");
        dep.steps.forEach((v, k) => line(block, (k + 1) + "  " + v));
      }
      const call = s.trace.calls?.find(z => z.output === t.id && z.plan),
        p = call?.plan ?? op?.ir?.plan;
      if (p) {
        const box = card(root, "CONTRACTION · " + p.equation);
        line(box, "Free [" + p.free + "]  Σ [" + p.contracted + "]  batch [" + p.batch + "]");
        line(box, "Repeated [" + p.repeated + "] · broadcast " + JSON.stringify(p.broadcast));
        line(box, "Direct order · " + p.products + " terms per output · " + p.multiplications +
          " multiplies + " + p.additions + " adds total");
        if (call) {
          const alt = Lineage.inspect(s.trace, t.id, i, 512, {
            op_name: "einsum",
            inputs: p.inputs,
            outputs: [t.id],
            ir: {
              kind: "contract",
              plan: p
            }
          });
          const block = line(box, null, "steps");
          alt.steps.forEach(v => line(block, v));
          if (alt.note) line(block, alt.note);
          for (const parent of alt.parents) tensorButton(block, parent.id, parent.i, parent.id + "[" + parent.c +
            "]");
        }
      }
      const erfApprox = v => {
        const s = v < 0 ? -1 : 1, ax = Math.abs(v), k = 1 / (1 + 0.3275911 * ax);
        return s * (1 - (((((1.061405429 * k - 1.453152027) * k) + 1.421413741) * k - 0.284496736) * k + 0.254829592) * k * Math.exp(-ax * ax));
      };
      const fn = {
        relu: v => Math.max(0, v),
        relu6: v => Math.min(6, Math.max(0, v)),
        sigmoid: v => 1 / (1 + Math.exp(-v)),
        hardsigmoid: v => Math.min(1, Math.max(0, v / 6 + 0.5)),
        hardswish: v => v <= -3 ? 0 : v >= 3 ? v : v * (v + 3) / 6,
        hardtanh: v => Math.min(1, Math.max(-1, v)),
        silu: v => v / (1 + Math.exp(-v)),
        gelu: v => 0.5 * v * (1 + erfApprox(v / Math.SQRT2)),
        elu: v => v > 0 ? v : Math.expm1(v),
        celu: v => Math.max(0, v) + Math.min(0, Math.expm1(v)),
        selu: v => 1.050700987 * (v > 0 ? v : 1.673263242 * Math.expm1(v)),
        mish: v => v * Math.tanh(Math.log1p(Math.exp(v))),
        softplus: v => Math.log1p(Math.exp(v)),
        softsign: v => v / (1 + Math.abs(v)),
        tanh: Math.tanh,
        leaky_relu: v => Math.max(v, 0) + Math.min(v, 0) * (op.arguments.negative_slope ?? 0.01)
      } [op?.op_name];
      if (fn) {
        const canvas = node(formula, "canvas");
        canvas.width = 260;
        canvas.height = 96;
        canvas.setAttribute("aria-label", op.op_name + " on [-4,4]");
        const ctx = canvas.getContext("2d");
        ctx.strokeStyle = "#314a65";
        ctx.beginPath();
        ctx.moveTo(0, 60);
        ctx.lineTo(260, 60);
        ctx.moveTo(130, 0);
        ctx.lineTo(130, 96);
        ctx.stroke();
        ctx.beginPath();
        ctx.strokeStyle = "#38f6ff";
        for (let x = 0; x <= 260; x++) ctx.lineTo(x, 60 - 14 * fn((x - 130) / 32.5));
        ctx.stroke();
        const arg = dep.parents[0]?.value;
        if (typeof arg === "number" && Math.abs(arg) <= 4) {
          ctx.fillStyle = "#ffb000";
          ctx.fillRect(128 + arg * 32.5, 58 - 14 * fn(arg), 5, 5);
        }
      }
      const paths = card(root, "PARENTS  /  " + dep.parents.length + " references");
      const list = line(paths, null, "steps");
      dep.parents.forEach(p => tensorButton(list, p.id, p.i, p.role + " · " + (T[p.id].name || p.id) + "[" + p
        .c + "] = " + format(p.value)));
      const go = row(paths);
      let cursor = 0;
      const next = btn(go, "Find downstream", () => {
        const page = Lineage.consumers(s.trace, t.id, i, cursor);
        cursor = page.next;
        next.disabled = cursor === null;
        next.textContent = next.disabled ? "End of scan" : "Scan next";
        const out = line(paths, null, "steps");
        for (const m of page.matches) tensorButton(out, m.id, m.i, "#" + m.op + " → " + m.id + "[" + G
          .coords(m.i, T[m.id].shape) + "]");
        if (page.gaps.length) line(out, "Incomplete at #" + page.gaps.join(", "));
        if (!page.matches.length) line(out, "No matches in this page");
      }, "forward");
      if (t.producer != null) btn(go, "Producer #" + t.producer, () => jump(t.producer, t.id, i));
      for (const k of t.consumers ?? []) btn(go, "→ #" + k, () => jump(k, t.id, i));

      const memory = card(root, "STORAGE  /  " + (t.storage_id ?? "unavailable"));
      line(memory, (t.object_id ?? t.id) + " · v" + (t.version ?? "?") + " · " + (t.memory_format ?? t.layout) +
        " · strides [" + t.stride + "]");
      if (dep.offset != null) {
        line(memory, t.storage_offset + " + [" + dep.c + "] · [" + t.stride + "] = " + dep.offset + " · byte " +
          dep.offset * t.element_size);
        const record = s.trace.storages?.[t.storage_id];
        const hits = t.stride.some((v, k) => !v && t.shape[k] > 1);
        if (hits) line(memory, "Repeated references · zero stride", "warning");
        if (record) {
          line(memory, "Storage observed at steps " + record.first_seen + "–" + record.last_seen);
          const others = record.snapshots.filter(v => v !== t.id);
          if (others.length) {
            const linked = node(memory, "details");
            node(linked, "summary", others.length + " snapshots share this allocation");
            linked.ontoggle = () => {
              if (!linked.open || linked.dataset.built) return;
              linked.dataset.built = "yes";
              for (const k of others.slice(0, 32)) {
                const other = T[k],
                  byte = dep.offset * t.element_size;
                const j = byte / other.element_size - other.storage_offset;
                if (other.contiguous && Number.isInteger(j) && j >= 0 && j < other.numel)
                  tensorButton(linked, k, j, k + "[" + G.coords(j, other.shape) + "]");
                else line(linked, k + " · strides [" + other.stride + "]");
              }
              if (others.length > 32) line(linked, "First 32 snapshots");
            };
          }
        }
      }
      if (op) line(memory, op.writes?.length ? "Write to " + op.writes.join(", ") : op.ir?.aliases.length ?
        "Shared allocation" : op.inputs.length ? "Distinct output storage" : "");
      const grad = card(root, "AUTOGRAD  /  " + (t.grad_fn ?? (t.requires_grad ? "leaf" : "tracking off")));
      if (t.grad_id) tensorButton(grad, t.grad_id, i, ".grad  " + fmt(G.value(T[t.grad_id], i)));
      for (const g of t.incoming_grads ?? []) tensorButton(grad, g, i, "incoming  " + fmt(G.value(T[g], i)));
      for (const v of s.trace.vjps ?? [])
        if (v.tensor === t.id) {
          line(grad, v.node + " · VJP by input slot");
          v.contributions.forEach((k, j) => tensorButton(grad, k, 0, j + " → " + k));
        }
      if (!t.grad_id && !t.incoming_grads?.length) line(grad, "No gradient captured");
      const dist = card(root, "DISTRIBUTION  /  " + (t.stats.scope ?? "unavailable"));
      if (t.stats.magnitude) line(dist, "Magnitude statistics");
      line(dist, ["min", "mean", "max", "std"].map(k => k + " " + format(t.stats[k])).join(" · "));
      const hist = Array(18).fill(0);
      for (const v of t.values) {
        const x = PTVisLayout.component(v, "abs");
        if (Number.isFinite(x)) hist[Math.min(17, Math.floor(18 * (x - t.stats.min) / (t.stats.max - t.stats
          .min || 1)))]++;
      }
      const bars = line(dist, null, "hist");
      for (const h of hist) {
        const bar = node(bars, "span");
        bar.title = h + " captured";
        bar.style.height = 100 * h / Math.max(1, ...hist) + "%";
      }
      if (t.sampled) line(dist, "Histogram uses captured values only");
      const page = card(root, "LOGICAL VALUES  /  flat index");
      const start = Math.floor(i / 32) * 32;
      const nav = row(page);
      btn(nav, "←", () => select(t.id, Math.max(0, start - 32))).disabled = start === 0;
      line(nav, start + "–" + Math.min(t.numel - 1, start + 31));
      btn(nav, "→", () => select(t.id, start + 32)).disabled = start + 32 >= t.numel;
      const cells = line(page, null, "cells");
      for (let k = start; k < Math.min(start + 32, t.numel); k++) {
        const cell = tensorButton(cells, t.id, k, format(G.value(t, k)));
        cell.title = "[" + G.coords(k, t.shape) + "]";
        if (k === i) cell.classList.add("active");
      }
    }

    function renderGraph(t) {
      const root = $("tab-graph");
      root.replaceChildren();
      const trace = s.trace,
        T = trace.tensors;
      const panel = card(root, "DEPENDENCY GRAPH");
      const direction = choose(panel, "Follow", ["parents", "consumers", "autograd"], s.graph ?? "parents",
        "direction");
      direction.onchange = () => {
        s.graph = direction.value;
        renderGraph(t);
      };
      const hint = line(panel, "Selected scalar · expand nodes for one more hop");
      const key = (id, i) => id + "[" + G.coords(i, T[id].shape) + "]";
      if (!t.numel) {
        hint.textContent = "No scalar selected";
        return;
      }

      function branch(parent, id, i, label, expand = false) {
        const item = node(parent, "details", null, "branch");
        const h = node(item, "summary", label + " " + key(id, i) + "  " + fmt(G.value(T[id], i)));
        h.title = T[id].name ?? id;
        item.ontoggle = () => {
          if (!item.open || item.dataset.built) return;
          item.dataset.built = "yes";
          const sub = T[id];
          const actions = row(item);
          btn(actions, "Inspect", () => select(id, i, true));
          if (sub.producer != null) btn(actions, "#" + sub.producer + " " + trace.ops[sub.producer].op_name,
          () => jump(sub.producer, id, i));
          if (direction.value === "autograd") {
            line(item, sub.grad_fn ?? (sub.requires_grad ? "leaf" : "no gradient tracking"));
            if (sub.grad_id) tensorButton(item, sub.grad_id, i, ".grad " + fmt(G.value(T[sub.grad_id], i)));
            for (const v of trace.vjps ?? [])
              if (v.tensor === id) {
                const box = line(item, null, "detail");
                line(box, "Observed incoming → VJP by input slot");
                for (const g of v.incoming) tensorButton(box, g, 0, g);
                for (const [k, g] of v.contributions.entries()) tensorButton(box, g, 0, "slot " + k + " → " +
                  g);
              }
          }
          if (direction.value === "consumers") {
            let cursor = 0;
            const more = btn(item, "Scan more", scan);

            function scan() {
              const page = Lineage.consumers(trace, id, i, cursor, 64);
              for (const m of page.matches) branch(item, m.id, m.i, "→ #" + m.op);
              if (page.gaps.length) line(item, "Incomplete at " + page.gaps.join(), "warning");
              cursor = page.next;
              if (cursor === null) more.remove();
            }
            scan();
          } else {
            const dep = Lineage.inspect(trace, id, i, 128);
            line(item, dep.formula);
            if (dep.note) line(item, dep.note, "notice");
            for (const p of dep.parents) {
              if (direction.value === "autograd" && (!T[p.id].requires_grad || !sub.requires_grad || trace.ops[
                  sub.producer]?.op_name === "detach")) continue;
              branch(item, p.id, p.i, "↳ " + p.role);
            }
          }
        };
        item.open = expand;
      }
      if (direction.value === "autograd") hint.textContent =
        "Differentiable forward references. VJP slots are observed separately.";
      branch(panel, t.id, s.selection.i, t.name ?? "", true);
    }

    function registry() {
      const root = $("tab-coverage");
      root.replaceChildren();
      const query = field(root, "Find operation ", "", "op-search", "search", 18);
      const list = line(root);

      function filter() {
        list.replaceChildren();
        for (const entry of s.trace.coverage ?? []) {
          if (!JSON.stringify(entry).toLowerCase().includes(query.value.toLowerCase())) continue;
          const box = card(list, entry.operator + "  ×" + entry.count);
          line(box, entry.level + " · " + entry.kind + " · " + entry.dtype + " · " + entry.device + " · " + entry
            .layout);
          if (entry.note) line(box, entry.note, "notice");
          const steps = row(box);
          for (const o of s.trace.ops)
            if (o.op_full === entry.operator && o.ir.level === entry.level) btn(steps, "#" + o.id, () => jump(o
              .id));
        }
      }
      query.oninput = filter;
      filter();
    }

    function refresh() {
      const t = s.trace.tensors[s.selection?.id];
      if (!t) {
        $("tab-inspect").replaceChildren();
        $("tab-layout").replaceChildren();
        return;
      }
      $("tensor-select").value = t.id;
      renderScalar(t);
      if (s.activeTab === "layout") renderLayout(t);
      if (s.activeTab === "graph") renderGraph(t);
    }

    function reset() {
      const picker = $("tensor-select");
      picker.replaceChildren();
      Object.values(s.trace.tensors).forEach(t => picker.add(new Option(t.id + "  " + (t.name ?? "") + " " +
        dims(t.shape) + " v" + (t.version ?? "?"), t.id)));
      picker.onchange = () => select(picker.value, 0, true, s.activeTab === "layout" ? "layout" : "inspect");
      registry();
    }
    return {
      reset,
      refresh
    };
  }
  global.Microscope = {
    attach
  };
})(globalThis);