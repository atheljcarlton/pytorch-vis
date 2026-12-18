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

  function tagBadge(r, text, kind = "reconstructed") {
    return node(r, "span", text, "hw-tag hw-" + kind);
  }

  function decodeIEEE(hex, dtype) {
    if (!hex) return null;
    const bytes = hex.match(/../g);
    if (!bytes) return null;
    // Host byte order is little-endian on x86/ARM64 Windows/Linux; reverse to MSB-first bit string.
    const bits = bytes.slice().reverse().map(h => parseInt(h, 16).toString(2).padStart(8, "0")).join("");
    const spec = dtype.includes("float64") ? { exp: 11, frac: 52, bias: 1023 }
      : dtype.includes("bfloat16") ? { exp: 8, frac: 7, bias: 127 }
      : dtype.includes("float16") ? { exp: 5, frac: 10, bias: 15 }
      : dtype.includes("float32") ? { exp: 8, frac: 23, bias: 127 }
      : null;
    if (!spec || bits.length !== 1 + spec.exp + spec.frac) return { bits };
    const sign = bits[0], expBits = bits.slice(1, 1 + spec.exp), fracBits = bits.slice(1 + spec.exp);
    const expVal = parseInt(expBits, 2), maxExp = (1 << spec.exp) - 1;
    const fracNonZero = fracBits.includes("1");
    let cls = "Normal", effExp = expVal - spec.bias;
    if (expVal === maxExp) cls = fracNonZero ? "NaN" : (sign === "1" ? "-Inf" : "+Inf");
    else if (expVal === 0) { cls = fracNonZero ? "Subnormal" : (sign === "1" ? "-0" : "+0"); effExp = 1 - spec.bias; }
    return { bits, sign, expBits, fracBits, expVal, effExp, cls, signLabel: sign === "1" ? "- (1)" : "+ (0)" };
  }

  function tensorNetworkSVG(plan, fallbackInputs = [], fallbackOut = "Y") {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "tn-svg");
    const axesList = plan.operands ?? plan.input_axes ?? [];
    const inputs = (plan.inputs && plan.inputs.length ? plan.inputs : null) ??
      (fallbackInputs.length ? fallbackInputs : axesList.map((_, idx) => "T" + idx));
    const outAxes = plan.free ?? plan.output_axes ?? [];
    const nIn = Math.max(1, inputs.length);
    const W = 320, H = Math.max(96, 36 * Math.max(nIn, 2));
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const mk = (t, attrs) => {
      const el = document.createElementNS(ns, t);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      return el;
    };
    const outX = 246, outY = H / 2;
    const contracted = new Set(plan.contracted ?? []);
    const nodePos = inputs.map((id, idx) => ({ id, x: 56, y: (idx + 1) * (H / (nIn + 1)) }));
    // Draw shared contracted index hyperedges between participating inputs.
    for (const label of contracted) {
      const owners = nodePos.filter((_, idx) => (axesList[idx] ?? []).includes(label));
      for (let a = 0; a < owners.length; a++) {
        for (let b = a + 1; b < owners.length; b++) {
          const mx = (owners[a].x + owners[b].x) / 2 + 44;
          const my = (owners[a].y + owners[b].y) / 2;
          svg.append(mk("path", {
            d: `M ${owners[a].x} ${owners[a].y} Q ${mx} ${my} ${owners[b].x} ${owners[b].y}`,
            fill: "none", stroke: "#ffbc3f", "stroke-width": 1.6, "stroke-dasharray": "3 2"
          }));
          const lbl = mk("text", { x: mx - 6, y: my + 3, fill: "#ffca58", "font-size": 10 });
          lbl.textContent = label;
          svg.append(lbl);
        }
      }
    }
    // Draw free/batch legs to Output node.
    nodePos.forEach((p, idx) => {
      const sharedOut = (axesList[idx] ?? []).filter(ax => outAxes.includes(ax));
      if (sharedOut.length || !contracted.size) {
        svg.append(mk("line", { x1: p.x, y1: p.y, x2: outX, y2: outY, stroke: "#69e8ff", "stroke-width": 1.4 }));
        const mx = (p.x + outX) / 2, my = (p.y + outY) / 2 - 4;
        const lbl = mk("text", { x: mx, y: my, fill: "#69e8ff", "font-size": 9 });
        lbl.textContent = sharedOut.join(",");
        svg.append(lbl);
      }
      svg.append(mk("rect", { x: p.x - 24, y: p.y - 11, width: 48, height: 22, rx: 3, fill: "#132238", stroke: "#69e8ff" }));
      const txt = mk("text", { x: p.x, y: p.y + 4, "text-anchor": "middle", fill: "#d9ecff", "font-size": 10 });
      txt.textContent = p.id;
      svg.append(txt);
    });
    svg.append(mk("rect", { x: outX - 28, y: outY - 12, width: 56, height: 24, rx: 3, fill: "#162a20", stroke: "#86f7c8" }));
    const outTxt = mk("text", { x: outX, y: outY + 4, "text-anchor": "middle", fill: "#86f7c8", "font-size": 10 });
    outTxt.textContent = plan.output || fallbackOut || "Y";
    svg.append(outTxt);
    return svg;
  }

  function attach(s, {
    select,
    jump,
    morph,
    explainCall,
    fit,
    termSeek = () => {}
  }) {
    let maxRank = 6,
      ones = true,
      prefix = "",
      rank = "",
      precision = 6,
      coverageSource = "trace",
      atenCatalog = null;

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
        const cut = slice.value ? slice.value.split(",").map(v => v.trim() === "*" ? null : Number(v)) : [];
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
      line(info, "Order (ndim) " + t.shape.length + (t.shape.length === 2 ? " (matrix)" : "") + "   ·   " + t.numel + " elements   ·   " + (t.layout ?? ""));
      if (t.sampled) line(info, "SAMPLED · " + t.values.length + " captured · steps " + dims(t.sample_steps),
        "warning");
      if (t.unknown) line(info, t.unknown, "warning");
      if (t.sparse) line(info, "Implicit zeros · stored COO " + JSON.stringify(t.sparse).slice(0, 1200));
      if (t.compressed) line(info, t.compressed.format + " major " + JSON.stringify(t.compressed.major) +
        " minor " + JSON.stringify(t.compressed.minor));
      if (!t.numel) {
        s.explanation = null;
        line(info, "No logical elements");
        return;
      }
      const dep = Lineage.inspect(s.trace, t.id, i, s.depth ?? 1024);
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
        node(details, "summary", "Precision · " + t.element_size * 8 + " bits (" + t.dtype + ")");
        line(details, JSON.stringify(dep.value) + " · bytes " + bits.match(/../g).join(" "));
        const ieee = decodeIEEE(bits, t.dtype || "");
        if (ieee?.expBits) {
          line(details, `IEEE-754: ${ieee.cls} · Sign ${ieee.signLabel} · Exp ${ieee.expBits} (2^${ieee.effExp}) · Sig ${ieee.fracBits}`);
        } else {
          line(details, bits.match(/../g).map(h => parseInt(h, 16).toString(2).padStart(8, "0")).join(" "));
        }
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
      if (dep.truncated && dep.note === "Dependency preview capped" && (s.depth ?? 1024) < 8192) {
        btn(formula, "Expand dependency limit", () => {
          s.depth = Math.min(8192, 2 * (s.depth ?? 1024));
          refresh();
          fit();
        });
      }
      if (Number.isFinite(dep.calculated) || typeof dep.calculated === "boolean") line(formula,
        "Conceptual result ≈ " + format(dep.calculated));
      if (dep.steps.length) {
        const block = line(formula, null, "steps");
        let offset = 0;

        function page() {
          block.replaceChildren();
          if (offset) btn(block, "Earlier", () => {
            offset -= 64;
            page();
          });
          dep.steps.slice(offset, offset + 64).forEach((v, k) => line(block, (offset + k + 1) + "  " + v));
          if (offset + 64 < dep.steps.length) btn(block, "Later", () => {
            offset += 64;
            page();
          });
        }
        page();
      }
      const activeOp = s.trace.ops[s.opIndex];
      const spDep = activeOp && (activeOp.outputs.includes(t.id) ? dep : activeOp.outputs[0] ? Lineage.inspect(s.trace, activeOp.outputs[0], 0, s.depth ?? 1024, activeOp) : null);
      const sp = globalThis.ScalarProgram && activeOp && spDep ? globalThis.ScalarProgram.compile(activeOp, spDep) : null;
      if (sp) {
        const spCard = card(root, "SCALAR ARITHMETIC & EXECUTION MODEL");
        const badgeRow = row(spCard);
        const modelLabels = {
          math: ["MATHEMATICAL RECONSTRUCTION", "reconstructed"],
          sequential: ["REFERENCE ALGORITHM", "reconstructed"],
          tiled: ["EDUCATIONAL SIMULATION", "simulated"],
          recorded: ["ACTUALLY RECORDED", "recorded"]
        };
        const curModel = s.execModel || "math";
        const [bText, bKind] = modelLabels[curModel] ?? modelLabels.math;
        tagBadge(badgeRow, bText, bKind);
        const mSel = choose(badgeRow, "Model ", ["math", "sequential", "tiled", "recorded"], curModel, "exec-model");
        mSel.onchange = () => { s.execModel = mSel.value; renderScalar(t); };
        if (curModel === "tiled") {
          line(spCard, "Simulated 2×2 tile accumulators · PyTorch CPU/CUDA kernels use vector/shared-memory tiles (shown conceptually)", "notice");
        } else if (curModel === "recorded") {
          const evCount = Array.isArray(s.trace.profiler) ? s.trace.profiler.length : (s.trace.profiler?.events?.length ?? 0);
          line(spCard, evCount ? `Recorded trace + ${evCount} torch.profiler events (see HW tab)` : "Trace recorded actual inputs/outputs; switch Capture Mode to Profile for ATen timings", "notice");
        } else if (curModel === "sequential") {
          line(spCard, "Sequential loop ordering (reference evaluator; real hardware runs parallel tiled reductions)", "notice");
        }
        line(spCard, `${spDep.id}[${spDep.c.join(",")}] = ${format(sp.observed)}  (${sp.steps.length} steps)`, "formula");
        const stepList = line(spCard, null, "steps");
        const limit = Math.min(sp.steps.length, 32);
        for (let k = 0; k < limit; k++) {
          const st = sp.steps[k];
          const sr = line(stepList, null, "step-row" + (s.breakpoints?.has(k) ? " bp-active" : ""));
          const stepTxt = `${k + 1}. ${st.label}: ${st.equation}${st.prev != null ? `  [acc ${fmt(st.prev)} → ${fmt(st.acc)}]` : ""}`;
          btn(sr, stepTxt, () => termSeek(k));
          btn(sr, s.breakpoints?.has(k) ? "● BP" : "○ BP", () => {
            if (!s.breakpoints) return;
            if (s.breakpoints.has(k)) s.breakpoints.delete(k); else s.breakpoints.add(k);
            renderScalar(t);
          });
        }
        if (sp.steps.length > limit) line(spCard, `Showing first ${limit} of ${sp.steps.length} scalar steps`, "notice");
      }
      const call = s.trace.calls?.find(z => z.output === t.id && z.plan),
        p = call?.plan ?? op?.ir?.plan;
      if (p) {
        const box = card(root, "CONTRACTION · " + p.equation);
        if (p.math_equation) line(box, p.math_equation, "formula");
        line(box, "Free [" + p.free + "]  Σ [" + p.contracted + "]  batch [" + p.batch + "]");
        line(box, "Repeated [" + p.repeated + "] · broadcast " + JSON.stringify(p.broadcast));
        line(box, "Direct order · " + p.products + " terms per output · " + p.multiplications +
          " multiplies + " + p.additions + " adds total");
        const allAxes = [...new Set([...(p.free ?? []), ...(p.contracted ?? []), ...(p.batch ?? []), ...(p.repeated ?? [])])];
        if (allAxes.length) {
          const idxBar = row(box);
          line(idxBar, "Index axis:");
          for (const ax of allAxes) {
            const b = btn(idxBar, (s.highlightIndex === ax ? "★ " : "") + ax + ":" + (p.sizes?.[ax] ?? "?"), () => {
              s.highlightIndex = s.highlightIndex === ax ? null : ax;
              refresh();
              fit();
            });
            if (s.highlightIndex === ax) b.classList.add("active");
          }
        }
        box.append(tensorNetworkSVG(p, op?.inputs ?? [], t.id));
        if (Array.isArray(p.paths) && p.paths.length) {
          const pDet = node(box, "details");
          pDet.open = p.paths.length > 1;
          node(pDet, "summary", `Contraction paths (${p.paths.length}) · associativity & FLOPs`);
          for (const cp of p.paths) {
            const shapes = (cp.steps ?? []).map(st => "[" + (st.out_shape ?? []).join("×") + "]").join(" → ");
            line(pDet, `${cp.name}: ${cp.total_flops} FLOPs · peak intermed ${cp.peak_intermediate_elements} elems${shapes ? " · " + shapes : ""}`);
          }
          if ((p.operands?.length ?? p.inputs?.length ?? 0) >= 3) {
            line(pDet, "Associativity: (A @ B) @ C and A @ (B @ C) can have very different FLOPs, peak intermediate memory, and FP rounding.", "notice");
          }
        }
        if (call) {
          btn(box, "Play full einsum", () => explainCall(call, i), "run-einsum");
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
        const s = v < 0 ? -1 : 1,
          ax = Math.abs(v),
          k = 1 / (1 + 0.3275911 * ax);
        return s * (1 - (((((1.061405429 * k - 1.453152027) * k) + 1.421413741) * k - 0.284496736) * k +
          0.254829592) * k * Math.exp(-ax * ax));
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

      function showParents(start = 0) {
        list.replaceChildren();
        if (start) btn(list, "Earlier", () => showParents(start - 64));
        dep.parents.slice(start, start + 64).forEach(p => tensorButton(list, p.id, p.i, p.role + " · " +
          (T[p.id].name || p.id) + "[" + p.c + "] = " + format(p.value)));
        if (start + 64 < dep.parents.length) btn(list, "Later", () => showParents(start + 64));
      }
      showParents();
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
      if (op) line(memory, op.writes?.length ? "Write to " + op.writes.join(", ") : op.ir?.aliases?.length ?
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

    function renderHardware() {
      const root = $("tab-hardware");
      if (!root) return;
      root.replaceChildren();
      const tr = s.trace ?? {};
      const env = tr.environment ?? {};
      const prof = tr.profiler ?? {};
      const op = tr.ops?.[s.opIndex];

      const rec = card(root, "EXECUTION TELEMETRY & PROFILER");
      tagBadge(rec, "ACTUALLY RECORDED", "recorded");
      line(rec, `PyTorch ${env.pytorch_version ?? "?"} · CUDA ${env.cuda_available ? (env.device_name || "available") : "not available"} · Capture ${tr.capture_mode ?? "full"}`);
      if (env.capture_note) line(rec, env.capture_note, "notice");
      const events = Array.isArray(prof) ? prof : (prof.events ?? []);
      if (events.length) {
        line(rec, `torch.profiler captured ${events.length} ATen/runtime events:`);
        const list = line(rec, null, "steps");
        for (const ev of events.slice(0, 40)) {
          line(list, `${ev.name} · calls ${ev.count} · CPU ${ev.cpu_time_total_us ?? 0} us · CUDA ${ev.cuda_time_total_us ?? 0} us` + (ev.self_cpu_memory_bytes ? ` · mem ${ev.self_cpu_memory_bytes} B` : ""));
        }
      } else {
        line(rec, "No torch.profiler events in this trace. Switch toolbar Capture dropdown to 'Mode: Profile' and re-run to record real CPU/CUDA event timings.", "notice");
      }

      const unobs = card(root, "HARDWARE OBSERVABILITY BOUNDARY");
      tagBadge(unobs, "UNOBSERVABLE", "unobservable");
      line(unobs, "Physical DRAM addresses, hardware L1/L2 cache line hits, warp instruction scheduling, and fused vendor kernel internal accumulators (cuBLAS/MKL) are not exposed by TorchDispatchMode alone.", "warning");

      const sim = card(root, "CONCEPTUAL HARDWARE / TILED GRID");
      tagBadge(sim, "EDUCATIONAL SIMULATION", "simulated");
      if (!op) {
        line(sim, "Select an operation to inspect its simulated parallel tile / SIMD grid.", "notice");
        return;
      }
      const outT = tr.tensors?.[op.outputs?.[0]];
      const nOut = Math.max(1, outT?.numel ?? 1);
      const isContract = ["contract", "conv2d"].includes(op.ir?.kind);
      const simKind = isContract ? "Tiled 2×2 thread-block MAC grid + warp tree reduction" : op.ir?.kind === "reduce" ? "Parallel tree-reduction lanes (log2 depth)" : "Data-parallel SIMD lane mapping";
      line(sim, `${op.op_full} (${op.ir?.kind ?? "op"}) · ${simKind}`);
      const tileRows = outT?.shape?.length >= 2 ? outT.shape[outT.shape.length - 2] : 1;
      const tileCols = outT?.shape?.length >= 1 ? outT.shape[outT.shape.length - 1] : nOut;
      const dispCols = Math.min(8, Math.max(1, tileCols)), dispRows = Math.min(4, Math.max(1, tileRows));
      const grid = line(sim, null, "hw-grid");
      grid.style.gridTemplateColumns = `repeat(${dispCols}, minmax(0, 1fr))`;
      for (let r = 0; r < dispRows; r++) {
        for (let c = 0; c < dispCols; c++) {
          const flat = r * tileCols + c;
          const isTileHi = Math.floor(r / 2) === 0 && Math.floor(c / 2) === 0 && isContract;
          line(grid, `T(${Math.floor(r / 2)},${Math.floor(c / 2)}) #${flat}`, "hw-cell" + (isTileHi ? " tile-hi" : ""));
        }
      }
    }

    function registry() {
      const root = $("tab-coverage");
      root.replaceChildren();
      const modeRow = row(root);
      btn(modeRow, "Trace Ops", () => { coverageSource = "trace"; registry(); }).classList.toggle("active", coverageSource === "trace");
      btn(modeRow, "ATen Dispatcher Surface", async () => {
        coverageSource = "aten";
        if (!atenCatalog && !window.__PYTORCH_VIS_BOOTSTRAP__) {
          try {
            const res = await fetch("/api/coverage");
            if (res.ok) atenCatalog = await res.json();
          } catch {}
        }
        registry();
      }).classList.toggle("active", coverageSource === "aten");

      const query = field(root, "Find operation ", "", "op-search", "search", 18);
      const list = line(root);

      function filter() {
        list.replaceChildren();
        const q = query.value.toLowerCase();
        if (coverageSource === "aten") {
          if (!atenCatalog) {
            line(list, window.__PYTORCH_VIS_BOOTSTRAP__ ? "Live server required for full PyTorch ATen dispatcher scan." : "Loading ATen dispatcher surface...", "notice");
            return;
          }
          const sumBox = card(list, `ATEN SURFACE · ${atenCatalog.total_overloads} overloads (PyTorch ${atenCatalog.pytorch_version})`);
          line(sumBox, Object.entries(atenCatalog.summary || {}).map(([k, v]) => `${k}: ${v}`).join(" · "));
          let shown = 0;
          for (const entry of atenCatalog.entries ?? []) {
            if (q && !entry.operator.toLowerCase().includes(q) && !entry.status.toLowerCase().includes(q) && !entry.kind.toLowerCase().includes(q)) continue;
            if (shown++ >= 120) { line(list, "Refine search query to inspect remaining matching overloads.", "notice"); break; }
            const box = card(list, entry.operator);
            line(box, `${entry.status} · ${entry.kind} (${entry.level}) · decomp=${entry.has_pytorch_decomp}`);
          }
          return;
        }
        for (const entry of s.trace.coverage ?? []) {
          if (!JSON.stringify(entry).toLowerCase().includes(q)) continue;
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
      if (s.activeTab === "hardware") renderHardware();
      if (s.activeTab === "coverage") registry();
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