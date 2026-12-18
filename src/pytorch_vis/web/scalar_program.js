/**
 * Compile one scalar into seekable, pure mathematical steps. A reference is an
 * occurrence, so two appearances of the same element are still two operands.
 * Arithmetic here explains identities, never a measured instruction schedule.
 */
(function(global) {
  "use strict";
  const f = Lineage.fmt;
  const short = v => typeof v === "number" && Number.isFinite(v) ? String(+v.toPrecision(4)) : f(v);
  const numeric = v => typeof v === "number" || typeof v === "boolean" ? Number(v) :
    v === "inf" ? Infinity : v === "-inf" ? -Infinity : NaN;
  const complex = v => v != null && typeof v === "object" && "re" in v;
  const pair = v => complex(v) ? [numeric(v.re), numeric(v.im)] : [numeric(v), 0];

  function binary(a, b, mul = false) {
    if (!complex(a) && !complex(b)) return mul ? numeric(a) * numeric(b) : numeric(a) + numeric(b);
    const [x, y] = pair(a), [u, v] = pair(b);
    return mul ? {
      re: x * u - y * v,
      im: x * v + y * u
    } : {
      re: x + u,
      im: y + v
    };
  }
  const times = (a, b) => binary(a, b, true);
  const plus = (a, b) => binary(a, b);
  const symbol = n => ({
    add: "+",
    sub: "−",
    rsub: "−",
    mul: "×",
    div: "÷",
    pow: "^",
    relu: "ReLU",
    sigmoid: "σ",
    sqrt: "√",
    gt: ">",
    ge: "≥",
    lt: "<",
    le: "≤",
    eq: "=",
    ne: "≠",
    neg: "−",
    silu: "SiLU",
    gelu: "GELU"
  })[n] ?? n;
  const coord = p => p.id + "[" + p.c.join(",") + "]";

  function compile(op, dep) {
    const n = op.op_name,
      a = op.arguments ?? {},
      kind = op.ir.kind;
    const p = dep.parents,
      steps = [],
      y = dep.value;
    const program = {
      steps,
      dep,
      kind,
      observed: y,
      level: dep.level
    };
    const emit = (label, refs, equation, v, badge, extra = {}) => {
      steps.push({
        label,
        refs,
        equation,
        value: v,
        badge: badge ?? short(v),
        ...extra
      });
    };
    const result = (label, refs, formula = dep.formula, badge = short(y)) =>
      emit(label, refs, formula + " → " + f(y), y, badge, {
        observed: true
      });
    const selected = p.find(v => v.id === op.inputs[0] && v.i === dep.i);
    const unsafeInteger = v => typeof v === "string" && /^-?\d+$/.test(v);
    if (!dep.incomplete && !dep.truncated && p.some(r => unsafeInteger(r.value)) && ["reduce", "contract",
        "scatter", "window", "scan"
      ].includes(kind)) {
      program.level = "symbolic";
      result("Full precision", p, dep.formula + " · exact observed integer");
      return program;
    }
    if (dep.truncated || dep.incomplete) {
      program.partial = true;
      for (const ref of p) emit("Reference", [ref], coord(ref) + " = " + f(ref.value), ref.value);
      if (!p.length) result("Unavailable", [], dep.note);
      return program;
    }
    if (dep.program) {
      for (const record of dep.program) emit(record.label, record.refs, record.equation, record.value, record.badge,
        record);
      if (!steps.length) result("Result", p);
      return program;
    }
    if (kind === "opaque") {
      program.partial = true;
      return program;
    }
    if (kind === "decompose") {
      if (!dep.check) {
        program.partial = true;
        return program;
      }
      program.check = dep.check;
      program.observed = dep.check.observed;
    }

    const weighted = kind === "contract" || kind === "window" && !dep.pool || n === "_sparse_addmm" || program
    .check;
    if (weighted) {
      // The grouping comes from the dependency list, before visibility or sampling.
      let groups = [];
      if (program.check) groups = program.check.terms;
      else if (kind === "contract") {
        for (const ref of p)
          if (ref.role.startsWith("factor ")) {
            const k = +ref.role.slice(7);
            (groups[k] ??= []).push(ref);
          }
      } else
        for (let j = 0; j + 1 < p.length; j += 2) groups.push([p[j], p[j + 1]]);
      let acc = 0;
      for (const [k, refs] of groups.entries()) {
        const args = refs.map(v => v.value);
        if (n === "vdot" && complex(args[0])) args[0] = {
          re: args[0].re,
          im: -numeric(args[0].im)
        };
        const term = args.reduce(times, 1),
          prev = acc;
        acc = plus(acc, term);
        const product = args.map(short).join(" × ");
        emit("Product " + (k + 1), refs, product + " = " + short(term) + "   ·   " + short(prev) + " + " + short(
            term) + " = " + short(acc),
          term, product, {
            prev,
            acc,
            term,
            k
          });
      }
      const bias = p.find(v => v.role === "bias");
      if (bias || a.alpha != null && a.alpha !== 1) {
        const alpha = a.alpha ?? 1,
          beta = a.beta ?? 1;
        const total = plus(times(alpha, acc), bias ? times(beta, bias.value) : 0);
        const formula = short(alpha) + " × " + short(acc) + (bias ? " + " + short(beta) + " × " + short(bias
          .value) : "");
        emit("Affine", bias ? [bias] : [], formula + " = " + short(total), total, "Σ " + short(total), {
          prev: acc,
          acc: total
        });
        acc = total;
      }
      if (!steps.length) emit("Empty sum", [], "Σ ∅ = 0", 0);
      program.total = acc;
      return program;
    }
    if (kind === "softmax" && dep.softmax) {
      const {
        input,
        log,
        m,
        den,
        backward,
        saved,
        total
      } = dep.softmax;
      if (backward) {
        emit("Reduce", p, (log ? "Σ g" : "Σ (g × y)") + " = " + f(total), total);
        result("VJP", p.filter(v => v.i === dep.i), log ? f(input) + " − exp(" + f(saved) + ") × " + f(total) :
          f(saved) + " × (" + f(input) + " − " + f(total) + ")");
      } else {
        const q = selected ? [selected] : [];
        const z = input - m,
          e = Math.exp(z);
        emit("Maximum", p, "max over axis " + a.dim + " = " + f(m), m, "max " + short(m));
        emit("Center", q, f(input) + " − " + f(m) + " = " + f(z), z);
        emit("Exponentiate", q, "exp(" + f(z) + ") = " + f(e), e);
        emit("Sum", p, "Σ exp(x − max) = " + f(den), den, "Σ " + short(den));
        emit("Broadcast", q, "Reuse denominator " + f(den) + " along axis " + a.dim, den, "Z " + short(den));
        result(log ? "Log probability" : "Divide", q, log ? f(z) + " − log(" + f(den) + ")" : f(e) + " ÷ " + f(
        den));
      }
      return program;
    }
    if (kind === "normalize" && dep.norm) {
      const {
        mean,
        variance,
        inv,
        weight,
        bias,
        input,
        output,
        rms,
        eps
      } = dep.norm;
      const domain = p.filter(r => r.role === "data" || r.role.startsWith("running"));
      const affine = p.filter(r => ["bias", "scale"].includes(r.role));
      const running = domain.some(r => r.role.startsWith("running"));
      if (!rms) emit("Mean", domain, running ? "running mean = " + f(mean) : "Σ x ÷ " + domain.length + " = " + f(
        mean), mean, "μ " + short(mean));
      if (output !== 1) {
        emit(rms ? "Mean square" : "Variance", domain, (running ? "running variance" : rms ? "mean(x²)" :
          "mean((x − μ)²)") + " = " + f(variance), variance);
        emit("Reciprocal", [], "1 ÷ √(" + f(variance) + " + " + f(eps) + ") = " + f(inv), inv);
        if (!output) {
          const norm = (numeric(input) - mean) * inv;
          emit("Normalize", selected ? [selected] : [], "(" + f(input) + " − " + f(mean) + ") × " + f(inv) + " = " +
            f(norm), norm);
          result("Affine", affine, f(norm) + " × " + f(weight) + " + " + f(bias));
        }
      }
      return program;
    }
    if (kind === "attention") {
      const query = p.filter(v => v.role === "query");
      for (const record of dep.records) {
        const {
          token,
          dot,
          scale,
          score
        } = record;
        const keys = p.filter(v => v.role === "key " + token);
        let acc = 0;
        for (let k = 0; k < keys.length; k++) {
          const q = query[k],
            key = keys[k],
            term = numeric(q.value) * numeric(key.value),
            prev = acc;
          acc += term;
          const formula = short(q.value) + " × " + short(key.value);
          emit("Q·K [" + token + "," + k + "]", [q, key], formula + " + " + short(prev) + " = " + short(acc), term,
            formula, {
              acc,
              prev,
              term
            });
        }
        const mask = p.filter(v => v.role === "mask")[token];
        emit("Score " + token, mask ? [mask] : [], f(dot) + " × " + f(scale) + " + mask = " + f(score), score);
      }
      const scores = dep.records.map(v => v.score),
        max = Math.max(...scores);
      const den = scores.reduce((total, v) => total + Math.exp(v - max), 0);
      emit("Maximum", [], "max score = " + f(max), max);
      emit("Denominator", [], "Σ exp(score − max) = " + f(den), den);
      if (dep.records.some(r => r.p !== undefined)) {
        for (const {
            token,
            score,
            p: prob,
            v,
            acc
          }
          of dep.records) {
          const refs = p.filter(r => r.role === "value " + token);
          emit("Probability " + token, [], "exp(" + short(score) + " − " + short(max) + ") ÷ " + short(den) +
            " = " + short(prob), prob);
          const product = short(prob) + " × " + short(v);
          emit("Weight " + token, refs, product + "    Σ " + short(acc), prob * v, product, {
            acc
          });
        }
      } else result("Log sum", [], "max + log(denominator)");
      return program;
    }

    if (kind === "fourier" && dep.records.length) {
      dep.records.forEach(({
        theta,
        scale,
        re,
        im
      }, j) => {
        const ref = p[j],
          acc = {
            re,
            im
          };
        emit("Frequency " + j, [ref], short(ref.value) + " × exp(i × " + short(theta) + ") × " + short(scale) +
          "    Σ " + short(acc),
          acc, "Σ " + short(acc), {
            acc
          });
      });
      return program;
    }
    if (kind === "interpolate") {
      dep.records.forEach(({
        weight,
        v,
        total
      }, j) => {
        const product = short(weight) + " × " + short(v);
        emit("Neighbor " + (j + 1), [p[j]], product + "   Σ " + short(total), weight * v, product, {
          acc: total
        });
      });
      return program;
    }

    if (kind === "reduce" || kind === "scan" || dep.pool || kind === "backscatter" || kind === "scatter") {
      const scattered = kind === "scatter" || kind === "backscatter";
      const routing = p.filter(v => v.role.includes("index"));
      if (routing.length) emit("Route", routing, "Destination " + coord(dep) + " · " + routing.length +
        " index references", dep.i, "#" + dep.i);
      let values = scattered ? p.filter(v => v.role === "base").concat(p.filter(v => v.role === "write" || v
        .role === "incoming")) : p;
      const method = dep.pool ? (dep.pool.max ? "max" : "mean") : scattered ? (kind === "backscatter" || n.endsWith(
        "add") || a.accumulate ? "sum" : a.reduce ?? "replace") : n;
      const max = ["amax", "max", "argmax", "cummax"].includes(method),
        min = ["amin", "min", "argmin", "cummin"].includes(method);
      const mul = ["prod", "cumprod", "multiply"].includes(method);
      const sum = ["sum", "cumsum", "nansum", "mean", "nanmean", "trace", "add"].includes(method);
      if (n === "mse_loss" || n === "l1_loss" || n === "smooth_l1_loss") {
        let acc = 0;
        for (let j = 0; j < p.length; j += 2) {
          const v = numeric(p[j].value) - numeric(p[j + 1].value),
            abs = Math.abs(v);
          const term = n === "mse_loss" ? v * v : n === "l1_loss" ? abs : abs < a.beta ? .5 * v * v / a.beta : abs -
            .5 * a.beta;
          acc += term;
          emit("Loss " + (1 + j / 2), p.slice(j, j + 2), short(p[j].value) + " − " + short(p[j + 1].value) + " = " +
            short(v) + "    ℓ = " + short(term), term, short(term), {
              acc
            });
        }
        if (a.reduction === 1) result("Mean", [], f(acc) + " ÷ " + p.length / 2);
      } else if ((max || min || mul || sum) && !(scattered && a.value != null)) {
        let acc = mul ? 1 : max ? -Infinity : min ? Infinity : 0,
          count = 0;
        for (const v of values) {
          if (method.startsWith("nan") && v.value === "nan") {
            emit("Ignore NaN", [v], "NaN omitted", acc);
            continue;
          }
          const prev = acc;
          let term = v.value;
          if (v.role === "write") term = times(term, a.alpha ?? 1);
          if (v.role === "incoming" && a.scale_grad_by_freq) term = numeric(term) / values.length;
          acc = mul ? times(acc, term) : max ? Math.max(acc, numeric(term)) : min ? Math.min(acc, numeric(term)) :
            plus(acc, term);
          const expression = max || min ? (max ? "max" : "min") + "(" + short(prev) + ", " + short(term) + ")" :
            short(prev) + (mul ? " × " : " + ") + short(term);
          emit((min || max ? "Compare " : "Fold ") + (++count), [v], expression + " = " + short(acc), acc, short(
            acc), {
            acc,
            prev
          });
        }
        if (method.includes("mean") && values.length) {
          const divisor = dep.pool?.divisor ?? count;
          result("Divide", [], divisor ? short(acc) + " ÷ " + divisor : "No finite contributors");
        }
        if (n.startsWith("arg") || op.outputs.indexOf(dep.id) === 1 && ["min", "max", "cummax", "cummin"].includes(
            n) || dep.pool?.output)
          result("Index", p.filter(v => v.role === "winner"), "Observed index");
      } else if (["logsumexp", "logcumsumexp"].includes(method)) {
        const m = Math.max(...values.map(v => numeric(v.value)));
        emit("Maximum", values, "max = " + f(m), m);
        let total = 0;
        if (Number.isFinite(m))
          for (const ref of values) {
            const z = numeric(ref.value) - m;
            const e = Math.exp(z);
            total += e;
            emit("Exponential", [ref], "exp(" + short(z) + ") = " + short(e) + "  ·  Σ " + short(total), e, short(
              e), {
                acc: total
              });
          }
        result("Log sum", [], Number.isFinite(m) ? short(m) + " + log(" + short(total) + ")" :
        "Non-finite maximum");
      } else if (["linalg_vector_norm", "norm"].includes(method)) {
        const ord = numeric(a.ord ?? a.p ?? 2);
        let total = ord === -Infinity ? Infinity : 0;
        for (const v of values) {
          const mag = complex(v.value) ? Math.hypot(...pair(v.value)) : Math.abs(numeric(v.value));
          const x = ord === 0 ? Number(mag !== 0) : Number.isFinite(ord) ? mag ** ord : mag;
          total = ord === Infinity ? Math.max(total, x) : ord === -Infinity ? Math.min(total, x) : total + x;
          emit("Magnitude", [v], "|" + short(v.value) + "| = " + short(mag) + "  ·  contribution " + short(x), x);
        }
        result("Norm", [], !Number.isFinite(ord) || ord === 0 ? "p = " + ord + " · aggregate " + short(total) :
          short(total) + " ^ (1/" + ord + ")");
      } else if (["count_nonzero", "any", "all"].includes(method)) {
        let acc = method === "all" ? true : method === "any" ? false : 0;
        for (const v of values) {
          const truth = complex(v.value) ? pair(v.value).some(n => n !== 0) : numeric(v.value) !== 0;
          const prev = acc;
          acc = method === "any" ? acc || truth : method === "all" ? acc && truth : acc + Number(truth);
          emit("Test", [v], method + "(" + prev + ", " + truth + ") → " + acc, acc);
        }
      } else if (["var", "std", "var_mean", "std_mean"].includes(method)) {
        const mean = values.reduce((s, v) => s + numeric(v.value), 0) / values.length;
        emit("Mean", values, "μ = " + f(mean), mean);
        let acc = 0;
        for (const v of values) {
          const term = (numeric(v.value) - mean) ** 2;
          acc += term;
          emit("Deviation", [v], "(" + short(v.value) + " − " + short(mean) + ")² = " + short(term), term, short(
            term), {
            acc
          });
        }
        result("Statistic", [], dep.steps.at(-1) ?? n);
      } else if (method === "replace") {
        result("Write", values, dep.note && values.length > 1 ? "Competing writes · winner unobserved" : dep
          .formula);
      } else if (dep.steps.length) {
        for (const step of dep.steps) emit("Group", values, step, null, n);
        result("Result", [], dep.formula);
      } else result("Evaluate", values, dep.formula);
      if (!steps.length) result("Empty domain", [], dep.formula);
      if (!steps.at(-1).observed && steps.at(-1).value !== undefined && values.length && ["mse_loss", "l1_loss",
          "smooth_l1_loss"
        ].includes(n) && a.reduction === 2) result("Sum", [], "Σ loss");
      return program;
    }
    if (kind === "order") {
      const winner = p.filter(v => v.role === "winner");
      emit("Compare", p, "Compare " + p.length + " candidates along axis " + a.dim, null, n);
      result("Select", winner, "Recorded index " + (winner.length ? coord(winner[0]) : "?"));
    } else if (kind === "index" || kind === "nonzero" || kind === "repeats" || kind === "sparse") {
      const selectors = p.filter(v => /index|mask|prefix|count/.test(v.role));
      if (selectors.length) emit("Locate", selectors, selectors.slice(0, 4).map(v => coord(v) + " = " + short(v
        .value)).join(" · "), null, "index");
      const data = p.filter(v => !selectors.includes(v));
      result("Select", data, dep.formula + (data.length ? "  " + coord(data[0]) : ""));
    } else if (n === "quantize_per_tensor" && dep.quant) {
      const {
        code,
        scale,
        zero
      } = dep.quant;
      emit("Scale", p, f(p[0].value) + " ÷ " + f(scale), numeric(p[0].value) / scale);
      emit("Round & clamp", [], "round + " + zero + " → observed code " + code, code);
      result("Decode", [], "(" + code + " − " + zero + ") × " + f(scale));
    } else if (n === "dequantize" && dep.quant) {
      const {
        code,
        scale,
        zero
      } = dep.quant;
      result("Decode", p, "(" + code + " − " + zero + ") × " + f(scale));
    } else if (n === "_to_copy" && p.length) {
      emit("Read", p, "Stored " + f(p[0].value), p[0].value);
      result("Convert", [], "Cast " + f(p[0].value) + " to " + dep.dtype);
    } else if (dep.derivative !== undefined) {
      emit("Local derivative", p.slice(1), dep.steps[0], dep.derivative);
      result("VJP", p.slice(0, 1), dep.steps[1]);
    } else if (kind === "point" && n === "glu") {
      const gate = 1 / (1 + Math.exp(-numeric(p[1].value)));
      emit("Gate", [p[1]], "σ(" + f(p[1].value) + ") = " + f(gate), gate);
      result("Multiply", [p[0]], f(p[0].value) + " × " + f(gate));
    } else if (kind === "point") {
      result("Apply", p, dep.formula, symbol(n) + " = " + short(y));
    } else if (kind === "source") {
      const start = a.start ?? 0,
        step = a.step ?? 1;
      let formula = dep.formula;
      if (n === "arange") formula = f(start) + " + " + dep.i + " × " + f(step);
      else if (["linspace", "logspace"].includes(n) && !a.start?.tensor && !a.end?.tensor) {
        const v = a.steps <= 1 ? Number(a.start) : Number(a.start) + (Number(a.end) - Number(a.start)) * dep.i / (a
          .steps - 1);
        formula = n === "linspace" ? "linear sample " + f(v) : f(a.base ?? 10) + " ^ " + f(v);
      } else if (n === "eye") formula = dep.c[0] === dep.c[1] ? "diagonal" : "off diagonal";
      else if (y === null) formula = dep.note || "Unobserved";
      result("Observe", [], formula);
    } else result("Read", p, dep.formula);
    return program;
  }

  function sample(program, t) {
    if (!program?.steps.length) return null;
    const progress = Math.min(1, Math.max(0, (t - .06) / .72));
    const count = program.steps.length,
      index = Math.min(count - 1, Math.floor(progress * count));
    return {
      step: program.steps[index],
      index,
      count,
      u: progress * count - index,
      send: Math.max(0, Math.min(1, (t - .78) / .20))
    };
  }
  global.ScalarProgram = {
    compile,
    sample,
    short
  };
})(globalThis);