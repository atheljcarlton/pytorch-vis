"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
for (const f of ["factorization", "lineage", "domains", "scalar_program", "voxel_layout"]) require(
  "../src/pytorch_vis/web/" + f + ".js");
const G = Geometry,
  L = Lineage;
const runs = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

for (let n = 1; n <= 30; n++) {
  // Independent brute force with no divisor generation.
  const all = new Set();

  function search(path, p) {
    if (p === n && path.length) all.add(path.join());
    if (path.length < 4)
      for (let j = 1; p * j <= n; j++) search([...path, j], p * j);
  }
  search([], 1);
  const shapes = Array.from(G.shapes(n, 4));
  assert.equal(all.size, shapes.length);
  assert.deepEqual(all, new Set(shapes.map(s => s.join())));
  for (const s of shapes) {
    assert.equal(G.product(s), n);
    for (let j = 0; j < n; j++) assert.equal(G.flat(G.coords(j, s), s), j);
  }
}
assert.deepEqual([...G.shapes(0, 5)], []);
assert.deepEqual(G.coords(0, []), []);
assert.deepEqual(G.primes(24), [2, 2, 2, 3]);
assert.deepEqual([...G.shapes(24, 4, {
  prefix: [2],
  rank: 3,
  ones: false
})], [
  [2, 2, 6],
  [2, 3, 4],
  [2, 4, 3],
  [2, 6, 2]
]);
assert.deepEqual(G.merge(G.split([4, 6], 1, [2, 3]), 1, 2), [4, 6]);
assert.throws(() => G.check([1, 2], 3));
assert.throws(() => G.permutation([1, 1], 2));

const t = runs.permute_view.tensors[runs.permute_view.named_tensors.mat];
for (const shape of G.shapes(24, 4)) {
  const perm = shape.map((_, k) => shape.length - 1 - k);
  const config = {
    shape,
    perm,
    order: "column",
    dirs: shape.map(() => "X"),
    gaps: shape.map(() => .5)
  };
  const l = PTVisLayout.layoutTensor(t, [0, 0, 0], "nested", {
    config
  });
  assert.equal(new Set(l.items.map(e => e.pos.join())).size, 24);
  assert.deepEqual(l.items.map(e => e.i), Array.from({
    length: 24
  }, (_, j) => j));
}

const seen = new Set();
let compared = 0;
for (const [name, tr] of Object.entries(runs))
  for (const op of tr.ops) {
    seen.add(op.op_full);
    for (const id of op.outputs) {
      const y = tr.tensors[id];
      for (let j = 0; j < y.values.length; j++) {
        const i = G.logical(y, j),
          r = L.inspect(tr, id, i);
        const detail = [name, op.op_full, id, i, r.note].join(" ");
        assert.equal(G.slot(y, i), j);
        assert(!r.truncated, detail);
        if (r.complex) {
          assert(Math.abs(r.complex.re - r.value.re) < 1e-5, detail);
          assert(Math.abs(r.complex.im - r.value.im) < 1e-5, detail);
        }
        if (Number.isFinite(r.calculated) && typeof r.value === "number") {
          compared++;
          assert(Math.abs(r.calculated - r.value) < .0001 * Math.max(1, Math.abs(r.value)), detail);
        }
        if (["map", "assemble", "index"].includes(op.ir.kind) && !["view_as_real", "_to_copy", "copy",
            "masked_fill", "view_as_complex"
          ].includes(op.op_name)) {
          const src = r.parents.find(x => x.role === "data");
          if (src && src.value !== null) assert.deepEqual(src.value, y.values[j], detail);
        }
        if (name === "collisions" && op.op_name === "scatter_add") {
          const values = r.parents.filter(p => p.role !== "index").map(p => p.value);
          assert.equal(values.reduce((a, b) => a + b, 0), r.value);
          if (i === 2) assert.equal(r.parents.filter(p => p.role === "write").length, 2);
        }
        if (op.op_name === "add" && op.arguments.alpha === 1 && r.parents.length === 2 && r.parents.every(p =>
            typeof p.value === "number")) {
          const [a, b] = r.parents;
          assert(Math.abs(a.value + b.value - r.value) < .0001, detail);
        }
      }
    }
    for (const mode of PTVisLayout.FACTOR_MODES) {
      const scene = PTVisLayout.buildOpScene(tr, op.id, 1, {
        factorMode: mode.id
      });
      if (op.ir.kind === "opaque") assert.equal(scene.beams.length, 0);
      for (const id of op.outputs) {
        const y = tr.tensors[id];
        const items = scene.instances.filter(v => v.tensorId === id);
        assert.equal(items.length, y.values.length, [name, op.op_full, id].join(" "));
        const geometry = PTVisLayout.layoutTensor(y, [0, 0, 0], mode.id);
        const origin = scene.boxes.find(b => b.tensorId === id).center;
        for (const [j, v] of items.entries()) {
          assert.deepEqual(v.value, G.value(y, v.flatIdx));
          assert.equal(v.alpha, 1);
          v.pos.forEach((a, k) => assert(Math.abs(a - origin[k] - geometry.items[j].pos[k]) < 1e-5, [name, op
            .op_full, id, mode.id, k, a, origin, geometry.items[j].pos
          ].join(" ")));
        }
      }
    }
  }
const br = runs.broadcast;
assert.equal(L.consumers(br, br.named_tensors.a, 0).matches.length, 4);
const sample = runs.sample,
  tiled = sample.tensors[sample.named_tensors.y];
assert.equal(G.value(tiled, 1), null);

// Verify semantic stage animations across intermediate times t < 1
const addOp = br.ops.find(o => o.op_name === "add");
const bcastMid = PTVisLayout.buildOpScene(br, addOp.id, 0.25, {
  scope: "all"
});
assert(bcastMid.instances.some(v => v.ghost), "Expected broadcast ghost expansion at t=0.25");

const attn = runs.attention;
const smOp = attn.ops.find(o => o.op_name === "_softmax");
const smMid = PTVisLayout.buildOpScene(attn, smOp.id, 0.5, {
  scope: "selected"
});
assert(smMid.instances.some(v => v.ghost), "Expected softmax stage aggregator at t=0.5");

const conv = runs.conv2d;
const cvOp = conv.ops.find(o => o.op_name === "convolution");
const cvMid = PTVisLayout.buildOpScene(conv, cvOp.id, 0.2, {
  scope: "selected"
});
assert(cvMid.boxes.some(b => b.minor), "Expected receptive field window highlight box");

const col = runs.collisions;
const scOp = col.ops.find(o => o.op_name === "scatter_add");
const scMid = PTVisLayout.buildOpScene(col, scOp.id, 0.5, {
  scope: "all"
});
assert(scMid.statusNote.includes("write collision"), "Expected write collision note");
assert(scMid.instances.some(v => v.ghost && v.text === "Σ!"), "Expected collision marker");

// Verify new quant + CSR + repeat_interleave preset
const qcsr = runs.quant_sparse_csr;
const csrSnap = qcsr.tensors[qcsr.named_tensors.csr];
assert.equal(csrSnap.compressed.format, "sparse_csr");
const repOp = qcsr.ops.find(
  o => o.op_name === "index_select" || o.op_full === "aten.repeat_interleave.self_Tensor" || o.op_full ===
  "aten.repeat_interleave.self_int"
);
assert(repOp && ["map", "index"].includes(repOp.ir.kind));

// Verify extra scalar math, normalization, reductions, and structural ops
const extras = runs.extras;
assert(extras.ops.every(o => o.ir && o.ir.kind !== "opaque"), "Expected non-opaque IR for extras ops");
for (const name of ["glu", "erf", "logsumexp", "atan2", "clamp", "var", "std", "amax", "argmin"]) {
  const op = extras.ops.find(o => o.op_name === name);
  assert(op, `Expected op ${name} in extras`);
  const oid = op.outputs[0];
  const info = L.inspect(extras, oid, 0);
  assert(info && info.parents.length > 0, `Expected lineage parents for ${name}`);
  assert(Number.isFinite(info.calculated), `Expected exact calculation for ${name}`);
}

// Verify seamless scalar-level product & sum choreography on matmul/point
const mmRun = runs.matmul;
const mmOp = mmRun.ops.find(o => o.ir?.kind === "contract");
const mmMid = PTVisLayout.buildOpScene(mmRun, mmOp.id, 0.5, {
  scope: "selected"
});
assert(mmMid.instances.some(v => v.ghost && v.badge?.includes("×")), "Expected scalar product node at t=0.5");
assert(mmMid.activeStep.includes("×"), "Expected live product equation in activeStep");
const mmSum = PTVisLayout.buildOpScene(mmRun, mmOp.id, 0.88, {
  scope: "selected"
});
assert(mmSum.instances.some(v => v.ghost && v.badge?.startsWith("Σ ")), "Expected running sum node at t=0.88");
assert(mmSum.beams.some(b => b.arrow), "Expected directional arrow into destination");

const addPt = PTVisLayout.buildOpScene(br, addOp.id, 0.5, {
  scope: "selected"
});
assert(addPt.instances.some(v => v.ghost && v.badge?.startsWith("+ = ")), "Expected scalar operator node on add");

// Verify parallel whole-tensor execution & multi-tensor element picking spotlight
const mmPar = PTVisLayout.buildOpScene(mmRun, mmOp.id, 0.55, {
  scope: "all"
});
assert(mmPar.activeStep.includes("Parallel outer-product"), "Expected parallel outer-product description");
const aId = mmOp.inputs[0],
  bId = mmOp.inputs[1],
  cId = mmOp.outputs[0];
const mmPick = PTVisLayout.buildOpScene(mmRun, mmOp.id, 0.55, {
  scope: "all",
  selections: {
    [aId]: 1,
    [bId]: 8
  }
});
assert.equal(mmPick.instances.find(v => v.tensorId === aId && v.flatIdx === 1).highlight, 1);
assert.equal(mmPick.instances.find(v => v.tensorId === bId && v.flatIdx === 8).highlight, 1);
assert.equal(mmPick.instances.find(v => v.tensorId === cId && v.flatIdx === 3).highlight, 1);
assert(mmPick.instances.some(v => v.ghost && v.badge?.includes("×")),
  "Expected highlighted product badge for multi-tensor pick");

assert(compared > 1200);
console.log("Checked", compared, "numerical results and", seen.size, "overload endpoints across six layouts");
// Validate transient arithmetic as well as endpoints. Each occurrence refers to an
// actual captured coordinate, including repeated inputs and equal-valued operands.
const near = (x, y) => Math.abs(x - y) < .0002 * Math.max(1, Math.abs(y));
let programs = 0,
  intermediates = 0;
const families = new Set();
for (const [name, tr] of Object.entries(runs))
  for (const op of tr.ops) {
    for (const id of op.outputs) {
      const y = tr.tensors[id];
      if (!y.numel) continue;
      for (const i of new Set([0, Math.floor(y.numel / 2), y.numel - 1])) {
        const detail = [name, op.op_full, id, i].join(" ");
        const dep = L.inspect(tr, id, i);
        const plan = ScalarProgram.compile(op, dep);
        programs++;
        if (!plan.partial) assert(plan.steps.length, detail + " empty animation");
        for (const [index, step] of plan.steps.entries()) {
          const time = .06 + .72 * (index + .5) / plan.steps.length;
          assert.equal(ScalarProgram.sample(plan, time).step, step, detail);
          for (const ref of step.refs) {
            const t = tr.tensors[ref.id];
            assert.equal(G.flat(ref.c, t.shape), ref.i, detail);
            assert.deepEqual(ref.value, G.value(t, ref.i), detail);
          }
          if (typeof step.term === "number" && Number.isFinite(step.term)) {
            assert(near(step.prev + step.term, step.acc), detail);
            intermediates++;
          }
        }
        if (Number.isFinite(plan.total) && Number.isFinite(plan.observed)) assert(near(plan.total, plan.observed),
          detail);
        if (!plan.partial && ["reduce", "scan", "window", "scatter", "backscatter", "interpolate"].includes(plan
          .kind)) {
          const last = plan.steps.at(-1);
          const lastValue = last.observed ? last.value : (last.acc ?? last.value);
          if (Number.isFinite(lastValue) && Number.isFinite(plan.observed)) assert(near(lastValue, plan.observed),
            detail + " " + lastValue + " vs " + plan.observed);
        }
        if (families.has(op.op_full)) continue;
        families.add(op.op_full);
        for (const scope of ["selected", "all", "group"]) {
          const opts = {
            scope,
            selection: {
              id,
              i
            },
            factorMode: "rotate_axes"
          };
          const frames = [0, .08, .29, .50, .76, .88, 1].map(time => PTVisLayout.buildOpScene(tr, op.id, time, opts));
          for (const scene of frames) {
            for (const v of scene.instances) {
              assert(v.pos.every(Number.isFinite) && v.scale.every(Number.isFinite), detail);
              assert(Number.isFinite(v.alpha) && v.alpha >= 0 && v.alpha <= 1, detail);
              if (v.origin) assert.deepEqual(v.value, G.value(tr.tensors[v.origin.id], v.origin.i), detail);
            }
            if (op.ir.kind === "opaque") assert(!scene.instances.some(v => v.ghost), detail);
          }
          assert.deepEqual(PTVisLayout.buildOpScene(tr, op.id, .29, opts).instances, frames[2].instances, detail +
            " nondeterministic scrub");
          assert(!frames.at(-1).instances.some(v => v.ghost), detail);
        }
      }
    }
  }
console.log("Verified", programs, "scalar programs,", intermediates, "product terms and", families.size,
  "animated overloads");



// Equal probabilities must never determine which numerator flies to the output.
const special = runs.identities,
  ids = special.named_tensors;
for (const name of ["softmax", "logsoftmax"]) {
  const id = ids[name];
  for (const i of [0, 5, 17]) {
    const op = special.ops[special.tensors[id].producer];
    const scene = PTVisLayout.buildOpScene(special, op.id, .70, {
      scope: "selected",
      selection: {
        id,
        i
      }
    });
    assert.equal(scene.program.steps.at(-1).refs.length, 1);
    assert.equal(scene.program.steps.at(-1).refs[0].i, i);
    assert.equal(scene.program.steps.at(-1).refs[0].id, op.inputs[0]);
    assert.equal(scene.program.steps.at(-1).value, special.tensors[id].values[i]);
  }
}
const programFor = id => ScalarProgram.compile(special.ops[special.tensors[id].producer], L.inspect(special, id, 0));
assert.equal(programFor(ids.long_sum).steps.length, 20);
assert.equal(programFor(ids.long_sum).steps.at(-1).acc, 210);
assert.deepEqual(programFor(ids.complex_mm).total, special.tensors[ids.complex_mm].values[0]);

for (const call of runs.einsum.calls.filter(c => c.plan)) {
  const plan = call.plan,
    id = call.output,
    y = runs.einsum.tensors[id];
  const contraction = {
    op_name: "einsum",
    inputs: plan.inputs,
    outputs: [id],
    ir: {
      kind: "contract",
      level: "compositional",
      plan,
      aliases: [],
      stages: ["multiply", "sum"]
    }
  };
  for (let i = 0; i < y.numel; i++) {
    const opts = {
      contraction,
      scope: "selected",
      selection: {
        id,
        i
      }
    };
    const scene = PTVisLayout.buildOpScene(runs.einsum, call.end - 1, .6, opts);
    assert.equal(scene.program.steps.length, plan.products);
    assert(near(scene.program.total, G.value(y, i)));
  }
}
const unknown = PTVisLayout.buildOpScene(sample, tiled.producer, .5, {
  scope: "selected",
  selection: {
    id: tiled.id,
    i: 1
  }
});
assert(unknown.program.partial);
assert.equal(unknown.program.observed, null);