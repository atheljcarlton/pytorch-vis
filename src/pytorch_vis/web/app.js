/**
 * Main controller for the pytorch-vis 90s Retro 3D IDE & Trace Viewer.
 */
(function() {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    trace: {
      tensors: {},
      ops: [],
      variables: [],
      modules: []
    },
    presets: [],
    opIndex: 0,
    t: 0.65,
    playing: false,
    loop: true,
    frozen: false,
    frozenAnchor: null,
    speed: 1,
    direction: 1,
    selection: null,
    selections: {},
    breakpoints: new Set(),
    lastHitBreakpoint: -1,
    highlightIndex: null,
    execModel: "math",
    configs: {},
    viewMode: "stage", // "stage" | "overview"
    factorMode: "nested",
    tensorFactorOverrides: {},
    palette: "retro",
    ws: null,
    wsConnected: false,
    runSeq: 0,
    errorLine: null,
    autoLive: true,
    activeTab: "inspect",
    lastOpCount: -1,
  };

  let inspector, shownProgram = null,
    lastFrame = null;
  const put = (id, text) => {
    if ($(id).textContent !== text) $(id).textContent = text;
  };

  function termSeek(k) {
    const n = shownProgram?.steps.length;
    if (n) seek(k < 0 ? 0 : k >= n ? 1 : .06 + .72 * (k + .64) / n);
  }

  function showCalculation(scene) {
    const {
      program,
      frame,
      activeTarget,
      activeStep
    } = scene;
    const op = state.viewMode === "overview" ? null : state.trace.ops[state.opIndex];
    const label = program?.check ? "Reconstruct " + program.check.id + "[" + program.check.c + "]" :
      activeTarget ? activeTarget.tensorName + "[" + activeTarget.c + "]" : state.viewMode === "overview" ?
      "Workspace" : op?.op_full ?? "Tensor";
    const refs = frame?.step.refs ?? [];
    const names = refs.slice(0, 3).map(p => (state.trace.tensors[p.id].name ?? p.id) + "[" + p.c + "]");
    put("math-output", label + (names.length ? "  ←  " + names.join(" · ") + (refs.length > 3 ? " +" + (refs
      .length - 3) : "") : ""));
    $("math-output").title = $("math-output").textContent;
    put("math-mode", !program ? op?.ir?.level ?? "" : program.partial ? "Incomplete" : program.dep.difference ?
      "Math ≠ captured" : program.check ? "Identity check" :
      frame?.send > 0 ? "Observed" : program.level === "compositional" ? "Conceptual" : "Scalar");
    put("math-step", frame ? (frame.index + 1) + " / " + frame.count : "—");
    put("current-math", activeStep || op?.ir?.note || scene.pathNote || "Select a scalar");
    $("current-math").title = $("current-math").textContent;
    const rail = $("term-rail");
    const start = Math.max(0, Math.min((frame?.count ?? 0) - 7, (frame?.index ?? 0) - 3));
    if (shownProgram !== program || rail.dataset.start !== String(start)) {
      shownProgram = program;
      rail.replaceChildren();
      rail.dataset.start = start;
      program?.steps.slice(start, start + 7).forEach((step, j) => {
        const b = document.createElement("button");
        b.textContent = step.label;
        b.title = step.equation;
        b.onclick = () => termSeek(j + start);
        rail.append(b);
      });
    }
    for (const [j, b] of [...rail.children].entries()) {
      b.classList.toggle("now", start + j === frame.index);
      b.classList.toggle("done", start + j < frame.index);
    }
    for (const dir of ["prev", "next"]) $("term-" + dir).disabled = !frame;
    lastFrame = frame;
  }

  function advanceOutput(op, dir) {
    if (!$("sweep").checked || !op) return false;
    const ids = op.outputs.filter(id => state.trace.tensors[id].numel);
    if (!ids.length) return false;
    let j = ids.indexOf(state.selection?.id),
      i = state.selection?.i ?? 0;
    if (j < 0) {
      j = dir > 0 ? 0 : ids.length - 1;
      i = dir > 0 ? 0 : state.trace.tensors[ids[j]].numel - 1;
    } else {
      i += dir;
      if (i < 0 || i >= state.trace.tensors[ids[j]].numel) {
        j += dir;
        if ((j < 0 || j >= ids.length) && !state.loop) {
          seek(dir > 0 ? 1 : 0);
          return true;
        }
        j = (j + ids.length) % ids.length;
        i = dir > 0 ? 0 : state.trace.tensors[ids[j]].numel - 1;
      }
    }
    state.t = dir > 0 ? 0 : 1;
    state.selection = {
      id: ids[j],
      i
    };
    state.selections = {};
    inspector.refresh();
    updateClearPicksBtn();
    return true;
  }

  function options() {
    return {
      contraction: state.contraction,
      highlightIndex: state.highlightIndex,
      depth: state.depth ?? 1024,
      scope: $("scope").value,
      getFactorMode,
      palette: state.palette,
      factorMode: state.factorMode,
      configs: state.configs,
      overrides: state.tensorFactorOverrides,
      selection: state.selection,
      selections: state.selections,
      view: $("view").value,
      component: $("component").value,
      budget: +$("budget").value
    };
  }

  function updateClearPicksBtn() {
    const btn = $("btn-clear-picks");
    if (!btn) return;
    const count = Object.keys(state.selections).length;
    btn.classList.toggle("hidden", count === 0);
    if (count > 0) btn.textContent = `× Picks (${count})`;
  }

  function jump(index, id = null, i = 0) {
    state.opIndex = index;
    state.viewMode = "stage";
    $("btn-mode-stage").classList.add("active");
    $("btn-mode-overview").classList.remove("active");
    if (state.frozen) state.frozenAnchor = captureFreezeAnchor(index);
    if (["solo", "gradient", "storage"].includes($("view").value)) $("view").value = "nested";
    state.selection = id ? {
      id,
      i
    } : null;
    state.selections = id ? {
      [id]: i
    } : {};
    updateClearPicksBtn();
    state.playing = false;
    updatePlayBtn();
    syncOpSelectionUI(true);
  }

  function select(id, i = 0, follow = false, tab = "inspect", recordPick = true) {
    const t = state.trace.tensors[id];
    if (!t) return;
    state.selection = {
      id,
      i
    };
    if (recordPick) {
      state.selections[id] = i;
      updateClearPicksBtn();
    }
    const op = state.contraction ?? state.trace.ops[state.opIndex];
    if (follow && op && !op.inputs.includes(id) && !op.outputs.includes(id)) {
      const k = t.producer ?? t.consumers?.[0];
      if (k != null) jump(k, id, i);
      else $("view").value = "solo";
    }
    inspector.refresh();
    document.querySelector('[data-tab="' + tab + '"]').click();
    if (follow || $("view").value === "solo") fitNextRender();
  }

  function seek(t) {
    state.t = Math.max(0, Math.min(1, t));
    state.playing = false;
    morphPrevPos = null;
    outgoing = null;
    updatePlayBtn();
  }
  let engine = null;
  let debounceTimer = null;
  let morphPrevPos = null;
  let morphStartMs = 0;
  const MORPH_DURATION_MS = 420;
  let outgoing = null,
    lastBoundary = null;

  function transition(index) {
    if (!state.playing || state.viewMode !== "stage" || window.matchMedia("(prefers-reduced-motion: reduce)")
      .matches) return;
    if (index === lastBoundary) return;
    lastBoundary = index;
    const old = engine?.scene;
    if (!old?.instances.length) return;
    // Reuse only versioned identities common to both stages. Never match by value.
    snapshotMorphOrigin();
    outgoing = old.instances.filter(v => !v.ghost).slice(0, 3000);
  }

  function getFactorMode(tensorId) {
    return state.tensorFactorOverrides[tensorId] || state.factorMode;
  }

  function snapshotMorphOrigin() {
    const curScene = engine && engine.scene;
    if (!curScene || !curScene.instances || !curScene.instances.length) return;
    const map = new Map();
    for (const v of curScene.instances) {
      if (!v.ghost) map.set(`${v.tensorId}:${v.flatIdx}`, [v.pos[0], v.pos[1], v.pos[2]]);
    }
    outgoing = null;
    morphPrevPos = map;
    morphStartMs = performance.now();
  }

  function updateFactorBtn() {
    const btn = $("btn-factor");
    if (!btn) return;
    const lbl = window.PTVisLayout.getFactorModeLabel(state.factorMode);
    const hasCustom = Object.keys(state.tensorFactorOverrides).length > 0;
    btn.textContent = `FACTOR: ${lbl}${hasCustom ? "*" : ""}`;
    btn.classList.toggle("active", state.factorMode !== "nested" || hasCustom);
  }

  function cycleGlobalFactor() {
    snapshotMorphOrigin();
    state.configs = {};
    inspector.refresh();
    state.factorMode = window.PTVisLayout.nextFactorMode(state.factorMode);
    state.tensorFactorOverrides = {};
    updateFactorBtn();
    renderInspectorVars();
    fitNextRender();
  }

  function cycleTensorFactor(tensorId) {
    if (!tensorId) return;
    snapshotMorphOrigin();
    delete state.configs[tensorId];
    inspector.refresh();
    fitNextRender();
    const cur = getFactorMode(tensorId);
    const nxt = window.PTVisLayout.nextFactorMode(cur);
    if (nxt === state.factorMode) {
      delete state.tensorFactorOverrides[tensorId];
    } else {
      state.tensorFactorOverrides[tensorId] = nxt;
    }
    updateFactorBtn();
    renderInspectorVars();
  }

  function init() {
    const glCanvas = $("gl-canvas");
    const hudCanvas = $("hud-canvas");

    engine = new window.PTVisEngine.VoxelEngine(glCanvas, hudCanvas, onHoverVoxel, (voxel) => {
      if (voxel && voxel.tensorId) {
        select(voxel.tensorId, voxel.flatIdx);
      }
    });

    inspector = Microscope.attach(state, {
      select,
      jump,
      morph: snapshotMorphOrigin,
      fit: fitNextRender,
      explainCall,
      termSeek
    });
    $("close-contraction").onclick = () => syncOpSelectionUI(true);
    bindUI();
    new ResizeObserver(() => {
      if (engine.scene.boxes?.length) engine.fitScene();
    }).observe(glCanvas);
    updatePlayBtn();
    if (window.__PYTORCH_VIS_BOOTSTRAP__) {
      state.autoLive = false;
      $("chk-live").checked = false;
      for (const id of ["chk-live", "btn-run", "snap-limit"]) $(id).disabled = true;
      $("code-editor").readOnly = true;
      $("diag-bar").textContent = "STATIC TRACE · playback and inspection";
    }
    connectWS();
    bootstrap();

    let lastTime = performance.now(),
      previousKey = "",
      previousTrace = null,
      previousScene = null;

    function frame(now) {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const ops = state.trace.ops || [];
      if (state.playing && state.viewMode === "stage" && ops.length > 0) {
        state.t += dt / (engine.scene.duration ?? 3.6) * state.speed * state.direction;
        if (state.t > 1 || state.t < 0) {
          const next = state.opIndex + state.direction;
          if (advanceOutput(state.contraction ?? ops[state.opIndex], state.direction)) {
            /* selected operation stays visible */ } else if (state.contraction) seek(state.direction > 0 ? 1 : 0);
          else if (!state.loop && (state.frozen || next < 0 || next >= ops.length)) seek(state.direction > 0 ? 1 :
            0);
          else {
            state.t = state.direction > 0 ? 0 : 1;
            if (!state.frozen) {
              state.selection = null;
              state.selections = {};
              updateClearPicksBtn();
              state.opIndex = (next + ops.length) % ops.length;
              syncOpSelectionUI(true);
            }
          }
        }
      }
      $("t-scrubber").value = String(Math.round(state.t * 1000));
      $("t-readout").textContent = state.t.toFixed(2);

      const index = state.viewMode === "overview" ? -1 : state.opIndex;
      const opts = options();
      const key = JSON.stringify([state.trace.revision, index, state.t, opts]);
      const reuse = previousKey === key && previousTrace === state.trace && !morphPrevPos && previousScene;
      const scene = reuse || window.PTVisLayout.buildOpScene(state.trace, index, state.t, opts);
      previousKey = key;
      previousTrace = state.trace;
      previousScene = morphPrevPos ? null : scene;

      if (state.playing && state.breakpoints.size && scene.frame && state.breakpoints.has(scene.frame.index) && state.lastHitBreakpoint !== scene.frame.index) {
        state.lastHitBreakpoint = scene.frame.index;
        state.playing = false;
        updatePlayBtn();
      } else if (!scene.frame || !state.breakpoints.has(scene.frame.index)) {
        state.lastHitBreakpoint = -1;
      }

      // Smoothly morph voxel positions when cycling 3D tensor factorings
      if (morphPrevPos) {
        const elapsed = Math.max(0, now - morphStartMs);
        const u = Math.min(1, elapsed / MORPH_DURATION_MS);
        if (u < 1) {
          const k = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
          const kept = new Set();
          for (const v of scene.instances) {
            if (v.ghost) {
              v.alpha *= k;
              continue;
            }
            const oldP = morphPrevPos.get(`${v.tensorId}:${v.flatIdx}`);
            if (outgoing && !oldP) v.alpha *= k;
            if (oldP) {
              kept.add(v.tensorId + ":" + v.flatIdx);
              v.pos[0] = oldP[0] + (v.pos[0] - oldP[0]) * k;
              v.pos[1] = oldP[1] + (v.pos[1] - oldP[1]) * k;
              v.pos[2] = oldP[2] + (v.pos[2] - oldP[2]) * k;
            }
          }
          if (outgoing)
            for (const v of outgoing) {
              if (!kept.has(v.tensorId + ":" + v.flatIdx)) {
                scene.instances.push({
                  ...v,
                  ghost: true,
                  alpha: v.alpha * (1 - k),
                  scale: v.scale.map(x => x * (1 - k * .28))
                });
              }
            }
          for (const b of scene.beams) b.alpha *= k;
        } else {
          outgoing = null;
          morphPrevPos = null;
        }
      }

      engine.setScene(scene);
      engine.render();
      put("stage-note", scene.statusNote);
      put("path-note", scene.pathNote);
      if (!reuse) showCalculation(scene);

      $("stat-voxels").textContent = `VOXELS: ${scene.instances.length}`;
      $("stat-fps").textContent = `${engine.fps} FPS`;
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  function onHoverVoxel(voxel) {
    const card = $("hover-card");
    if (!voxel) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    const coords = window.PTVisLayout.flatToCoords(voxel.flatIdx, voxel.shape);
    $("hover-title").textContent = `${voxel.tensorName}[${coords.join(", ")}]`;
    $("hover-val").textContent = Lineage.fmt(voxel.value);
    const snap = state.trace.tensors && state.trace.tensors[voxel.tensorId];
    const modeLbl = window.PTVisLayout.getFactorModeLabel(getFactorMode(voxel.tensorId));
    if (snap) {
      $("hover-meta").textContent =
        `shape=(${snap.shape.join(",")}) stride=(${snap.stride.join(",")}) ${snap.dtype} · [${modeLbl}]`;
    } else {
      $("hover-meta").textContent = `shape=(${voxel.shape.join(",")}) · [${modeLbl}]`;
    }
  }

  function bindUI() {
    const editor = $("code-editor");

    editor.addEventListener("input", () => {
      updateGutter();
      if (state.autoLive) {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => triggerRun(), 190);
      }
    });

    editor.addEventListener("scroll", () => {
      $("editor-gutter").scrollTop = editor.scrollTop;
    });

    editor.addEventListener("click", syncLineToOp);
    editor.addEventListener("keyup", (e) => {
      if (["ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) {
        syncLineToOp();
      }
    });

    editor.addEventListener("keydown", (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        const start = editor.selectionStart;
        const end = editor.selectionEnd;
        editor.value = editor.value.substring(0, start) + "    " + editor.value.substring(end);
        editor.selectionStart = editor.selectionEnd = start + 4;
        updateGutter();
        if (state.autoLive) {
          clearTimeout(debounceTimer);
          debounceTimer = setTimeout(() => triggerRun(), 190);
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        triggerRun();
      }
    });

    $("btn-run").addEventListener("click", () => triggerRun());
    $("chk-live").addEventListener("change", (e) => {
      state.autoLive = e.target.checked;
    });

    $("preset-select").addEventListener("change", (e) => {
      const p = state.presets.find((x) => x.id === e.target.value);
      if (p) {
        editor.value = p.code;
        state.frozen = false;
        state.frozenAnchor = null;
        updateFreezeBtn();
        updateGutter();
        state.opIndex = 0;
        state.lastOpCount = -1;
        state.openPreset = true;
        state.t = state.direction > 0 ? 0 : 1;
        if (p.trace) {
          state.requestedOp = p.start;
          $("view").value = "nested";
          state.viewMode = "stage";
          state.direction = 1;
          state.t = 0;
          $("reverse").classList.remove("active");
          $("btn-mode-stage").classList.add("active");
          $("btn-mode-overview").classList.remove("active");
          applyTrace(p.trace, true);
        } else triggerRun(true);
      }
    });

    $("btn-mode-stage").addEventListener("click", () => {
      state.viewMode = "stage";
      $("btn-mode-stage").classList.add("active");
      $("btn-mode-overview").classList.remove("active");
      fitNextRender();
    });

    $("btn-mode-overview").addEventListener("click", () => {
      state.viewMode = "overview";
      $("btn-mode-overview").classList.add("active");
      $("btn-mode-stage").classList.remove("active");
      fitNextRender();
    });

    $("btn-factor").addEventListener("click", cycleGlobalFactor);

    $("palette-select").addEventListener("change", (e) => {
      state.palette = e.target.value;
    });

    $("btn-ortho").addEventListener("click", () => {
      engine.ortho = !engine.ortho;
      engine.fitScene();
      $("btn-ortho").textContent = engine.ortho ? "ORTHO" : "PERSP";
      $("btn-ortho").classList.toggle("active", engine.ortho);
    });

    $("btn-iso").addEventListener("click", () => {
      engine.setIsoView();
      engine.fitScene();
    });
    $("btn-fit").addEventListener("click", () => engine.fitScene());

    $("btn-values").addEventListener("click", () => {
      engine.showValues = !engine.showValues;
      $("btn-values").classList.toggle("active", engine.showValues);
    });

    $("btn-crt").addEventListener("click", () => {
      document.body.classList.toggle("crt-on");
      $("btn-crt").classList.toggle("active", document.body.classList.contains("crt-on"));
    });

    if ($("btn-theme")) {
      $("btn-theme").addEventListener("click", () => {
        const isLight = document.body.classList.toggle("theme-light");
        $("btn-theme").textContent = isLight ? "LIGHT" : "DARK";
        $("btn-theme").classList.toggle("active", isLight);
      });
    }

    if ($("btn-focus-scalar")) {
      const syncFocusBtn = () => $("btn-focus-scalar").classList.toggle("active", $("scope").value === "selected");
      syncFocusBtn();
      $("btn-focus-scalar").addEventListener("click", () => {
        $("scope").value = $("scope").value === "selected" ? "all" : "selected";
        syncFocusBtn();
        snapshotMorphOrigin();
        fitNextRender();
      });
      $("scope").addEventListener("change", syncFocusBtn);
    }

    if ($("capture-mode")) {
      $("capture-mode").addEventListener("change", () => {
        if (state.autoLive) triggerRun(false);
      });
    }

    for (const id of ["view", "component", "budget", "scope"]) $(id).onchange = () => {
      snapshotMorphOrigin();
      fitNextRender();
    };
    $("sweep").onchange = () => {
      if ($("sweep").checked) {
        $("scope").value = "selected";
        if (!state.playing) togglePlay();
      }
    };
    $("restart").onclick = () => {
      state.t = state.direction > 0 ? 0 : 1;
      state.playing = true;
      updatePlayBtn();
    };
    $("reverse").onclick = () => {
      state.direction *= -1;
      $("reverse").classList.toggle("active", state.direction < 0);
    };
    $("btn-clear-picks").onclick = () => {
      state.selections = {};
      updateClearPicksBtn();
    };
    for (const [name, dir] of [
        ["prev", -1],
        ["next", 1]
      ]) {
      $("frame-" + name).onclick = () => seek(state.t + dir / 60);
      $("stage-" + name).onclick = () => {
        if (lastFrame?.count > 1) {
          termSeek((state.t >= .78 && dir < 0) ? lastFrame.count - 1 : lastFrame.index + dir);
          return;
        }
        const n = state.trace.ops[state.opIndex]?.ir?.stages.length ?? 1;
        seek((dir > 0 ? Math.floor(state.t * n + 1e-7) + 1 : Math.ceil(state.t * n - 1e-7) - 1) / n);
      };
      $("scalar-" + name).onclick = () => stepScalar(dir);
      $("term-" + name).onclick = () => termSeek((lastFrame?.index ?? 0) + dir);
    }
    // Transport controls
    $("btn-play").addEventListener("click", togglePlay);
    $("btn-prev").addEventListener("click", () => stepOp(-1));
    $("btn-next").addEventListener("click", () => stepOp(1));
    $("btn-loop").addEventListener("click", () => {
      state.loop = !state.loop;
      $("btn-loop").classList.toggle("active", state.loop);
    });
    $("btn-freeze").addEventListener("click", toggleFreeze);
    $("speed-select").addEventListener("change", (e) => {
      state.speed = parseFloat(e.target.value) || 1.0;
    });

    $("t-scrubber").addEventListener("input", (e) => {
      outgoing = null;
      morphPrevPos = null;
      state.playing = false;
      updatePlayBtn();
      state.t = parseInt(e.target.value, 10) / 1000;
      $("t-readout").textContent = state.t.toFixed(2);
    });

    window.addEventListener("keydown", (e) => {
      if (document.activeElement.matches("textarea,input,select") || (e.code === "Space" && document
          .activeElement.matches("button"))) return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "[") {
        stepOp(-1);
      } else if (e.key === "]") {
        stepOp(1);
      } else if (e.key === ",") {
        stepScalar(-1);
      } else if (e.key === ".") {
        stepScalar(1);
      } else if (e.key === "Escape") {
        state.selections = {};
        updateClearPicksBtn();
      } else if (e.key === "f" || e.key === "F") {
        engine.fitScene();
      } else if (e.key === "i" || e.key === "I") {
        engine.setIsoView();
      } else if (e.key === "l" || e.key === "L") {
        toggleFreeze();
      } else if (e.key === "m" || e.key === "M") {
        cycleGlobalFactor();
      }
    });

    // Inspector tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTab = btn.dataset.tab;
        if (["graph", "layout", "hardware", "coverage"].includes(state.activeTab)) inspector.refresh();
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".inspector-body").forEach(el => el.classList.toggle("hidden", el.id !==
          "tab-" + state.activeTab));
      });
    });
  }

  function togglePlay() {
    state.playing = !state.playing;
    if (state.playing && state.direction > 0 && state.t === 1) state.t = 0;
    if (state.playing && state.direction < 0 && state.t === 0) state.t = 1;
    updatePlayBtn();
  }

  function updatePlayBtn() {
    $("btn-play").textContent = state.playing ? "❚❚ PAUSE" : "▶ PLAY";
  }

  function normExpr(expr) {
    return (expr || "").trim().replace(/\s+/g, " ");
  }

  function captureFreezeAnchor(idx) {
    const ops = state.trace.ops || [];
    const op = ops[idx];
    if (!op) return null;
    const expr = normExpr(op.expr);
    let occurrence = 0;
    for (let i = 0; i < idx; i++) {
      if (ops[i].op_full === op.op_full && normExpr(ops[i].expr) === expr) {
        occurrence++;
      }
    }
    return {
      op_full: op.op_full,
      expr,
      line: op.line || null,
      occurrence,
      opIndex: idx,
    };
  }

  function resolveFrozenIndex(ops) {
    if (!ops.length) return 0;
    const a = state.frozenAnchor;
    if (!a) return Math.min(state.opIndex, ops.length - 1);

    // 1. Exact op_full + expr match (preserving occurrence index)
    if (a.expr) {
      const exactMatches = [];
      for (let i = 0; i < ops.length; i++) {
        if (ops[i].op_full === a.op_full && normExpr(ops[i].expr) === a.expr) {
          exactMatches.push(i);
        }
      }
      if (exactMatches.length) {
        return exactMatches[Math.min(a.occurrence, exactMatches.length - 1)];
      }
      // 2. Same source expression even if operator changed (e.g. + -> *)
      const exprMatches = [];
      for (let i = 0; i < ops.length; i++) {
        if (normExpr(ops[i].expr) === a.expr) {
          exprMatches.push(i);
        }
      }
      if (exprMatches.length) {
        return exprMatches[Math.min(a.occurrence, exprMatches.length - 1)];
      }
    }

    // 3. Same line number + op_full (e.g. edited RHS on the frozen line)
    if (a.line) {
      const lineIdx = ops.findIndex((o) => o.line === a.line && o.op_full === a.op_full);
      if (lineIdx >= 0) return lineIdx;
      const anyLineIdx = ops.findIndex((o) => o.line === a.line);
      if (anyLineIdx >= 0) return anyLineIdx;
    }

    // 4. Nearest same op_full
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < ops.length; i++) {
      if (ops[i].op_full === a.op_full) {
        const d = Math.abs(i - a.opIndex);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
    }
    if (bestIdx >= 0) return bestIdx;

    return Math.min(a.opIndex, ops.length - 1);
  }

  function updateFreezeBtn() {
    const btn = $("btn-freeze");
    if (!btn) return;
    btn.classList.toggle("btn-frozen", state.frozen);
    btn.textContent = state.frozen ? `❄ FROZEN #${state.opIndex}` : "❄ FREEZE";
  }

  function toggleFreeze() {
    state.frozen = !state.frozen;
    state.frozenAnchor = state.frozen ? captureFreezeAnchor(state.opIndex) : null;
    updateFreezeBtn();
    syncOpSelectionUI(false);
  }

  function explainCall(call, index) {
    const plan = call.plan;
    jump(call.end - 1, call.output, index);
    state.contraction = {
      op_name: "einsum",
      op_full: "torch.einsum",
      inputs: plan.inputs,
      outputs: [call.output],
      arguments: {},
      ir: {
        kind: "contract",
        level: "compositional",
        plan,
        aliases: [],
        stages: ["align", "multiply", "sum", "result"]
      }
    };
    $("view").value = "nested";
    $("scope").value = "selected";
    $("close-contraction").classList.remove("hidden");
    put("stat-op", "einsum  " + plan.equation);
    state.t = state.direction > 0 ? 0 : 1;
    state.playing = true;
    updatePlayBtn();
    fitNextRender();
  }

  function stepScalar(delta) {
    const ops = state.trace.ops || [];
    const op = ops[state.opIndex];
    const T = state.trace.tensors || {};
    const curId = (state.selection && (!op || op.outputs.includes(state.selection.id))) ?
      state.selection.id :
      (op?.outputs?.[0] ?? Object.keys(T)[0]);
    const t = T[curId];
    if (!t || !t.numel) return;
    const curI = state.selection?.id === curId ? state.selection.i : 0;
    const nextI = (curI + delta + t.numel) % t.numel;
    select(curId, nextI, false);
  }

  function stepOp(delta) {
    const ops = state.trace.ops || [];
    if (!ops.length) return;
    state.selection = null;
    state.selections = {};
    updateClearPicksBtn();
    state.opIndex = (state.opIndex + delta + ops.length) % ops.length;
    if (state.frozen) {
      state.frozenAnchor = captureFreezeAnchor(state.opIndex);
    }
    state.t = state.direction > 0 ? 0 : 1;
    state.playing = true;
    updatePlayBtn();
    syncOpSelectionUI(true);
  }

  function fitNextRender() {
    setTimeout(() => {
      const scene = window.PTVisLayout.buildOpScene(
        state.trace,
        state.viewMode === "overview" ? -1 : state.opIndex,
        state.t,
        options()
      );
      engine.setScene(scene);
      engine.fitScene();
    }, 20);
  }

  function connectWS() {
    if (window.__PYTORCH_VIS_BOOTSTRAP__) {
      $("ws-led").textContent = "● STATIC";
      return;
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws`;
    const ws = new WebSocket(url);
    state.ws = ws;

    ws.onopen = () => {
      state.wsConnected = true;
      $("ws-led").textContent = "● LIVE";
      $("ws-led").className = "led led-ok";
    };

    ws.onclose = () => {
      state.wsConnected = false;
      $("ws-led").textContent = "● RETRY";
      $("ws-led").className = "led led-busy";
      setTimeout(connectWS, 1500);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "run_result") {
        if (msg.seq >= state.runSeq) {
          applyRunResult(msg.result, true);
        }
      } else if (msg.type === "pushed_trace") {
        applyTrace(msg.trace, true);
      }
    };
  }

  async function bootstrap() {
    if (window.__PYTORCH_VIS_BOOTSTRAP__) {
      const data = window.__PYTORCH_VIS_BOOTSTRAP__;
      populatePresets(data.presets || []);
      if (data.mode === "gallery") {
        $("preset-select").value = data.initial;
        $("preset-select").dispatchEvent(new Event("change"));
        return;
      }
      $("code-editor").value = data.code || "";
      updateGutter();
      if (data.trace) applyTrace(data.trace, true);
      return;
    }

    const resp = await fetch("/api/bootstrap");
    const data = await resp.json();
    populatePresets(data.presets || []);
    $("code-editor").value = data.code || "";
    updateGutter();
    if (data.trace) {
      applyTrace(data.trace, true);
    } else if (data.result) {
      applyRunResult(data.result, true);
    }
  }

  function populatePresets(presets) {
    state.presets = presets;
    const sel = $("preset-select");
    sel.innerHTML = "";
    if (!presets.length) {
      const opt = document.createElement("option");
      opt.textContent = "TRACE SNAPSHOT";
      sel.appendChild(opt);
      sel.disabled = true;
      return;
    }
    for (const p of presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.title;
      sel.appendChild(opt);
    }
  }

  function triggerRun(fitAfter = false) {
    if (window.__PYTORCH_VIS_BOOTSTRAP__) return;
    const code = $("code-editor").value;
    const max_elements = +$("snap-limit").value;
    const capture_mode = $("capture-mode") ? $("capture-mode").value : "full";
    state.runSeq++;
    const seq = state.runSeq;
    $("ws-led").textContent = "● EVAL";
    $("ws-led").className = "led led-busy";

    if (state.ws && state.wsConnected && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({
        type: "run",
        code,
        seed: 42,
        seq,
        max_elements,
        capture_mode
      }));
      if (fitAfter) fitNextRender();
      return;
    }

    fetch("/api/run", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          code,
          seed: 42,
          max_elements,
          capture_mode
        }),
      })
      .then((r) => r.json())
      .then((res) => {
        applyRunResult(res, fitAfter);
      });
  }

  function applyRunResult(res, fitAfter = false) {
    $("run-timing").textContent = `${(res.duration_ms ?? 0).toFixed(1)} ms`;
    $("ws-led").textContent = state.wsConnected ? "● LIVE" : "● HTTP";
    $("ws-led").className = "led led-ok";

    const diag = $("diag-bar");
    if (!res.ok) {
      const err = res.error || {};
      state.errorLine = err.line || null;
      diag.className = "diag-bar diag-err";
      diag.textContent = `ERR${err.line ? ` LN ${err.line}` : ""}: ${err.type || "Error"} — ${err.message || ""}`;
      updateGutter();
      return;
    }

    state.errorLine = null;
    diag.className = "diag-bar diag-ok";
    const outTxt = (res.stdout || "").trim().replace(/\s+/g, " ");
    const tc = res.trace ? Object.keys(res.trace.tensors || {}).length : 0;
    const oc = res.trace ? (res.trace.ops || []).length : 0;
    diag.textContent = outTxt ?
      `OK (${tc} TENSORS, ${oc} OPS) // STDOUT: ${outTxt}` :
      `OK // ${tc} TENSORS · ${oc} OPS TRACED`;

    if (res.trace.stats?.skipped) diag.textContent += " · " + res.trace.stats.skipped + " skipped";
    applyTrace(res.trace, fitAfter || state.lastOpCount === -1);
  }

  function applyTrace(trace, fitAfter = false) {
    state.contraction = null;
    state.depth = 1024;
    lastBoundary = state.opIndex;
    outgoing = null;
    state.trace = trace || {
      tensors: {},
      ops: [],
      variables: [],
      modules: []
    };
    const ops = state.trace.ops || [];
    if (state.frozen) {
      state.opIndex = resolveFrozenIndex(ops);
      state.frozenAnchor = captureFreezeAnchor(state.opIndex);
    } else {
      if (state.opIndex >= ops.length) {
        state.opIndex = Math.max(0, ops.length - 1);
      }
      // If user just added a new op while typing, jump to show the newest op animating!
      if (state.lastOpCount >= 0 && ops.length > state.lastOpCount) {
        state.opIndex = ops.length - 1;
        state.t = state.direction > 0 ? 0 : 1;
        state.playing = true;
        updatePlayBtn();
      }
    }
    if (state.lastOpCount < 0 && !state.frozen) {
      const first = ops.findIndex(o => ["point", "contract", "window"].includes(o.ir?.kind));
      if (first >= 0) state.opIndex = first;
      if (state.requestedOp != null) state.opIndex = state.requestedOp;
      state.requestedOp = null;
      if (window.__PYTORCH_VIS_BOOTSTRAP__?.mode === "gallery") {
        state.frozen = true;
        state.frozenAnchor = captureFreezeAnchor(state.opIndex);
      }
      if (state.openPreset) {
        state.playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        state.openPreset = false;
        updatePlayBtn();
        if (!state.playing) state.t = .52;
      }
    }
    state.lastOpCount = ops.length;
    state.selection = null;
    state.selections = {};
    updateClearPicksBtn();
    state.explanation = null;
    state.configs = {};
    state.tensorFactorOverrides = {};
    morphPrevPos = null;
    inspector.reset();

    renderOpTape();
    renderInspectorVars();
    renderInspectorModules();
    syncOpSelectionUI(false);
    updateGutter();
    if (fitAfter) fitNextRender();
  }

  function renderOpTape() {
    const tape = $("op-tape");
    tape.innerHTML = "";
    const ops = state.trace.ops || [];
    ops.forEach((op, idx) => {
      const pill = document.createElement("div");
      pill.className =
        `op-pill${idx === state.opIndex ? " active" : ""}${idx === state.opIndex && state.frozen ? " frozen" : ""}`;
      pill.tabIndex = 0;
      pill.setAttribute("role", "button");
      pill.onkeydown = e => {
        if (e.key === "Enter") pill.click();
      };
      pill.dataset.idx = String(idx);

      const top = document.createElement("div");
      top.className = "op-pill-top";
      const nameSpan = document.createElement("span");
      nameSpan.className = `cat-${op.category}`;
      nameSpan.textContent = `${String(idx).padStart(2, "0")} ${op.op_name}`;
      const lnSpan = document.createElement("span");
      lnSpan.style.color = "#7b8ba8";
      lnSpan.textContent = op.line ? `L${op.line}` : (op.phase === "backward" ? "BWD" : "");
      top.appendChild(nameSpan);
      top.appendChild(lnSpan);

      const sub = document.createElement("div");
      sub.className = "op-pill-sub";
      const outId = (op.outputs && op.outputs[0]) || "";
      const outSnap = state.trace.tensors && state.trace.tensors[outId];
      const btag = op.attrs && op.attrs.broadcast && op.attrs.broadcast.has_broadcast ? "BCAST " : "";
      sub.textContent = outSnap ? `${btag}[${outSnap.shape.join("×")}]` : op.category;

      pill.appendChild(top);
      pill.appendChild(sub);
      pill.addEventListener("click", () => {
        state.viewMode = "stage";
        $("btn-mode-stage").classList.add("active");
        $("btn-mode-overview").classList.remove("active");
        state.opIndex = idx;
        state.selection = null;
        state.selections = {};
        updateClearPicksBtn();
        if (state.frozen) {
          state.frozenAnchor = captureFreezeAnchor(idx);
        }
        state.t = state.direction > 0 ? 0 : 1;
        state.playing = true;
        updatePlayBtn();
        syncOpSelectionUI(true);
      });
      tape.appendChild(pill);
    });
  }

  function syncOpSelectionUI(fitCamera) {
    const ops = state.trace.ops || [];
    const op = ops[state.opIndex];
    transition(state.opIndex);
    lastBoundary = state.opIndex;
    state.contraction = null;
    $("close-contraction").classList.add("hidden");

    document.querySelectorAll(".op-pill").forEach((el, i) => {
      el.classList.toggle("active", i === state.opIndex);
      el.classList.toggle("frozen", state.frozen && i === state.opIndex);
    });
    const activePill = $("op-tape").children[state.opIndex];
    if (activePill) {
      activePill.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
        inline: "nearest"
      });
    }

    updateFreezeBtn();

    if (op) {
      const bcast = op.attrs && op.attrs.broadcast && op.attrs.broadcast.has_broadcast ? " [BCAST]" : "";
      const ftag = state.frozen ? " [FROZEN]" : "";
      $("stat-op").textContent = `OP #${state.opIndex}: ${op.op_full}${bcast}${ftag}`;
      $("line-indicator").textContent = op.line ? `LN ${op.line}${state.frozen ? " ❄" : ""}` : "LN --";
    } else {
      $("stat-op").textContent = "OP: OVERVIEW";
      $("line-indicator").textContent = "LN --";
    }

    if (!state.selection || (op && ![...op.outputs, ...op.inputs].includes(state.selection.id))) {
      const id = op?.outputs[0] ?? op?.inputs[0] ?? Object.keys(state.trace.tensors)[0];
      state.selection = id ? {
        id,
        i: 0
      } : null;
    }
    if (state.highlightIndex && !op?.ir?.plan) state.highlightIndex = null;
    inspector.refresh();
    renderInspectorOp();
    updateGutter();
    if (fitCamera) fitNextRender();
  }

  function syncLineToOp() {
    const editor = $("code-editor");
    const pos = editor.selectionStart || 0;
    const lineNo = editor.value.substring(0, pos).split("\n").length;
    if (state.frozen) {
      const ops = state.trace.ops || [];
      const cur = ops[state.opIndex];
      $("line-indicator").textContent = `LN ${lineNo} (❄ L${cur && cur.line ? cur.line : "--"})`;
      return;
    }
    $("line-indicator").textContent = `LN ${lineNo}`;

    const ops = state.trace.ops || [];
    const matchIdx = ops.findIndex((o) => o.line === lineNo);
    if (matchIdx >= 0 && matchIdx !== state.opIndex) {
      state.opIndex = matchIdx;
      state.t = state.direction > 0 ? 0 : 1;
      state.playing = true;
      updatePlayBtn();
      syncOpSelectionUI(true);
    }
  }

  function updateGutter() {
    const lines = $("code-editor").value.split("\n");
    const gutter = $("editor-gutter");
    const ops = state.trace.ops || [];
    const opLines = new Set(ops.map((o) => o.line).filter(Boolean));
    const activeOp = ops[state.opIndex];
    const activeLine = activeOp ? activeOp.line : null;

    let html = "";
    for (let i = 1; i <= lines.length; i++) {
      let cls = "gutter-line";
      if (state.errorLine === i) cls += " err-line";
      else if (activeLine === i) cls += state.frozen ? " frozen-op" : " active-op";
      else if (opLines.has(i)) cls += " has-op";
      html += `<div class="${cls}">${i}</div>`;
    }
    gutter.innerHTML = html;
  }

  function renderInspectorVars() {
    const root = $("tab-vars");
    root.innerHTML = "";
    const vars = state.trace.variables || [];
    const tensors = state.trace.tensors || {};

    const items = vars.length ?
      vars :
      Object.values(tensors).map((t) => ({
        name: t.name || t.id,
        kind: "tensor",
        tensor_id: t.id,
        shape: t.shape,
        dtype: t.dtype,
        stride: t.stride,
        requires_grad: t.requires_grad,
        grad_id: t.grad_id,
      }));

    if (!items.length) {
      root.innerHTML = '<div class="insp-card"><div class="insp-meta">No tensors captured yet.</div></div>';
      return;
    }

    for (const v of items) {
      if (v.kind === "module") {
        const card = document.createElement("div");
        card.className = "insp-card";
        card.innerHTML = `
          <div class="insp-card-hdr">
            <span class="insp-name">${escapeHtml(v.name)}</span>
            <span class="insp-shape">nn.${escapeHtml(v.module_type)}</span>
          </div>
          <div class="insp-meta">parameters: ${v.param_count}</div>
        `;
        root.appendChild(card);
        continue;
      }

      const snap = tensors[v.tensor_id];
      if (!snap) continue;
      const card = document.createElement("div");
      card.className = "insp-card";
      const stats = snap.stats || {};
      const gradBadge = v.grad_id ? ` · <span style="color:#ff4d8d">HAS .GRAD</span>` : "";
      const sampledBadge = snap.sampled ?
        ` · <span style="color:#ffb000">LOD ${snap.display_shape.join("×")}</span>` : "";
      const curMode = getFactorMode(snap.id);
      const modeLbl = window.PTVisLayout.getFactorModeLabel(curMode);
      const isCustom = Boolean(state.tensorFactorOverrides[snap.id]);
      card.innerHTML = `
        <div class="insp-card-hdr">
          <span class="insp-name">${escapeHtml(v.name)}</span>
          <div class="insp-hdr-right">
            <button class="factor-pill-btn${isCustom ? " custom" : ""}" title="Cycle 3D factoring for ${escapeHtml(v.name)}">↻ ${modeLbl}</button>
            <span class="insp-shape">[${snap.shape.join("×")}]</span>
          </div>
        </div>
        <div class="insp-meta">
          dtype: ${snap.dtype} · stride: (${snap.stride.join(",")}) · dev: ${snap.device}${gradBadge}${sampledBadge}
        </div>
        <div class="insp-stats">
          min: ${Lineage.fmt(stats.min)} · max: ${Lineage.fmt(stats.max)} · mean: ${Lineage.fmt(stats.mean)} · ‖x‖: ${Lineage.fmt(stats.norm)}
        </div>
      `;
      card.onclick = () => select(snap.id, 0, true);
      card.querySelector(".factor-pill-btn").addEventListener("click", (ev) => {
        ev.stopPropagation();
        cycleTensorFactor(snap.id);
      });
      root.appendChild(card);
    }
  }

  function renderInspectorOp() {
    const root = $("tab-op");
    const ops = state.trace.ops || [];
    const op = ops[state.opIndex];
    if (!op) {
      root.innerHTML =
        '<div class="insp-card"><div class="insp-meta">Select an operation on the timeline.</div></div>';
      return;
    }

    const tensors = state.trace.tensors || {};
    const inList = (op.inputs || []).map((id) => {
      const s = tensors[id];
      return s ? `${s.name || id} [${s.shape.join("×")}]` : id;
    });
    const outList = (op.outputs || []).map((id) => {
      const s = tensors[id];
      return s ? `${s.name || id} [${s.shape.join("×")}]` : id;
    });

    let extraHtml = "";
    const bcast = op.attrs && op.attrs.broadcast;
    if (bcast && bcast.operands) {
      const target = bcast.target_shape || [];
      const rank = target.length;
      const idxNames = target.map((_, k) => "ijklmnop"[k] || `d${k}`);
      const padLines = bcast.operands.map((o) => {
        const lead = Math.max(0, rank - o.input_shape.length);
        const aligned = [...Array(lead).fill("1*"), ...o.input_shape.map((d, k) => (d === 1 && target[lead + k] > 1) ? "1*" : String(d))];
        const coords = o.input_shape.map((d, k) => d === 1 ? "0" : idxNames[lead + k]);
        const name = tensors[o.tensor_id]?.name || o.tensor_id;
        return `${name}: (${aligned.join(", ")}) → ${name}[${coords.join(",")}] ${o.broadcast_dims.length ? "(0-stride virtual)" : "(exact)"}`;
      });
      extraHtml += `<div class="bcast-box"><b>BROADCAST ALIGNMENT → Y[${idxNames.join(",")}]:</b><br>target: (${target.join(", ")})<br>${padLines.map(escapeHtml).join("<br>")}<br><i>No physical replication allocated (zero-stride view semantics).</i></div>`;
    }

    const smap = op.attrs && op.attrs.shape_map;
    if (smap) {
      extraHtml +=
        `<div class="bcast-box"><b>SHAPE / VIEW:</b><br>[${(smap.in_shape || []).join("×")}] stride (${(smap.in_stride || []).join(",")}) → [${(smap.out_shape || []).join("×")}] stride (${(smap.out_stride || []).join(",")})<br>zero-copy view: ${smap.is_view}</div>`;
    }

    root.innerHTML = `
      <div class="insp-card">
        <div class="insp-card-hdr">
          <span class="insp-name">${escapeHtml(op.op_full)}</span>
          <span class="insp-shape">${op.duration_us} µs</span>
        </div>
        <div class="insp-meta">
          category: <b>${op.category}</b> · phase: ${op.phase}<br>
          ${op.module_path ? `module: ${escapeHtml(op.module_path)} (${escapeHtml(op.module_type)})<br>` : ""}
          ${op.expr ? `line ${op.line}: <code>${escapeHtml(op.expr)}</code>` : ""}
        </div>
        <div class="insp-stats">
          <b>IN:</b> ${escapeHtml(inList.join(", ") || "none")}<br>
          <b>OUT:</b> ${escapeHtml(outList.join(", ") || "none")}
        </div>
        ${extraHtml}
        <div class="detail">${escapeHtml(op.ir?.level)} · ${escapeHtml(op.ir?.note??"")}</div>
        <div class="detail">${escapeHtml(op.ir?.stages?.join(" → "))}</div>
        <div class="detail">${escapeHtml(JSON.stringify(op.arguments,null,1))}</div>
        <div class="notice">Host dispatch timing during tracing</div>
      </div>
    `;
  }

  function renderInspectorModules() {
    const root = $("tab-modules");
    const mods = state.trace.modules || [];
    if (!mods.length && !state.trace.calls?.length) {
      root.innerHTML =
        '<div class="insp-card"><div class="insp-meta">No nn.Module layers traced. Define a nn.Module or run preset 05 MLP + GRAD.</div></div>';
      return;
    }
    root.innerHTML = mods
      .map((m) => {
        const pTxt = (m.params || [])
          .map((p) => `${escapeHtml(p.name)}: [${p.shape.join("×")}]`)
          .join("<br>");
        return `
          <div class="insp-card">
            <div class="insp-card-hdr">
              <span class="insp-name">${escapeHtml(m.path)}</span>
              <span class="insp-shape">${escapeHtml(m.type)}</span>
            </div>
            <div class="insp-meta">${pTxt || "no direct parameters"}</div>
          </div>
        `;
      })
      .join("");
    [...root.children].forEach((box, i) => {
      box.style.marginLeft = 10 * (mods[i].path.split(".").length - 1) + "px";
      for (const o of state.trace.ops.filter(o => o.module_path === mods[i].path)) {
        const b = document.createElement("button");
        b.className = "retro-btn";
        b.textContent = "#" + o.id + " " + o.op_name;
        b.onclick = () => jump(o.id);
        box.append(b);
      }
    });
    for (const call of state.trace.calls ?? []) {
      if (call.end <= call.start) continue;
      const b = document.createElement("button");
      b.className = "retro-btn";
      b.textContent = call.name + "  #" + call.start + " – " + (call.end - 1);
      b.onclick = () => jump(call.end - 1);
      root.append(b);
    }
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  window.addEventListener("DOMContentLoaded", init);
})();