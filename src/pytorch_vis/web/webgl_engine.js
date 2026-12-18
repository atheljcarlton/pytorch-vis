/**
 * Blazing-fast WebGL2 Instanced Voxel Engine + 90s Pixel-Art 2D HUD Overlay.
 * Zero external JS dependencies — pure GLSL 300 es + instanced cubes + line beams.
 */
(function (global) {
  "use strict";

  const VOXEL_VERT = `#version 300 es
    precision highp float;

    layout(location = 0) in vec3 aPos;
    layout(location = 1) in vec3 aNormal;

    // Per-instance attributes
    layout(location = 2) in vec3 iOffset;
    layout(location = 3) in vec3 iScale;
    layout(location = 4) in vec3 iColor;
    layout(location = 5) in float iAlpha;
    layout(location = 6) in float iHighlight;

    uniform mat4 uViewProj;

    out vec3 vNormal;
    out vec3 vLocal;
    out vec3 vColor;
    out float vAlpha;
    out float vHighlight;

    void main() {
      vec3 worldPos = aPos * iScale + iOffset;
      gl_Position = uViewProj * vec4(worldPos, 1.0);
      vNormal = aNormal;
      vLocal = aPos;
      vColor = iColor;
      vAlpha = iAlpha;
      vHighlight = iHighlight;
    }
  `;

  const VOXEL_FRAG = `#version 300 es
    precision highp float;

    in vec3 vNormal;
    in vec3 vLocal;
    in vec3 vColor;
    in float vAlpha;
    in float vHighlight;

    out vec4 outColor;

    void main() {
      // Crisp 90s retro directional lighting
      vec3 n = normalize(vNormal);
      vec3 lightDir = normalize(vec3(0.45, 0.85, 0.65));
      vec3 rimDir = normalize(vec3(-0.6, 0.2, -0.7));

      float diff = max(dot(n, lightDir), 0.0);
      float rim = max(dot(n, rimDir), 0.0) * 0.22;
      float shade = 0.52 + 0.48 * diff + rim;

      // Pixel-art bevel border on cube edges
      vec3 ap = abs(vLocal);
      float edgeDist = min(
        min(max(0.5 - ap.x, 0.5 - ap.y), max(0.5 - ap.y, 0.5 - ap.z)),
        max(0.5 - ap.x, 0.5 - ap.z)
      );
      float bevel = smoothstep(0.0, 0.055, edgeDist);
      float edgeBoost = (1.0 - bevel) * 0.35;

      vec3 col = vColor * shade;
      // Bright pixel-art highlight rim + active op glow
      col = mix(col * 0.85, col + vec3(0.36), edgeBoost);
      col += vHighlight*(1.0-smoothstep(0.04,0.075,edgeDist))*vec3(0.85,0.86,0.42);
      col = mix(col, vec3(0.95, 0.98, 1.0), vHighlight * 0.30);

      outColor = vec4(col, vAlpha);
    }
  `;

  const LINE_VERT = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    layout(location = 1) in vec4 aColor;
    uniform mat4 uViewProj;
    out vec4 vColor;
    void main() {
      gl_Position = uViewProj * vec4(aPos, 1.0);
      vColor = aColor;
    }
  `;

  const LINE_FRAG = `#version 300 es
    precision highp float;
    in vec4 vColor;
    out vec4 outColor;
    void main() {
      outColor = vColor;
    }
  `;

  // Unit cube [-0.46, 0.46]^3 for crisp pixel separation
  const S = 0.48;
  const CUBE_VERTS = new Float32Array([
    // +X
    S,-S,-S,  1,0,0,   S, S,-S,  1,0,0,   S, S, S,  1,0,0,
    S,-S,-S,  1,0,0,   S, S, S,  1,0,0,   S,-S, S,  1,0,0,
    // -X
   -S,-S, S, -1,0,0,  -S, S, S, -1,0,0,  -S, S,-S, -1,0,0,
   -S,-S, S, -1,0,0,  -S, S,-S, -1,0,0,  -S,-S,-S, -1,0,0,
    // +Y
   -S, S,-S,  0,1,0,  -S, S, S,  0,1,0,   S, S, S,  0,1,0,
   -S, S,-S,  0,1,0,   S, S, S,  0,1,0,   S, S,-S,  0,1,0,
    // -Y
   -S,-S, S,  0,-1,0, -S,-S,-S,  0,-1,0,  S,-S,-S,  0,-1,0,
   -S,-S, S,  0,-1,0,  S,-S,-S,  0,-1,0,  S,-S, S,  0,-1,0,
    // +Z
   -S,-S, S,  0,0,1,   S,-S, S,  0,0,1,   S, S, S,  0,0,1,
   -S,-S, S,  0,0,1,   S, S, S,  0,0,1,  -S, S, S,  0,0,1,
    // -Z
    S,-S,-S,  0,0,-1, -S,-S,-S,  0,0,-1, -S, S,-S,  0,0,-1,
    S,-S,-S,  0,0,-1, -S, S,-S,  0,0,-1,  S, S,-S,  0,0,-1,
  ]);

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  function linkProgram(gl, vsSrc, fsSrc) {
    const prog = gl.createProgram();
    gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog));
    }
    return prog;
  }

  // Minimal column-major mat4 math
  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }

  function mat4Ortho(left, right, bottom, top, near, far) {
    const out = new Float32Array(16);
    const lr = 1 / (left - right);
    const bt = 1 / (bottom - top);
    const nf = 1 / (near - far);
    out[0] = -2 * lr;
    out[5] = -2 * bt;
    out[10] = 2 * nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = (far + near) * nf;
    out[15] = 1;
    return out;
  }

  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len; xy /= len; xz /= len;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    const out = new Float32Array(16);
    out[0] = xx; out[4] = xy; out[8] = xz;
    out[1] = yx; out[5] = yy; out[9] = yz;
    out[2] = zx; out[6] = zy; out[10] = zz;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  }

  function projectPoint(pos, vp, w, h) {
    const x = pos[0], y = pos[1], z = pos[2];
    const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
    const cz = vp[2] * x + vp[6] * y + vp[10] * z + vp[14];
    const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    if (cw <= 0.001) return null;
    const ndcX = cx / cw;
    const ndcY = cy / cw;
    const ndcZ = cz / cw;
    if (ndcZ < -1 || ndcZ > 1) return null;
    return {
      x: (ndcX * 0.5 + 0.5) * w,
      y: (1 - (ndcY * 0.5 + 0.5)) * h,
      depth: ndcZ,
      w: cw,
    };
  }

  class VoxelEngine {
    constructor(glCanvas, hudCanvas, onHoverVoxel, onClickVoxel) {
      this.canvas = glCanvas;
      this.hud = hudCanvas;
      this.hudCtx = hudCanvas.getContext("2d");
      this.onHoverVoxel = onHoverVoxel || (() => {});
      this.onClickVoxel = onClickVoxel || (() => {});

      const gl = glCanvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
      if (!gl) {
        throw new Error("WebGL2 is required for pytorch-vis 3D engine.");
      }
      this.gl = gl;

      this.voxelProg = linkProgram(gl, VOXEL_VERT, VOXEL_FRAG);
      this.lineProg = linkProgram(gl, LINE_VERT, LINE_FRAG);

      this._initBuffers();
      this._initCamera();
      this._bindControls();

      this.scene = { instances: [], boxes: [], beams: [] };
      this.showLabels = true;
      this.showValues = true;
      this.showGrid = true;
      this.ortho = false;
      this.hoveredIdx = -1;
      this.mousePos = { x: -999, y: -999 };
      this.lastViewProj = new Float32Array(16);
      this.lastEye = [0, 0, 15];
      this.fps = 60;
      this._frameCount = 0;
      this._lastFpsTime = performance.now();
    }

    _initBuffers() {
      const gl = this.gl;

      // Voxel VAO
      this.voxelVao = gl.createVertexArray();
      gl.bindVertexArray(this.voxelVao);

      this.cubeBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cubeBuf);
      gl.bufferData(gl.ARRAY_BUFFER, CUBE_VERTS, gl.STATIC_DRAW);

      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

      // Instance buffer: 11 floats per voxel (offset3, scale3, color3, alpha1, highlight1)
      this.instanceFloatStride = 11;
      this.instanceCapacity = 2048;
      this.instanceArray = new Float32Array(this.instanceCapacity * this.instanceFloatStride);
      this.instanceBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.instanceArray.byteLength, gl.DYNAMIC_DRAW);

      const byteStride = this.instanceFloatStride * 4;
      // iOffset (loc 2)
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, byteStride, 0);
      gl.vertexAttribDivisor(2, 1);
      // iScale (loc 3)
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 3, gl.FLOAT, false, byteStride, 12);
      gl.vertexAttribDivisor(3, 1);
      // iColor (loc 4)
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 3, gl.FLOAT, false, byteStride, 24);
      gl.vertexAttribDivisor(4, 1);
      // iAlpha (loc 5)
      gl.enableVertexAttribArray(5);
      gl.vertexAttribPointer(5, 1, gl.FLOAT, false, byteStride, 36);
      gl.vertexAttribDivisor(5, 1);
      // iHighlight (loc 6)
      gl.enableVertexAttribArray(6);
      gl.vertexAttribPointer(6, 1, gl.FLOAT, false, byteStride, 40);
      gl.vertexAttribDivisor(6, 1);

      // Line VAO (7 floats per vertex: xyz + rgba)
      this.lineVao = gl.createVertexArray();
      gl.bindVertexArray(this.lineVao);
      this.lineBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      this.lineCapacity = 8192;
      this.lineArray = new Float32Array(this.lineCapacity * 7);
      gl.bufferData(gl.ARRAY_BUFFER, this.lineArray.byteLength, gl.DYNAMIC_DRAW);

      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

      gl.bindVertexArray(null);
    }

    _initCamera() {
      this.cam = {
        yaw: 0.25,
        pitch: 0.28,
        dist: 17.5,
        target: [0, 0, 0],
        targetGoal: [0, 0, 0],
        distGoal: 17.5,
        yawGoal: 0.25,
        pitchGoal: 0.28,
      };
    }

    setIsoView() {
      this.cam.yawGoal = Math.PI * 0.25;
      this.cam.pitchGoal = 0.615;
    }

    setFrontView() {
      this.cam.yawGoal = 0.0;
      this.cam.pitchGoal = 0.05;
    }

    fitScene() {
      const boxes = this.scene.boxes || [];
      const insts = this.scene.instances || [];
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

      if (boxes.length) {
        for (const b of boxes) {
          minX = Math.min(minX, b.min[0]); minY = Math.min(minY, b.min[1]); minZ = Math.min(minZ, b.min[2]);
          maxX = Math.max(maxX, b.max[0]); maxY = Math.max(maxY, b.max[1]); maxZ = Math.max(maxZ, b.max[2]);
        }
      } else if (insts.length) {
        for (const v of insts) {
          minX = Math.min(minX, v.pos[0] - 0.6); minY = Math.min(minY, v.pos[1] - 0.6); minZ = Math.min(minZ, v.pos[2] - 0.6);
          maxX = Math.max(maxX, v.pos[0] + 0.6); maxY = Math.max(maxY, v.pos[1] + 0.6); maxZ = Math.max(maxZ, v.pos[2] + 0.6);
        }
      } else {
        this.cam.targetGoal = [0, 0, 0];
        this.cam.distGoal = 14;
        return;
      }

      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      const cz = (minZ + maxZ) * 0.5;
      // Solve the projected bounds of each cuboid in the current camera basis.
      // The depth of a corner changes its projected size in perspective mode.
      const w=Math.max(1,this.canvas.clientWidth),h=Math.max(1,this.canvas.clientHeight);
      const yaw=this.cam.yawGoal,pitch=this.cam.pitchGoal;
      const sy=Math.sin(yaw),cyaw=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
      const f = h / (this.ortho ? .9 : 2*Math.tan(Math.PI/8));
      let dist=5.5;
      for(const box of boxes.length?boxes:[{min:[minX,minY,minZ],max:[maxX,maxY,maxZ]}]){
        for(const px of [box.min[0],box.max[0]])for(const py of [box.min[1],box.max[1]])
          for(const pz of [box.min[2],box.max[2]]){
            const x=px-cx,y=py-cy-.45,z=pz-cz;
            const dx=x*cyaw-z*sy,depth=x*sy+z*cyaw,dy=y*cp-depth*sp;
            const near=this.ortho?0:depth*cp+y*sp;
            const halfH=Math.max(h*.21,h*.5-(dy>0?75:42));
            dist=Math.max(dist,near+f*Math.max(Math.abs(dx)/(.43*w),Math.abs(dy)/halfH));
          }
      }
      this.cam.targetGoal=[cx,cy+.45,cz];
      this.cam.distGoal=dist;
    }

    _bindControls() {
      let dragging = false;
      let panMode = false;
      let lx = 0, ly = 0;
      let downX = 0, downY = 0, downBtn = -1;

      this.hud.addEventListener("contextmenu", (e) => e.preventDefault());
      this.hud.addEventListener("mousedown", (e) => {
        dragging = true;
        panMode = e.button === 2 || e.shiftKey;
        lx = e.clientX;
        ly = e.clientY;
        downX = e.clientX;
        downY = e.clientY;
        downBtn = e.button;
      });

      window.addEventListener("mouseup", (e) => {
        if (dragging && downBtn === 0 && !panMode && Math.hypot(e.clientX - downX, e.clientY - downY) < 4) {
          this._updateHover();
          const insts = this.scene.instances || [];
          if (this.hoveredIdx >= 0 && this.hoveredIdx < insts.length) {
            this.onClickVoxel(insts[this.hoveredIdx]);
          }
        }
        dragging = false;
        downBtn = -1;
      });

      window.addEventListener("mousemove", (e) => {
        const rect = this.hud.getBoundingClientRect();
        this.mousePos.x = e.clientX - rect.left;
        this.mousePos.y = e.clientY - rect.top;

        if (!dragging) return;
        const dx = e.clientX - lx;
        const dy = e.clientY - ly;
        lx = e.clientX;
        ly = e.clientY;

        if (panMode) {
          const scale = this.cam.dist * 0.0018;
          const cy = Math.cos(this.cam.yaw), sy = Math.sin(this.cam.yaw);
          // Right vector in XZ plane: (cy, 0, -sy)
          this.cam.targetGoal[0] -= dx * scale * cy;
          this.cam.targetGoal[2] += dx * scale * sy;
          this.cam.targetGoal[1] += dy * scale;
        } else {
          this.cam.yawGoal -= dx * 0.007;
          this.cam.pitchGoal = Math.max(-1.45, Math.min(1.45, this.cam.pitchGoal + dy * 0.007));
        }
      });

      this.hud.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          const factor = e.deltaY > 0 ? 1.12 : 0.89;
          this.cam.distGoal = Math.max(2.5, Math.min(50000, this.cam.distGoal * factor));
        },
        { passive: false }
      );
    }

    setScene(scene) {
      this.scene = scene || { instances: [], boxes: [], beams: [] };
    }

    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = this.canvas.clientWidth;
      const h = this.canvas.clientHeight;
      if (w <= 0 || h <= 0) return;
      const pw = Math.min(4096, Math.floor(w * dpr));
      const ph = Math.min(4096, Math.floor(h * dpr));
      if (this.canvas.width !== pw || this.canvas.height !== ph) {
        this.canvas.width = pw;
        this.canvas.height = ph;
      }
      if (this.hud.width !== pw || this.hud.height !== ph) {
        this.hud.width = pw;
        this.hud.height = ph;
      }
    }

    _updateHover() {
      const insts = this.scene.instances || [];
      if (!insts.length || this.mousePos.x < 0 || this.mousePos.y < 0) {
        if (this.hoveredIdx !== -1) {
          this.hoveredIdx = -1;
          this.onHoverVoxel(null);
        }
        return;
      }

      const w = this.canvas.clientWidth;
      const h = this.canvas.clientHeight;
      if (w <= 0 || h <= 0) return;

      // Fast screen-space proximity pick weighted by camera depth
      let bestIdx = -1;
      let bestScore = Infinity;
      const maxCheck = insts.length;
      for (let i = 0; i < maxCheck; i++) {
        const v = insts[i];
        if(v.ghost) continue;
        const p = projectPoint(v.pos, this.lastViewProj, w, h);
        if (!p) continue;
        const distPx = Math.hypot(p.x - this.mousePos.x, p.y - this.mousePos.y);
        const approxRad = Math.max(8, (h * .65 / Math.max(this.ortho?this.cam.dist:p.w, 1)) * (v.scale[0] || 1));
        if (distPx < approxRad) {
          const score = p.depth + distPx * 0.0005;
          if (score < bestScore) {
            bestScore = score;
            bestIdx = i;
          }
        }
      }

      const hoverKey=bestIdx<0?null:insts[bestIdx].tensorId+":"+insts[bestIdx].flatIdx;
      if (bestIdx !== this.hoveredIdx || this.hoverKey!==hoverKey) {
        this.hoverKey=hoverKey;
        this.hoveredIdx = bestIdx;
        this.onHoverVoxel(bestIdx >= 0 ? insts[bestIdx] : null);
      }
    }

    render() {
      this.resize();
      const gl = this.gl;
      const pw = this.canvas.width;
      const ph = this.canvas.height;
      const cw = this.canvas.clientWidth;
      const ch = this.canvas.clientHeight;
      if (pw <= 0 || ph <= 0) return;

      // Smooth camera damping (snappy ~25% per frame)
      const nowMs=performance.now();
      const damp=1-Math.exp(-.014*(nowMs-(this.lastDamping??nowMs-16)));
      this.lastDamping=nowMs;
      this.cam.yaw += (this.cam.yawGoal - this.cam.yaw) * damp;
      this.cam.pitch += (this.cam.pitchGoal - this.cam.pitch) * damp;
      this.cam.dist += (this.cam.distGoal - this.cam.dist) * damp;
      this.cam.target[0] += (this.cam.targetGoal[0] - this.cam.target[0]) * damp;
      this.cam.target[1] += (this.cam.targetGoal[1] - this.cam.target[1]) * damp;
      this.cam.target[2] += (this.cam.targetGoal[2] - this.cam.target[2]) * damp;

      const cp = Math.cos(this.cam.pitch);
      const eye = [
        this.cam.target[0] + this.cam.dist * cp * Math.sin(this.cam.yaw),
        this.cam.target[1] + this.cam.dist * Math.sin(this.cam.pitch),
        this.cam.target[2] + this.cam.dist * cp * Math.cos(this.cam.yaw),
      ];
      this.lastEye = eye;

      const aspect = cw / Math.max(ch, 1);
      const proj = this.ortho
        ? mat4Ortho(
            -this.cam.dist * 0.45 * aspect,
            this.cam.dist * 0.45 * aspect,
            -this.cam.dist * 0.45,
            this.cam.dist * 0.45,
            -200,
            Math.max(400,this.cam.dist*4)
          )
        : mat4Perspective((45 * Math.PI) / 180, aspect, Math.max(.1,this.cam.dist/1000), Math.max(500,this.cam.dist*4));
      const view = mat4LookAt(eye, this.cam.target, [0, 1, 0]);
      const vp = mat4Multiply(proj, view);
      this.lastViewProj = vp;

      gl.viewport(0, 0, pw, ph);
      gl.clearColor(0.043, 0.055, 0.082, 1.0); // #0b0e15 CRT Obsidian
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      // 1. Draw retro floor grid + bounding boxes + beams
      this._drawLines(vp);

      // 2. Draw instanced voxels (opaque first, translucent second for clean ghost broadcasts!)
      this._updateHover();
      this._drawVoxels(vp);

      // 3. Draw crisp 2D pixel HUD overlay (values, tensor nameplates, hover reticle)
      this._drawHud(vp, cw, ch);

      // FPS counter
      this._frameCount++;
      const now = performance.now();
      if (now - this._lastFpsTime >= 500) {
        this.fps = Math.round((this._frameCount * 1000) / (now - this._lastFpsTime));
        this._frameCount = 0;
        this._lastFpsTime = now;
      }
    }

    _drawLines(vp) {
      const gl = this.gl;
      const verts = [];
      const pushLine = (a, b, r, g, bl, al) => {
        verts.push(a[0], a[1], a[2], r, g, bl, al);
        verts.push(b[0], b[1], b[2], r, g, bl, al);
      };

      // Retro floor grid at y = -6.5
      if (this.showGrid) {
        const gy = -6.5;
        const extent = 28;
        const step = 2;
        for (let i = -extent; i <= extent; i += step) {
          const isAxis = i === 0;
          const r = isAxis ? 0.18 : 0.10;
          const g = isAxis ? 0.38 : 0.14;
          const b = isAxis ? 0.45 : 0.22;
          const a = isAxis ? 0.55 : 0.32;
          pushLine([i, gy, -extent], [i, gy, extent], r, g, b, a);
          pushLine([-extent, gy, i], [extent, gy, i], r, g, b, a);
        }
      }

      // Wireframe bounding boxes for tensors
      for (const box of this.scene.boxes || []) {
        const [x0, y0, z0] = box.min;
        const [x1, y1, z1] = box.max;
        const [r, g, b] = box.color || [0.22, 0.96, 1.0];
        const al = 0.42;
        pushLine([x0,y0,z0],[x1,y0,z0],r,g,b,al); pushLine([x1,y0,z0],[x1,y1,z0],r,g,b,al);
        pushLine([x1,y1,z0],[x0,y1,z0],r,g,b,al); pushLine([x0,y1,z0],[x0,y0,z0],r,g,b,al);
        pushLine([x0,y0,z1],[x1,y0,z1],r,g,b,al); pushLine([x1,y0,z1],[x1,y1,z1],r,g,b,al);
        pushLine([x1,y1,z1],[x0,y1,z1],r,g,b,al); pushLine([x0,y1,z1],[x0,y0,z1],r,g,b,al);
        pushLine([x0,y0,z0],[x0,y0,z1],r,g,b,al); pushLine([x1,y0,z0],[x1,y0,z1],r,g,b,al);
        pushLine([x1,y1,z0],[x1,y1,z1],r,g,b,al); pushLine([x0,y1,z0],[x0,y1,z1],r,g,b,al);
      }

      // Active operation beams (matmul contraction / broadcast / conv) with optional Bezier arc & arrowhead
      for (const beam of this.scene.beams || []) {
        const [r, g, b] = beam.color || [1, 0.7, 0];
        const al = beam.alpha ?? 0.7;
        const a = beam.from, dest = beam.to, via = beam.via;
        let prev = a, prevSeg = a;
        if (via) {
          const segs = 24;
          for (let s = 1; s <= segs; s++) {
            const u = s / segs, v = 1 - u;
            const pt = [
              v * v * a[0] + 2 * v * u * via[0] + u * u * dest[0],
              v * v * a[1] + 2 * v * u * via[1] + u * u * dest[1],
              v * v * a[2] + 2 * v * u * via[2] + u * u * dest[2],
            ];
            pushLine(prev, pt, r, g, b, al);
            prevSeg = prev;
            prev = pt;
          }
        } else {
          pushLine(a, dest, r, g, b, al);
        }
        if (beam.arrow) {
          const dx = dest[0] - prevSeg[0], dy = dest[1] - prevSeg[1], dz = dest[2] - prevSeg[2];
          const len = Math.hypot(dx, dy, dz);
          if (len > 0.15) {
            const ux = dx / len, uy = dy / len, uz = dz / len;
            // Perpendicular basis vector for crisp 3D chevron head
            let px = -uz, py = 0, pz = ux;
            let plen = Math.hypot(px, py, pz);
            if (plen < 0.05) { px = 0; py = 1; pz = 0; plen = 1; }
            px /= plen; py /= plen; pz /= plen;
            const tip = [dest[0] - ux * 0.18, dest[1] - uy * 0.18, dest[2] - uz * 0.18];
            const hLen = Math.min(0.28, len * 0.25), hWid = hLen * 0.55;
            const w1 = [tip[0] - ux * hLen + px * hWid, tip[1] - uy * hLen + py * hWid, tip[2] - uz * hLen + pz * hWid];
            const w2 = [tip[0] - ux * hLen - px * hWid, tip[1] - uy * hLen - py * hWid, tip[2] - uz * hLen - pz * hWid];
            pushLine(tip, w1, r, g, b, Math.min(1, al + 0.15));
            pushLine(tip, w2, r, g, b, Math.min(1, al + 0.15));
          }
        }
      }

      const vCount = verts.length / 7;
      if (vCount === 0) return;

      if (vCount > this.lineCapacity) {
        this.lineCapacity = Math.max(vCount * 2, 8192);
        this.lineArray = new Float32Array(this.lineCapacity * 7);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.lineArray.byteLength, gl.DYNAMIC_DRAW);
      }
      this.lineArray.set(verts);

      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, "uViewProj"), false, vp);
      gl.bindVertexArray(this.lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.lineArray.subarray(0, verts.length));
      gl.drawArrays(gl.LINES, 0, vCount);
    }

    _drawVoxels(vp) {
      const gl = this.gl;
      const insts = this.scene.instances || [];
      if (!insts.length) return;

      // Sort opaque before translucent so ghost broadcast voxels blend cleanly
      const opaque = [];
      const translucent = [];
      for (let i = 0; i < insts.length; i++) {
        const v = insts[i];
        // Cull only when the entire bounding cube is outside a clip plane.
        const [x,y,z]=v.pos;
        let outside=false;
        for(let j=0;j<3;j++)for(const sign of [-1,1]){
          const a=vp[3]+sign*vp[j], b=vp[7]+sign*vp[j+4], c=vp[11]+sign*vp[j+8];
          if(a*x+b*y+c*z+vp[15]+sign*vp[j+12] < -Math.abs(a)-Math.abs(b)-Math.abs(c))outside=true;
        }
        if(outside)continue;
        const isHov = i === this.hoveredIdx;
        if ((v.alpha ?? 1.0) >= 0.96) {
          opaque.push({ v, isHov });
        } else {
          translucent.push({ v, isHov });
        }
      }

      const ordered = opaque.concat(translucent);
      const count = ordered.length;
      if (count > this.instanceCapacity) {
        this.instanceCapacity = Math.max(count * 2, 4096);
        this.instanceArray = new Float32Array(this.instanceCapacity * this.instanceFloatStride);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.instanceArray.byteLength, gl.DYNAMIC_DRAW);
      }

      for (let i = 0; i < count; i++) {
        const { v, isHov } = ordered[i];
        const base = i * this.instanceFloatStride;
        this.instanceArray[base + 0] = v.pos[0];
        this.instanceArray[base + 1] = v.pos[1];
        this.instanceArray[base + 2] = v.pos[2];
        const scBoost = isHov ? 1.14 : 1.0;
        this.instanceArray[base + 3] = (v.scale[0] ?? 1) * scBoost;
        this.instanceArray[base + 4] = (v.scale[1] ?? 1) * scBoost;
        this.instanceArray[base + 5] = (v.scale[2] ?? 1) * scBoost;
        this.instanceArray[base + 6] = v.color[0];
        this.instanceArray[base + 7] = v.color[1];
        this.instanceArray[base + 8] = v.color[2];
        this.instanceArray[base + 9] = v.alpha ?? 1.0;
        this.instanceArray[base + 10] = isHov ? 1.0 : (v.highlight ?? 0.0);
      }

      gl.useProgram(this.voxelProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.voxelProg, "uViewProj"), false, vp);
      gl.bindVertexArray(this.voxelVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.instanceArray.subarray(0, count * this.instanceFloatStride));

      // Draw opaque pass with depthMask(true)
      if (opaque.length > 0) {
        gl.depthMask(true);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, opaque.length);
      }

      // Draw translucent ghost pass with depthMask(false)
      if (translucent.length > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuf);
        const offsetBytes = opaque.length * this.instanceFloatStride * 4;
        // Re-point attributes or simpler: upload translucent slice at offset 0 for second draw!
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          0,
          this.instanceArray.subarray(
            opaque.length * this.instanceFloatStride,
            count * this.instanceFloatStride
          )
        );
        gl.depthMask(false);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, translucent.length);
        gl.depthMask(true);
      }
    }

    _drawHud(vp, cw, ch) {
      const ctx = this.hudCtx;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      const insts = this.scene.instances || [];

      // 1. Crisp numeric value labels & compute badges (badges always draw even on large tensors)
      if (this.showValues && insts.length > 0) {
        ctx.font = 'bold 10px "Courier New", Consolas, monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const drawRegular = insts.length <= 420;
        const projected = [];
        for (let i = 0; i < insts.length; i++) {
          const v = insts[i];
          const isBadge = Boolean(v.badge || v.showText);
          if (!drawRegular && !isBadge) continue;
          if(v.pending || (v.alpha??1)<.34&&!isBadge) continue;
          if (v.ghost && !isBadge) continue;
          const p = projectPoint(v.pos, vp, cw, ch);
          if (!p) continue;
          const approxSize = (ch * 1.08 / Math.max(this.ortho ? this.cam.dist : p.w, 1)) * (v.scale[0] ?? 1);
          if (approxSize < (isBadge ? 6 : 16)) continue;
          projected.push({ v, p, rad: approxSize * 0.42, isBadge });
        }
        projected.sort((a, b) => (a.isBadge - b.isBadge) || (a.p.depth - b.p.depth));
        const placed = [],badges=[];
        for (const item of projected) {
          const { v, p, rad, isBadge } = item;
          if (!isBadge) {
            let occluded = false;
            for (const prev of placed) {
              if (Math.abs(p.x - prev.x) < prev.rad * 1.15 && Math.abs(p.y - prev.y) < prev.rad * 1.15) {
                occluded = true;
                break;
              }
            }
            if (occluded) continue;
            placed.push({ x: p.x, y: p.y, rad });
          }

          let txt = v.badge ?? v.text ?? "?";
          if(!isBadge&&txt.length*6>rad*2.7&&typeof v.value==="number"&&!Number.isInteger(v.value)){
            txt=String(+v.value.toPrecision(2));
          }
          ctx.font=isBadge?'bold 12px Consolas, monospace':'bold 11px Consolas, monospace';
          if(isBadge&&v.alpha<.30)continue;
          if (!isBadge && txt.length * 6.4 > rad * 2.7) continue;
          if (isBadge) {
            const bw = ctx.measureText(txt).width + 10;
            const bh = 19;
            if(badges.some(c=>Math.abs(c.x-p.x)<(c.w+bw)/2+1&&Math.abs(c.y-p.y)<bh+2))continue;
            badges.push({x:p.x,y:p.y,w:bw});
            const [cr, cg, cb] = v.color || [1, 0.75, 0.2];
            ctx.fillStyle = "rgba(9, 12, 20, 0.92)";
            ctx.fillRect(Math.round(p.x - bw * 0.5), Math.round(p.y - bh * 0.5), bw, bh);
            ctx.strokeStyle = `rgba(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)}, 0.9)`;
            ctx.lineWidth = 1;
            ctx.strokeRect(Math.round(p.x - bw * 0.5) + 0.5, Math.round(p.y - bh * 0.5) + 0.5, bw - 1, bh - 1);
            ctx.fillStyle = "#f6fbff";
            ctx.fillText(txt, p.x, p.y);
            continue;
          }
          ctx.fillStyle = "rgba(6, 8, 14, 0.78)";
          ctx.fillText(txt, p.x + 1, p.y + 1);
          ctx.fillStyle = (v.alpha ?? 1) < 0.85 ? "rgba(180, 245, 255, 0.9)" : "#f3f6ff";
          ctx.fillText(txt, p.x, p.y);
        }
      }

      // 1b. Floating operation equation & stage annotations in the 3D compute zone
      if (this.showLabels && (this.scene.annotations || []).length) {
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (const ann of this.scene.annotations) {
          const p = projectPoint(ann.pos, vp, cw, ch);
          if (!p) continue;
          ctx.font = 'bold 11px "Courier New", Consolas, monospace';
          const title = ann.title || "";
          const sub = ann.sub || "";
          const w1 = ctx.measureText(title).width;
          ctx.font = '10px "Courier New", Consolas, monospace';
          const w2 = sub ? ctx.measureText(sub).width : 0;
          const bw = Math.max(w1, w2) + 14;
          const bh = sub ? 28 : 17;
          const bx = Math.round(p.x - bw * 0.5);
          const by = Math.round(p.y - bh * 0.5);
          const [r, g, b] = ann.color || [1.0, 0.72, 0.14];
          const hex = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
          ctx.fillStyle = "rgba(8, 11, 19, 0.92)";
          ctx.fillRect(bx, by, bw, bh);
          ctx.strokeStyle = hex;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);
          ctx.font = 'bold 11px "Courier New", Consolas, monospace';
          ctx.fillStyle = hex;
          ctx.fillText(title, p.x, by + 3);
          if (sub) {
            ctx.font = '10px "Courier New", Consolas, monospace';
            ctx.fillStyle = "#e6f2ff";
            ctx.fillText(sub, p.x, by + 15);
          }
        }
      }

      // 2. Retro pixel nameplates above each tensor bounding box
      if (this.showLabels) {
        ctx.font = 'bold 11px "Courier New", Consolas, monospace';
        ctx.textAlign = "center";
        for (const box of this.scene.boxes || []) {
          if(box.minor)continue;
          const topAnchor = [box.center[0], box.max[1] + 0.55, box.center[2]];
          const p = projectPoint(topAnchor, vp, cw, ch);
          if (!p) continue;
          const title = (box.label || "tensor").slice(0,25);
          const sub = box.sublabel || "";
          const w1 = ctx.measureText(title).width;
          const w2 = sub ? ctx.measureText(sub).width : 0;
          const bw = Math.max(w1, w2) + 14;
          const bh = sub ? 30 : 18;
          const bx = Math.max(2,Math.min(cw-bw-2,Math.round(p.x - bw * 0.5)));
          const by = Math.max(2,Math.round(p.y - bh));

          const [r, g, b] = box.color || [0.22, 0.96, 1.0];
          const hex = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;

          ctx.fillStyle = "rgba(10, 13, 22, 0.88)";
          ctx.fillRect(bx, by, bw, bh);
          ctx.strokeStyle = hex;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);

          ctx.fillStyle = hex;
          ctx.fillText(title, bx+bw/2, by + 9);
          if (sub) {
            ctx.fillStyle = "#b8c7e0";
            ctx.font = '10px "Courier New", Consolas, monospace';
            ctx.fillText(sub, bx+bw/2, by + 22);
            ctx.font = 'bold 11px "Courier New", Consolas, monospace';
          }
        }
      }

      // 3. Hovered voxel pixel reticle
      if (this.hoveredIdx >= 0 && this.hoveredIdx < insts.length) {
        const hv = insts[this.hoveredIdx];
        const p = projectPoint(hv.pos, vp, cw, ch);
        if (p) {
          ctx.strokeStyle = "#ffb000";
          ctx.lineWidth = 2;
          const rx = Math.round(p.x), ry = Math.round(p.y);
          ctx.strokeRect(rx - 10, ry - 10, 20, 20);
        }
      }
    }
  }

  global.PTVisEngine = { VoxelEngine };
})(window);
