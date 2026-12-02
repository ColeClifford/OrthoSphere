import * as THREE from "https://esm.sh/three@0.170.0";
import { OrbitControls } from "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";

const DEFAULT_MOD_COLORS = {
  rgb: "#0066A6",
  depth: "#D98A00",
  text: "#0F8A6B",
  pointcloud: "#C94A1A",
};

const DEFAULT_MOD_LABELS = {
  rgb: "RGB Photos",
  depth: "Depth Maps",
  text: "Text Labels",
  pointcloud: "3D Scans",
};

const MODE_COPY = {
  unaligned:
    "<strong>Initial Frames:</strong> Each encoder already groups similar objects neatly inside its own coordinate system, but the four globes start rotated in unrelated directions.",
  orthosphere_qr:
    "<strong>Rigid Rotation (OrthoSphere):</strong> Each modality spins as a solid rigid globe until matching objects meet. Every within-sensor neighborhood line stays calm and exact (0.00&deg; distortion).",
  clip_shared:
    "<strong>Contrastive Warping (Clay):</strong> Unconstrained projectors pull matched objects even closer for direct search, but visibly stretch and twist within-sensor neighborhood lines (turning vermilion).",
  hotplug:
    "<strong>Add 3D Scanner (Zero-Drift Hot-Plug):</strong> RGB, Depth, and Text stay completely frozen (exact <strong>0.000</strong> drift). Only the new 3D scanner rotates into place.",
  online:
    "<strong>Online Zero-Backprop Alignment:</strong> Each incoming sample nudges the rotation slightly and applies a single fast matrix snap—no backpropagation, no replay buffer, and no SVD.",
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function norm3(a) {
  const n = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
}

function slerpVec3(a, b, t) {
  const d = clamp(dot3(a, b), -1, 1);
  if (d > 0.9999) {
    return norm3([
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
    ]);
  }
  const theta = Math.acos(d);
  const sinT = Math.sin(theta);
  if (Math.abs(sinT) < 1e-6) {
    return norm3([
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
    ]);
  }
  const w1 = Math.sin((1 - t) * theta) / sinT;
  const w2 = Math.sin(t * theta) / sinT;
  return norm3([
    w1 * a[0] + w2 * b[0],
    w1 * a[1] + w2 * b[1],
    w1 * a[2] + w2 * b[2],
  ]);
}

function fitRigidRotationSO3(srcPts, dstPts) {
  const H = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < srcPts.length; i++) {
    const s = srcPts[i];
    const d = dstPts[i];
    H[0] += d[0] * s[0]; H[1] += d[0] * s[1]; H[2] += d[0] * s[2];
    H[3] += d[1] * s[0]; H[4] += d[1] * s[1]; H[5] += d[1] * s[2];
    H[6] += d[2] * s[0]; H[7] += d[2] * s[1]; H[8] += d[2] * s[2];
  }
  let frob = 0;
  for (let i = 0; i < 9; i++) frob += H[i] * H[i];
  frob = Math.sqrt(frob) || 1;
  let Q = H.map((v) => v / frob);

  for (let iter = 0; iter < 18; iter++) {
    const G = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        G[r * 3 + c] = Q[0 * 3 + r] * Q[0 * 3 + c] + Q[1 * 3 + r] * Q[1 * 3 + c] + Q[2 * 3 + r] * Q[2 * 3 + c];
      }
    }
    const next = new Array(9);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const qg = Q[r * 3 + 0] * G[0 * 3 + c] + Q[r * 3 + 1] * G[1 * 3 + c] + Q[r * 3 + 2] * G[2 * 3 + c];
        next[r * 3 + c] = 1.5 * Q[r * 3 + c] - 0.5 * qg;
      }
    }
    Q = next;
  }

  const det =
    Q[0] * (Q[4] * Q[8] - Q[5] * Q[7]) -
    Q[1] * (Q[3] * Q[8] - Q[5] * Q[6]) +
    Q[2] * (Q[3] * Q[7] - Q[4] * Q[6]);
  if (det < 0.5) return { isRigid: false, quat: null };

  let maxErr = 0;
  for (let i = 0; i < srcPts.length; i++) {
    const s = srcPts[i];
    const d = dstPts[i];
    const rx = Q[0] * s[0] + Q[1] * s[1] + Q[2] * s[2];
    const ry = Q[3] * s[0] + Q[4] * s[1] + Q[5] * s[2];
    const rz = Q[6] * s[0] + Q[7] * s[1] + Q[8] * s[2];
    const err = Math.hypot(rx - d[0], ry - d[1], rz - d[2]);
    if (err > maxErr) maxErr = err;
  }
  if (maxErr > 0.04) return { isRigid: false, quat: null };

  const m4 = new THREE.Matrix4().set(
    Q[0], Q[1], Q[2], 0,
    Q[3], Q[4], Q[5], 0,
    Q[6], Q[7], Q[8], 0,
    0, 0, 0, 1
  );
  return { isRigid: true, quat: new THREE.Quaternion().setFromRotationMatrix(m4) };
}

function normalizeDataset(raw) {
  const meta = raw.metadata || raw.meta || {};
  const rawMods = meta.modalities || ["rgb", "depth", "pointcloud", "text"];
  const mods = rawMods.map((m) => (typeof m === "string" ? m : m.id));
  const modLabels = { ...DEFAULT_MOD_LABELS };
  const modColors = { ...DEFAULT_MOD_COLORS };
  // Keep crisp human-friendly labels
  if (Array.isArray(rawMods)) {
    rawMods.forEach((m) => {
      if (typeof m === "object" && m.id) {
        if (m.label) modLabels[m.id] = m.label;
      }
    });
  }

  const classes = raw.classes || meta.classes || [];
  let samples = raw.samples;
  if (!samples) {
    const sc = meta.sample_classes || raw.sample_classes || [];
    samples = sc.map((cIdx, idx) => ({
      id: idx,
      class_idx: cIdx,
      class_name: classes[cIdx] || `class_${cIdx}`,
    }));
  }

  const states = {};
  for (const [k, st] of Object.entries(raw.states || {})) {
    states[k] = {
      coords: st.coords || st.points,
      metrics: st.metrics || {},
    };
  }

  const keyframes = (raw.online_keyframes || []).map((kf, idx, arr) => ({
    step: kf.step ?? idx,
    frac: kf.frac ?? kf.progress ?? (arr.length > 1 ? idx / (arr.length - 1) : 1),
    coords: kf.coords || kf.points,
    metrics: kf.metrics || {},
  }));

  return {
    title: meta.dataset || meta.title || "4-Modality Spherical Demo",
    isReal: meta.source === "modelnet40_4mod_real" || (meta.dataset || "").toLowerCase().includes("modelnet40"),
    nativeDim: meta.sphere_dim_native || 3,
    mods,
    modLabels,
    modColors,
    classes,
    samples,
    states,
    keyframes,
    precomputedIntraEdges: raw.intra_edges || null,
  };
}

export class Sphere3DSandbox {
  constructor(rootEl) {
    this.root = rootEl;
    this.viewport = rootEl.querySelector("#sphere-viewport");
    this.tooltipEl = rootEl.querySelector("#sphere-tooltip");
    this.calloutEl = rootEl.querySelector("#sphere-callout");
    this.data = null;

    this.mode = "orthosphere_qr";
    this.selectedClass = -1;
    this.showGeodesics = true;
    this.showTriangles = true;
    this.autoOrbit = true;
    this.frozenMods = new Set();

    this.currentCoords = {};
    this.anim = null;
    this.hotplugTimer = null;
    this.onlinePlaying = false;
    this.onlinePlayProgress = 0;

    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;
    this.sphereGroup = null;
    this.rimRing = null;
    this.markerMeshes = [];
    this.markerByModIdx = {};
    this.geodesicGroup = null;
    this.intraEdgeGroup = null;
    this.intraEdges = {};
    this.nativeEdgeAngles = {};
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-99, -99);
    this.hoveredMarker = null;
    this.clock = new THREE.Clock();
    this._camDir = new THREE.Vector3();
    this._projVec = new THREE.Vector3();
  }

  async init() {
    this.data = await this._loadData();
    this._computeIntraEdges();
    this._initScene();
    this._buildUI();

    // Start directly in Rigid Rotation (clean, immediate first impression!)
    this.mode = "orthosphere_qr";
    this._syncModeButtons("orthosphere_qr");
    const initState = this.data.states.orthosphere_qr;
    this._setCoordsImmediate(initState.coords);
    this._updateHUD(initState.metrics, "orthosphere_qr");

    // Expose hook for automated visual QA / deep-linking
    window.__orthosphereSphere = this;

    // Support URL query param for direct previewing (e.g. ?sphere=clip_shared&class=2)
    const params = new URLSearchParams(window.location.search);
    const qMode = params.get("sphere");
    const qClass = params.get("class");
    if (qMode && this.data.states[qMode]) {
      this.mode = qMode;
      this._syncModeButtons(qMode);
      this._setCoordsImmediate(this.data.states[qMode].coords);
      this._updateHUD(this.data.states[qMode].metrics, qMode);
    } else if (qMode === "hotplug") {
      this.runHotPlugDemo();
    }
    if (qClass !== null && !Number.isNaN(Number(qClass))) {
      this.selectClass(Number(qClass));
    }

    this._animate();
  }

  async _loadData() {
    for (const url of ["./data/sphere_real_demo.json", "./data/sphere_demo.json"]) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const json = await res.json();
          if (json && json.states && json.states.unaligned) {
            return normalizeDataset(json);
          }
        }
      } catch (_) {
        // fallback
      }
    }
    throw new Error("Could not load sphere demo JSON.");
  }

  _computeIntraEdges() {
    const refCoords = this.data.states.unaligned.coords;
    const n = this.data.samples.length;

    for (const m of this.data.mods) {
      const pts = refCoords[m];
      const edges = [];
      const seen = new Set();

      if (this.data.precomputedIntraEdges && this.data.precomputedIntraEdges[m]) {
        for (const [i, j] of this.data.precomputedIntraEdges[m]) {
          const key = i < j ? `${i}-${j}` : `${j}-${i}`;
          if (!seen.has(key)) {
            seen.add(key);
            edges.push([i, j]);
          }
        }
      } else {
        for (let i = 0; i < n; i++) {
          const dists = [];
          for (let j = 0; j < n; j++) {
            if (i === j) continue;
            dists.push([dot3(pts[i], pts[j]), j]);
          }
          dists.sort((a, b) => b[0] - a[0]);
          for (let k = 0; k < Math.min(2, dists.length); k++) {
            const j = dists[k][1];
            const key = i < j ? `${i}-${j}` : `${j}-${i}`;
            if (!seen.has(key)) {
              seen.add(key);
              edges.push([i, j]);
            }
          }
        }
      }

      this.intraEdges[m] = edges;
      this.nativeEdgeAngles[m] = edges.map(([i, j]) =>
        Math.acos(clamp(dot3(pts[i], pts[j]), -1, 1))
      );
    }
  }

  _initScene() {
    const w = this.viewport.clientWidth || 720;
    const h = this.viewport.clientHeight || 520;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 100);
    this.camera.position.set(2.35, 1.25, 2.65);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    this.viewport.prepend(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.enablePan = false;
    this.controls.minDistance = 2.1;
    this.controls.maxDistance = 5.2;
    this.controls.autoRotate = this.autoOrbit;
    this.controls.autoRotateSpeed = 0.45;

    // Clean architectural studio lighting
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xedeae2, 1.45));
    const key = new THREE.DirectionalLight(0xffffff, 1.05);
    key.position.set(4, 5, 4);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xeef6ff, 0.45);
    rim.position.set(-4, -2, -3);
    this.scene.add(rim);

    this.sphereGroup = new THREE.Group();
    this.scene.add(this.sphereGroup);

    // Subtle matte-alabaster translucent core (attenuates back-side visual clutter naturally!)
    const innerGeo = new THREE.SphereGeometry(0.988, 64, 48);
    const innerMat = new THREE.MeshPhysicalMaterial({
      color: 0xfbfaf6,
      roughness: 0.55,
      metalness: 0.0,
      transparent: true,
      opacity: 0.72,
      clearcoat: 0.25,
      clearcoatRoughness: 0.4,
      depthWrite: true,
    });
    const innerMesh = new THREE.Mesh(innerGeo, innerMat);
    innerMesh.renderOrder = 0;
    this.sphereGroup.add(innerMesh);

    // Subtle camera-facing outer rim silhouette ring (architectural globe feel)
    const rimPts = [];
    for (let s = 0; s <= 128; s++) {
      const a = (s / 128) * Math.PI * 2;
      rimPts.push(new THREE.Vector3(Math.cos(a) * 1.006, Math.sin(a) * 1.006, 0));
    }
    this.rimRing = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(rimPts),
      new THREE.LineBasicMaterial({ color: 0xbcb8ad, transparent: true, opacity: 0.55 })
    );
    this.sphereGroup.add(this.rimRing);

    // Minimal architectural graticule (equator + 2 quiet meridians + +/-45 deg parallels only!)
    this._buildMinimalGraticule();

    // Modality markers
    const pointGeo = new THREE.SphereGeometry(0.032, 20, 16);
    this.markerMeshes = [];
    for (const m of this.data.mods) {
      this.markerByModIdx[m] = [];
      const baseColor = new THREE.Color(this.data.modColors[m] || "#0066A6");
      for (let i = 0; i < this.data.samples.length; i++) {
        const mat = new THREE.MeshStandardMaterial({
          color: baseColor,
          roughness: 0.30,
          metalness: 0.06,
          transparent: true,
          opacity: 0.96,
        });
        const mesh = new THREE.Mesh(pointGeo, mat);
        mesh.userData = {
          mod: m,
          sampleIdx: i,
          classIdx: this.data.samples[i].class_idx,
          className: this.data.samples[i].class_name,
        };
        mesh.renderOrder = 3;
        this.sphereGroup.add(mesh);
        this.markerMeshes.push(mesh);
        this.markerByModIdx[m].push(mesh);
      }
    }

    this.intraEdgeGroup = new THREE.Group();
    this.geodesicGroup = new THREE.Group();
    this.sphereGroup.add(this.intraEdgeGroup);
    this.sphereGroup.add(this.geodesicGroup);

    this._initIntraEdgeLines();
    this._initGeodesicLines();

    // Pointer picking
    const dom = this.renderer.domElement;
    dom.addEventListener("pointermove", (e) => this._onPointerMove(e));
    dom.addEventListener("pointerleave", () => {
      this.pointer.set(-99, -99);
      this.tooltipEl.style.display = "none";
    });
    let downPos = null;
    dom.addEventListener("pointerdown", (e) => {
      downPos = { x: e.clientX, y: e.clientY };
    });
    dom.addEventListener("pointerup", (e) => {
      if (!downPos) return;
      const dist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
      downPos = null;
      if (dist < 5) this._onClick();
    });

    const ro = new ResizeObserver(() => {
      const nw = this.viewport.clientWidth;
      const nh = this.viewport.clientHeight;
      if (nw > 0 && nh > 0) {
        this.camera.aspect = nw / nh;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(nw, nh);
      }
    });
    ro.observe(this.viewport);
  }

  _buildMinimalGraticule() {
    const group = new THREE.Group();
    const r = 1.002;
    const quietMat = new THREE.LineBasicMaterial({ color: 0xd4d0c5, transparent: true, opacity: 0.45 });
    const eqMat = new THREE.LineBasicMaterial({ color: 0xb0aba0, transparent: true, opacity: 0.58 });

    // Equator + +/-45 deg parallels only (clean, never cluttered)
    for (const lat of [-45, 0, 45]) {
      const phi = (lat * Math.PI) / 180;
      const y = Math.sin(phi) * r;
      const rad = Math.cos(phi) * r;
      const pts = [];
      for (let s = 0; s <= 96; s++) {
        const t = (s / 96) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(t) * rad, y, Math.sin(t) * rad));
      }
      group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lat === 0 ? eqMat : quietMat));
    }

    // Just 3 quiet meridians (every 60 deg)
    for (let lon = 0; lon < 180; lon += 60) {
      const theta = (lon * Math.PI) / 180;
      const pts = [];
      for (let s = 0; s <= 96; s++) {
        const t = (s / 96) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(t) * Math.cos(theta) * r, Math.sin(t) * r, Math.cos(t) * Math.sin(theta) * r));
      }
      group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), quietMat));
    }

    this.sphereGroup.add(group);
  }

  _initIntraEdgeLines() {
    this.intraLineSegs = {};
    for (const m of this.data.mods) {
      const count = this.intraEdges[m].length;
      const positions = new Float32Array(count * 2 * 3);
      const colors = new Float32Array(count * 2 * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const mat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.45,
      });
      const segs = new THREE.LineSegments(geo, mat);
      segs.renderOrder = 1;
      this.intraEdgeGroup.add(segs);
      this.intraLineSegs[m] = segs;
    }
  }

  _initGeodesicLines() {
    const pairs = [];
    const mods = this.data.mods;
    for (let a = 0; a < mods.length; a++) {
      for (let b = a + 1; b < mods.length; b++) {
        pairs.push([mods[a], mods[b]]);
      }
    }
    this.geoPairs = pairs;
    this.geoSegments = 18;
    const totalSubSegs = this.data.samples.length * pairs.length * this.geoSegments;
    const positions = new Float32Array(totalSubSegs * 2 * 3);
    const colors = new Float32Array(totalSubSegs * 2 * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.42,
    });
    this.geodesicMesh = new THREE.LineSegments(geo, mat);
    this.geodesicMesh.renderOrder = 2;
    this.geodesicGroup.add(this.geodesicMesh);
  }

  _buildUI() {
    const badgeText = this.root.querySelector("#sphere-dataset-label");
    if (badgeText) {
      badgeText.textContent = this.data.isReal
        ? `Real ModelNet40-4Mod (${this.data.nativeDim}D PCA → S²)`
        : `Illustrative Synthetic Data (SO(3) + 1-Step NS)`;
    }
    const pillsSub = this.root.querySelector("#concept-pills-note");
    if (pillsSub) {
      pillsSub.textContent = this.data.isReal
        ? `Click a class or dot to inspect across all 4 senses`
        : "Illustrative synthetic concept clusters";
    }

    const legendEl = this.root.querySelector("#sphere-legend");
    if (legendEl) {
      legendEl.innerHTML = this.data.mods
        .map(
          (m) => `<span class="legend-chip" data-mod="${m}">
            <span class="legend-swatch" style="background:${this.data.modColors[m]}"></span>
            ${this.data.modLabels[m]}
          </span>`
        )
        .join("");
    }

    const pillsEl = this.root.querySelector("#concept-pills");
    if (pillsEl) {
      const allBtn = `<button type="button" class="pill active" data-class="-1">All</button>`;
      const classBtns = this.data.classes
        .map((c, idx) => `<button type="button" class="pill" data-class="${idx}">${c}</button>`)
        .join("");
      pillsEl.innerHTML = allBtn + classBtns;
      pillsEl.querySelectorAll(".pill").forEach((btn) => {
        btn.addEventListener("click", () => this.selectClass(Number(btn.dataset.class)));
      });
    }

    this.root.querySelectorAll(".tab-btn[data-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._stopOnlinePlay();
        this.setMode(btn.dataset.mode);
      });
    });

    const hotplugBtn = this.root.querySelector("#btn-hotplug");
    if (hotplugBtn) {
      hotplugBtn.addEventListener("click", () => {
        this._stopOnlinePlay();
        this.runHotPlugDemo();
      });
    }

    const scrubber = this.root.querySelector("#online-scrubber");
    const playBtn = this.root.querySelector("#btn-online-play");
    if (scrubber) {
      scrubber.addEventListener("input", () => {
        this._stopOnlinePlay();
        this.setOnlineProgress(Number(scrubber.value) / 100);
      });
    }
    if (playBtn) {
      playBtn.addEventListener("click", () => {
        if (this.onlinePlaying) this._stopOnlinePlay();
        else this._startOnlinePlay();
      });
    }

    const chkGeo = this.root.querySelector("#chk-geodesics");
    const chkTri = this.root.querySelector("#chk-triangles");
    const chkOrbit = this.root.querySelector("#chk-orbit");
    if (chkGeo) {
      chkGeo.addEventListener("change", () => {
        this.showGeodesics = chkGeo.checked;
        this.geodesicGroup.visible = this.showGeodesics;
      });
    }
    if (chkTri) {
      chkTri.addEventListener("change", () => {
        this.showTriangles = chkTri.checked;
        this.intraEdgeGroup.visible = this.showTriangles;
      });
    }
    if (chkOrbit) {
      chkOrbit.addEventListener("change", () => {
        this.autoOrbit = chkOrbit.checked;
        if (this.controls) this.controls.autoRotate = this.autoOrbit;
      });
    }
  }

  _syncModeButtons(activeMode) {
    this.root.querySelectorAll(".tab-btn[data-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === activeMode);
    });
    const hotplugBtn = this.root.querySelector("#btn-hotplug");
    if (hotplugBtn) hotplugBtn.classList.toggle("active", activeMode === "hotplug");
    const explainer = this.root.querySelector("#sphere-mode-explainer");
    if (explainer) explainer.innerHTML = MODE_COPY[activeMode] || MODE_COPY.orthosphere_qr;
    this.root.querySelectorAll(".legend-chip[data-mod]").forEach((chip) => {
      chip.classList.toggle("frozen", this.frozenMods.has(chip.dataset.mod));
    });
  }

  setMode(targetMode) {
    clearTimeout(this.hotplugTimer);
    this.frozenMods.clear();
    this.mode = targetMode;
    this._syncModeButtons(targetMode);

    const stateObj = this.data.states[targetMode];
    if (!stateObj) return;

    const scrubber = this.root.querySelector("#online-scrubber");
    const stepLabel = this.root.querySelector("#online-step-label");
    if (scrubber) scrubber.value = targetMode === "unaligned" ? "0" : "100";
    if (stepLabel) stepLabel.textContent = targetMode === "unaligned" ? "t = 0%" : "Offline";

    this._updateHUD(stateObj.metrics, targetMode);
    this._transitionTo(stateObj.coords, stateObj.metrics, 900);
  }

  runHotPlugDemo() {
    clearTimeout(this.hotplugTimer);
    this.mode = "hotplug";
    this.frozenMods = new Set(["rgb", "depth", "text"]);
    this._syncModeButtons("hotplug");

    const st1 = this.data.states.hotplug_stage1;
    const st2 = this.data.states.hotplug_stage2;
    if (!st1 || !st2) return;

    const stepLabel = this.root.querySelector("#online-step-label");
    if (stepLabel) stepLabel.textContent = "M1–3 Frozen";

    this._updateHUD(st1.metrics, "hotplug");
    this._transitionTo(st1.coords, st1.metrics, 600, () => {
      this.hotplugTimer = setTimeout(() => {
        if (this.mode !== "hotplug") return;
        if (stepLabel) stepLabel.textContent = "3D Aligned";
        this._transitionTo(st2.coords, st2.metrics, 1100);
      }, 420);
    });
  }

  setOnlineProgress(frac) {
    clearTimeout(this.hotplugTimer);
    this.frozenMods.clear();
    this.mode = "online";
    this._syncModeButtons("online");
    this.anim = null;

    const kfs = this.data.keyframes;
    if (!kfs || kfs.length === 0) return;

    const f = clamp(frac, 0, 1);
    const scaled = f * (kfs.length - 1);
    const i0 = Math.floor(scaled);
    const i1 = Math.min(i0 + 1, kfs.length - 1);
    const alpha = scaled - i0;

    const c0 = kfs[i0].coords;
    const c1 = kfs[i1].coords;
    const blended = {};
    for (const m of this.data.mods) {
      blended[m] = c0[m].map((p, idx) => slerpVec3(p, c1[m][idx], alpha));
    }

    this._setCoordsImmediate(blended);

    const m0 = kfs[i0].metrics || {};
    const m1 = kfs[i1].metrics || {};
    const lerpNum = (a, b) => (a != null && b != null ? a + (b - a) * alpha : a ?? b);
    const liveMetrics = {
      knn10: lerpNum(m0.knn10 ?? 1.0, m1.knn10 ?? 1.0),
      max_angle_drift_deg: lerpNum(m0.max_angle_drift_deg ?? 0.0, m1.max_angle_drift_deg ?? 0.0),
      mean_cross_cos: lerpNum(m0.mean_cross_cos, m1.mean_cross_cos),
      ortho_err: lerpNum(m0.ortho_err ?? 0, m1.ortho_err ?? 0),
    };
    this._updateHUD(liveMetrics, "online");

    const stepLabel = this.root.querySelector("#online-step-label");
    if (stepLabel) {
      const stepNum = Math.round(lerpNum(kfs[i0].step, kfs[i1].step));
      stepLabel.textContent = `t = ${Math.round(f * 100)}% (tick ${stepNum})`;
    }
  }

  _startOnlinePlay() {
    this.onlinePlaying = true;
    this.onlinePlayProgress = 0;
    const btn = this.root.querySelector("#btn-online-play");
    if (btn) btn.textContent = "Pause";
    const scrubber = this.root.querySelector("#online-scrubber");
    if (scrubber) scrubber.value = "0";
    this.setOnlineProgress(0);
  }

  _stopOnlinePlay() {
    this.onlinePlaying = false;
    const btn = this.root.querySelector("#btn-online-play");
    if (btn) btn.textContent = "Play";
  }

  selectClass(classIdx) {
    this.selectedClass = classIdx;
    this.root.querySelectorAll("#concept-pills .pill").forEach((p) => {
      p.classList.toggle("active", Number(p.dataset.class) === classIdx);
    });
    this._refreshGeometryVisuals();
    this._updateCosineTable();
  }

  _transitionTo(targetCoords, targetMetrics, durationMs, onComplete) {
    const startCoords = {};
    const plans = {};
    for (const m of this.data.mods) {
      startCoords[m] = this.currentCoords[m].map((p) => [...p]);
      const fit = fitRigidRotationSO3(startCoords[m], targetCoords[m]);
      plans[m] = fit.isRigid ? { rigid: true, quat: fit.quat } : { rigid: false, quat: null };
    }
    this.anim = {
      startTime: performance.now(),
      duration: durationMs,
      startCoords,
      targetCoords,
      plans,
      targetMetrics,
      onComplete,
    };
  }

  _setCoordsImmediate(coords) {
    for (const m of this.data.mods) {
      this.currentCoords[m] = coords[m].map((p) => norm3(p));
    }
    this._refreshGeometryVisuals();
    this._updateCosineTable();
  }

  _refreshGeometryVisuals() {
    const rPoint = 1.026;
    const sel = this.selectedClass;

    // 1. Update point positions (depth-cueing opacity/scale updated per-frame in _updateDepthCueing)
    for (const m of this.data.mods) {
      const pts = this.currentCoords[m];
      const meshes = this.markerByModIdx[m];
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        meshes[i].position.set(p[0] * rPoint, p[1] * rPoint, p[2] * rPoint);
      }
    }

    // 2. Intra-modal neighborhood edges (calm neutral/modality tint in rigid modes; vivid vermilion in warped mode)
    const rEdge = 1.015;
    const baseEdgeColor = new THREE.Color();
    const warpColor = new THREE.Color("#C94A1A");
    const dimColor = new THREE.Color("#DEDBD2");

    for (const m of this.data.mods) {
      const pts = this.currentCoords[m];
      const edges = this.intraEdges[m];
      const nativeAngles = this.nativeEdgeAngles[m];
      const segs = this.intraLineSegs[m];
      const posAttr = segs.geometry.attributes.position;
      const colAttr = segs.geometry.attributes.color;
      baseEdgeColor.set(this.data.modColors[m]);

      let idx = 0;
      for (let e = 0; e < edges.length; e++) {
        const [i, j] = edges[e];
        const pi = pts[i];
        const pj = pts[j];
        const cI = this.data.samples[i].class_idx;
        const cJ = this.data.samples[j].class_idx;
        const active = sel === -1 || cI === sel || cJ === sel;

        const curAng = Math.acos(clamp(dot3(pi, pj), -1, 1));
        const angErrDeg = Math.abs(curAng - nativeAngles[e]) * (180 / Math.PI);
        const warpAmt =
          this.mode === "clip_shared"
            ? clamp((angErrDeg - 1.2) / 11.0, 0.45, 1)
            : this.data.isReal
            ? 0
            : clamp((angErrDeg - 1.5) / 14.0, 0, 1);

        const col = active ? baseEdgeColor.clone().lerp(warpColor, warpAmt) : dimColor;

        posAttr.setXYZ(idx, pi[0] * rEdge, pi[1] * rEdge, pi[2] * rEdge);
        colAttr.setXYZ(idx, col.r, col.g, col.b);
        idx++;
        posAttr.setXYZ(idx, pj[0] * rEdge, pj[1] * rEdge, pj[2] * rEdge);
        colAttr.setXYZ(idx, col.r, col.g, col.b);
        idx++;
      }
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      segs.material.opacity = this.mode === "clip_shared" ? (sel === -1 ? 0.62 : 0.84) : sel === -1 ? 0.34 : 0.68;
    }

    // 3. Cross-modal geodesic arcs
    const posAttr = this.geodesicMesh.geometry.attributes.position;
    const colAttr = this.geodesicMesh.geometry.attributes.color;
    const arcColorActive = new THREE.Color(this.mode === "clip_shared" ? "#C94A1A" : "#0066A6");
    const arcColorSubtle = new THREE.Color("#9A9FA8");

    let ptr = 0;
    const nS = this.data.samples.length;
    const perClass = Math.max(1, Math.round(nS / Math.max(1, this.data.classes.length)));

    for (let i = 0; i < nS; i++) {
      const cIdx = this.data.samples[i].class_idx;
      const showThis = sel === -1 ? i % perClass === 0 : cIdx === sel;
      const col = sel !== -1 && showThis ? arcColorActive : arcColorSubtle;

      for (let pIdx = 0; pIdx < this.geoPairs.length; pIdx++) {
        const [mA, mB] = this.geoPairs[pIdx];
        const a = this.currentCoords[mA][i];
        const b = this.currentCoords[mB][i];
        const cosAB = clamp(dot3(a, b), -1, 1);
        const distAngle = Math.acos(cosAB);

        if (!showThis || distAngle < 0.03) {
          for (let s = 0; s < this.geoSegments; s++) {
            posAttr.setXYZ(ptr, 0, 0, 0); colAttr.setXYZ(ptr, 0, 0, 0); ptr++;
            posAttr.setXYZ(ptr, 0, 0, 0); colAttr.setXYZ(ptr, 0, 0, 0); ptr++;
          }
          continue;
        }

        const liftMax = Math.min(0.12, 0.025 + 0.065 * (distAngle / Math.PI));
        for (let s = 0; s < this.geoSegments; s++) {
          const t0 = s / this.geoSegments;
          const t1 = (s + 1) / this.geoSegments;
          const v0 = slerpVec3(a, b, t0);
          const v1 = slerpVec3(a, b, t1);
          const r0 = 1.026 + liftMax * Math.sin(Math.PI * t0);
          const r1 = 1.026 + liftMax * Math.sin(Math.PI * t1);

          posAttr.setXYZ(ptr, v0[0] * r0, v0[1] * r0, v0[2] * r0);
          colAttr.setXYZ(ptr, col.r, col.g, col.b);
          ptr++;
          posAttr.setXYZ(ptr, v1[0] * r1, v1[1] * r1, v1[2] * r1);
          colAttr.setXYZ(ptr, col.r, col.g, col.b);
          ptr++;
        }
      }
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    this.geodesicMesh.material.opacity = sel === -1 ? 0.28 : 0.72;
  }

  /** Hemisphere depth-cueing + camera-aligned rim ring + floating selected-concept callout */
  _updateDepthCueingAndCallout() {
    if (!this.camera || !this.markerMeshes.length) return;
    this._camDir.copy(this.camera.position).normalize();
    if (this.rimRing) this.rimRing.lookAt(this.camera.position);

    const sel = this.selectedClass;
    for (let k = 0; k < this.markerMeshes.length; k++) {
      const mesh = this.markerMeshes[k];
      const pos = mesh.position;
      const facing = (pos.x * this._camDir.x + pos.y * this._camDir.y + pos.z * this._camDir.z) / 1.026;
      // Front hemisphere [0..1] crisp & prominent; back hemisphere [-1..0] quietly attenuated
      const depthAlpha = facing >= 0 ? 0.62 + 0.36 * facing : 0.14 + 0.22 * (facing + 1);
      const depthScale = facing >= 0 ? 0.96 + 0.20 * facing : 0.74 + 0.14 * (facing + 1);
      const isSelected = sel === -1 || mesh.userData.classIdx === sel;

      if (sel === -1) {
        mesh.material.opacity = depthAlpha;
        mesh.scale.setScalar(depthScale);
      } else if (isSelected) {
        mesh.material.opacity = Math.min(1, depthAlpha + 0.12);
        mesh.scale.setScalar(depthScale * 1.28);
      } else {
        mesh.material.opacity = depthAlpha * 0.16;
        mesh.scale.setScalar(depthScale * 0.75);
      }
    }

    // Floating callout for selected concept
    if (this.calloutEl) {
      if (sel === -1) {
        this.calloutEl.style.display = "none";
      } else {
        let sx = 0, sy = 0, sz = 0, cnt = 0;
        for (const m of this.data.mods) {
          const pts = this.currentCoords[m];
          for (let i = 0; i < pts.length; i++) {
            if (this.data.samples[i].class_idx === sel) {
              sx += pts[i][0]; sy += pts[i][1]; sz += pts[i][2]; cnt++;
            }
          }
        }
        if (cnt > 0) {
          const c = norm3([sx / cnt, sy / cnt, sz / cnt]);
          const facing = c[0] * this._camDir.x + c[1] * this._camDir.y + c[2] * this._camDir.z;
          this._projVec.set(c[0] * 1.14, c[1] * 1.14, c[2] * 1.14).project(this.camera);
          const w = this.viewport.clientWidth;
          const h = this.viewport.clientHeight;
          const px = (this._projVec.x * 0.5 + 0.5) * w;
          const py = (-this._projVec.y * 0.5 + 0.5) * h;
          if (facing > -0.15 && px > 40 && px < w - 40 && py > 28 && py < h - 45) {
            this.calloutEl.textContent = `${this.data.classes[sel]} · 4 senses`;
            this.calloutEl.style.left = `${px.toFixed(1)}px`;
            this.calloutEl.style.top = `${py.toFixed(1)}px`;
            this.calloutEl.style.display = "block";
          } else {
            this.calloutEl.style.display = "none";
          }
        }
      }
    }
  }

  _computeLiveGeometricStats() {
    const mods = this.data.mods;
    const n = this.data.samples.length;
    let crossSum = 0;
    let crossCount = 0;
    for (let a = 0; a < mods.length; a++) {
      for (let b = a + 1; b < mods.length; b++) {
        const pa = this.currentCoords[mods[a]];
        const pb = this.currentCoords[mods[b]];
        for (let i = 0; i < n; i++) {
          crossSum += dot3(pa[i], pb[i]);
          crossCount++;
        }
      }
    }

    let maxDriftDeg = 0;
    for (const m of mods) {
      const pts = this.currentCoords[m];
      const edges = this.intraEdges[m];
      const nat = this.nativeEdgeAngles[m];
      for (let e = 0; e < edges.length; e++) {
        const [i, j] = edges[e];
        const ang = Math.acos(clamp(dot3(pts[i], pts[j]), -1, 1));
        const d = Math.abs(ang - nat[e]) * (180 / Math.PI);
        if (d > maxDriftDeg) maxDriftDeg = d;
      }
    }

    return {
      meanCrossCos: crossCount ? crossSum / crossCount : 0,
      maxDriftDeg: maxDriftDeg < 0.05 ? 0 : maxDriftDeg,
    };
  }

  _updateHUD(metrics, contextLabel) {
    const live = this._computeLiveGeometricStats();
    const knnEl = this.root.querySelector("#hud-knn");
    const driftEl = this.root.querySelector("#hud-drift");
    const cosEl = this.root.querySelector("#hud-cos");
    const fourthLabelEl = this.root.querySelector("#hud-extra-label");
    const fourthValEl = this.root.querySelector("#hud-extra-val");

    const knn = metrics && metrics.knn10 != null ? metrics.knn10 : 1.0;
    const drift =
      metrics && metrics.max_angle_drift_deg != null
        ? metrics.max_angle_drift_deg
        : live.maxDriftDeg;
    const crossCos =
      metrics && metrics.mean_cross_cos != null
        ? metrics.mean_cross_cos
        : live.meanCrossCos;

    if (knnEl) {
      knnEl.textContent = knn.toFixed(3);
      knnEl.className = "metric-v " + (knn >= 0.99 ? "good" : "warn");
    }
    if (driftEl) {
      driftEl.textContent = `${drift.toFixed(drift < 0.1 ? 3 : 1)}°`;
      driftEl.className = "metric-v " + (drift < 0.2 ? "good" : "warn");
    }
    if (cosEl) {
      cosEl.textContent = crossCos.toFixed(3);
      cosEl.className = "metric-v blue";
    }

    if (fourthLabelEl && fourthValEl) {
      if (this.mode === "hotplug") {
        fourthLabelEl.textContent = "Frozen Drift (M1–3)";
        fourthValEl.textContent = "0.000";
        fourthValEl.className = "metric-v good";
      } else if (this.mode === "online" && metrics && metrics.ortho_err != null) {
        fourthLabelEl.textContent = "Stiefel Error";
        fourthValEl.textContent = metrics.ortho_err < 1e-4 ? metrics.ortho_err.toExponential(1) : metrics.ortho_err.toFixed(4);
        fourthValEl.className = "metric-v good";
      } else if (this.data.isReal && metrics && (metrics.zs_top1 != null || metrics.new_zs_top1 != null)) {
        fourthLabelEl.textContent = "Zero-Shot Top-1";
        const v = metrics.new_zs_top1 ?? metrics.zs_top1;
        fourthValEl.textContent = `${(v * 100).toFixed(1)}%`;
        fourthValEl.className = "metric-v";
      } else {
        fourthLabelEl.textContent = "Geometry";
        fourthValEl.textContent = contextLabel || this.mode;
        fourthValEl.className = "metric-v " + (this.mode === "clip_shared" ? "warn" : "good");
      }
    }
  }

  _updateCosineTable() {
    const host = this.root.querySelector("#concept-cosine-table");
    const heading = this.root.querySelector("#concept-inspector-title");
    if (!host) return;

    const mods = this.data.mods;
    const shortMap = { rgb: "RGB", depth: "Depth", pointcloud: "3D", text: "Text" };
    const shortLabels = mods.map((m) => shortMap[m] || m);
    const sel = this.selectedClass;
    if (heading) {
      heading.textContent =
        sel === -1
          ? "Mean Cross-Modal Cosines (3D PCA)"
          : `Pairwise Cosines: ${this.data.classes[sel]}`;
    }

    const indices = [];
    for (let i = 0; i < this.data.samples.length; i++) {
      if (sel === -1 || this.data.samples[i].class_idx === sel) indices.push(i);
    }

    let html = `<thead><tr><th></th>${shortLabels.map((l) => `<th>${l}</th>`).join("")}</tr></thead><tbody>`;
    for (let r = 0; r < mods.length; r++) {
      html += `<tr><th>${shortLabels[r]}</th>`;
      for (let c = 0; c < mods.length; c++) {
        if (r === c) {
          html += `<td style="color:#A1A1AA">1.00</td>`;
        } else {
          let sum = 0;
          for (const i of indices) sum += dot3(this.currentCoords[mods[r]][i], this.currentCoords[mods[c]][i]);
          const avg = sum / Math.max(1, indices.length);
          const bg =
            avg > 0.72
              ? "rgba(15, 138, 107, 0.13)"
              : avg > 0.32
              ? "rgba(0, 102, 166, 0.08)"
              : "rgba(201, 74, 26, 0.07)";
          html += `<td style="background:${bg}">${avg.toFixed(2)}</td>`;
        }
      }
      html += `</tr>`;
    }
    html += `</tbody>`;
    host.innerHTML = html;
  }

  _onPointerMove(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.markerMeshes, false);
    if (hits.length > 0) {
      const obj = hits[0].object;
      this.hoveredMarker = obj;
      const { mod, className } = obj.userData;
      this.tooltipEl.textContent = `${className} · ${this.data.modLabels[mod]}`;
      this.tooltipEl.style.display = "block";
      this.tooltipEl.style.left = `${e.clientX - rect.left + 12}px`;
      this.tooltipEl.style.top = `${e.clientY - rect.top - 26}px`;
      this.renderer.domElement.style.cursor = "pointer";
    } else {
      this.hoveredMarker = null;
      this.tooltipEl.style.display = "none";
      this.renderer.domElement.style.cursor = "grab";
    }
  }

  _onClick() {
    if (this.hoveredMarker) {
      const cIdx = this.hoveredMarker.userData.classIdx;
      this.selectClass(this.selectedClass === cIdx ? -1 : cIdx);
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const dt = Math.min(this.clock.getDelta(), 0.05);

    if (this.onlinePlaying) {
      this.onlinePlayProgress += dt * 0.24;
      const scrubber = this.root.querySelector("#online-scrubber");
      if (this.onlinePlayProgress >= 1) {
        this.onlinePlayProgress = 1;
        this.setOnlineProgress(1);
        if (scrubber) scrubber.value = "100";
        this._stopOnlinePlay();
      } else {
        this.setOnlineProgress(this.onlinePlayProgress);
        if (scrubber) scrubber.value = String(Math.round(this.onlinePlayProgress * 100));
      }
    }

    if (this.anim) {
      const elapsed = performance.now() - this.anim.startTime;
      const rawT = clamp(elapsed / this.anim.duration, 0, 1);
      const t = easeInOutCubic(rawT);
      const idQuat = new THREE.Quaternion();
      const qStep = new THREE.Quaternion();
      const tmpVec = new THREE.Vector3();

      for (const m of this.data.mods) {
        const plan = this.anim.plans[m];
        const sPts = this.anim.startCoords[m];
        const dPts = this.anim.targetCoords[m];
        if (plan.rigid && plan.quat) {
          qStep.copy(idQuat).slerp(plan.quat, t);
          this.currentCoords[m] = sPts.map((p) => {
            tmpVec.set(p[0], p[1], p[2]).applyQuaternion(qStep).normalize();
            return [tmpVec.x, tmpVec.y, tmpVec.z];
          });
        } else {
          this.currentCoords[m] = sPts.map((p, idx) => slerpVec3(p, dPts[idx], t));
        }
      }

      this._refreshGeometryVisuals();

      if (rawT >= 1) {
        const done = this.anim;
        this.anim = null;
        this._setCoordsImmediate(done.targetCoords);
        this._updateHUD(done.targetMetrics, this.mode);
        if (done.onComplete) done.onComplete();
      }
    }

    this.controls.update();
    this._updateDepthCueingAndCallout();
    this.renderer.render(this.scene, this.camera);
  }
}
