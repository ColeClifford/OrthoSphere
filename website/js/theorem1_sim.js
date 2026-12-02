/**
 * Live Theorem 1 Speed-Limit Simulator (Tufte Editorial Styling)
 * Executes the exact rank-1 delta rule + 1-step cubic Newton-Schulz matrix recursion
 * in R^{d x d} (d = 6) with exact Jacobi singular values over 200 steps.
 */

const D = 6;
const STEPS = 200;
const CRIT_A = 1 / 9;
const BAND_FLOOR_CRIT = 11 / 16; // 0.6875

function mulberry32(seed) {
  let s = seed >>> 0;
  return function () {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomUnitVec(rng, d) {
  const v = new Float64Array(d);
  let n2 = 0;
  for (let i = 0; i < d; i++) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    v[i] = g;
    n2 += g * g;
  }
  const inv = 1 / Math.sqrt(n2 || 1);
  for (let i = 0; i < d; i++) v[i] *= inv;
  return v;
}

function identityMat(d) {
  const M = new Float64Array(d * d);
  for (let i = 0; i < d; i++) M[i * d + i] = 1;
  return M;
}

function matMul(A, B, d) {
  const C = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let k = 0; k < d; k++) {
      const aik = A[i * d + k];
      for (let j = 0; j < d; j++) C[i * d + j] += aik * B[k * d + j];
    }
  }
  return C;
}

function matTransposeMulSelf(A, d) {
  const G = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let j = i; j < d; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) s += A[k * d + i] * A[k * d + j];
      G[i * d + j] = s;
      G[j * d + i] = s;
    }
  }
  return G;
}

function matVec(A, x, d) {
  const y = new Float64Array(d);
  for (let i = 0; i < d; i++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += A[i * d + j] * x[j];
    y[i] = s;
  }
  return y;
}

function symmetricEigenvalues(symMat, d) {
  const A = new Float64Array(symMat);
  for (let sweep = 0; sweep < 18; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < d; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = A[p * d + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-13) continue;
        const app = A[p * d + p];
        const aqq = A[q * d + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p * d + p] = app - t * apq;
        A[q * d + q] = aqq + t * apq;
        A[p * d + q] = 0;
        A[q * d + p] = 0;

        for (let r = 0; r < d; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * d + p];
          const arq = A[r * d + q];
          A[r * d + p] = c * arp - s * arq;
          A[p * d + r] = A[r * d + p];
          A[r * d + q] = s * arp + c * arq;
          A[q * d + r] = A[r * d + q];
        }
      }
    }
    if (maxOff < 1e-12) break;
  }
  const eigs = new Float64Array(d);
  for (let i = 0; i < d; i++) eigs[i] = Math.max(0, A[i * d + i]);
  return eigs;
}

function singularValuesAndOrthoErr(R, d) {
  const G = matTransposeMulSelf(R, d);
  let frobErrSq = 0;
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < d; j++) {
      const diff = G[i * d + j] - (i === j ? 1 : 0);
      frobErrSq += diff * diff;
    }
  }
  const eigs = symmetricEigenvalues(G, d);
  let sMin = Infinity;
  let sMax = 0;
  for (let i = 0; i < d; i++) {
    const sv = Math.sqrt(eigs[i]);
    if (sv < sMin) sMin = sv;
    if (sv > sMax) sMax = sv;
  }
  return { sMin, sMax, orthoErr: frobErrSq };
}

function theorem1Band(a) {
  if (a <= 0) return { valid: true, delta: 0, eps: 0, floor: 1 };
  if (a > CRIT_A + 1e-9) return { valid: false, delta: null, eps: null, floor: null };
  const clampedA = Math.min(a, CRIT_A);
  const disc = Math.max(0, (1 - 9 * clampedA) / (1 - clampedA));
  const delta = (1 - Math.sqrt(disc)) / 2;
  const eps = 0.5 * delta * delta * (3 - delta);
  return { valid: true, delta, eps, floor: 1 - eps };
}

function runSimulation({ eta, phi, beta, regime }) {
  const a = eta / (1 + phi);
  let R = identityMat(D);
  const rng = mulberry32(2026);

  const sMinArr = new Float64Array(STEPS + 1);
  const sMaxArr = new Float64Array(STEPS + 1);
  const signedArr = new Float64Array(STEPS + 1);
  const errArr = new Float64Array(STEPS + 1);

  sMinArr[0] = 1.0;
  sMaxArr[0] = 1.0;
  signedArr[0] = 1.0;
  errArr[0] = 0.0;

  let divergedAt = -1;
  let signFlipAt = -1;

  const e0 = new Float64Array(D);
  e0[0] = 1.0;
  const negE0 = new Float64Array(D);
  negE0[0] = -1.0;

  for (let t = 1; t <= STEPS; t++) {
    if (divergedAt !== -1) {
      sMinArr[t] = NaN;
      sMaxArr[t] = NaN;
      signedArr[t] = NaN;
      errArr[t] = NaN;
      continue;
    }

    const x = regime === "adversarial" ? e0 : randomUnitVec(rng, D);
    const mu = regime === "adversarial" ? negE0 : randomUnitVec(rng, D);

    const y = matVec(R, x, D);
    const Rtilde = new Float64Array(R);
    for (let i = 0; i < D; i++) {
      const diff = mu[i] - y[i];
      for (let j = 0; j < D; j++) Rtilde[i * D + j] += a * diff * x[j];
    }

    let Rnext;
    if (beta === 0) {
      Rnext = Rtilde;
    } else {
      const G = matTransposeMulSelf(Rtilde, D);
      const RG = matMul(Rtilde, G, D);
      Rnext = new Float64Array(D * D);
      for (let i = 0; i < D * D; i++) {
        Rnext[i] = (1 + beta) * Rtilde[i] - beta * RG[i];
      }
    }

    let maxAbs = 0;
    for (let i = 0; i < D * D; i++) {
      const av = Math.abs(Rnext[i]);
      if (!Number.isFinite(av) || av > 1e5) {
        maxAbs = Infinity;
        break;
      }
      if (av > maxAbs) maxAbs = av;
    }

    if (!Number.isFinite(maxAbs)) {
      divergedAt = t;
      sMinArr[t] = NaN;
      sMaxArr[t] = NaN;
      signedArr[t] = NaN;
      errArr[t] = NaN;
      continue;
    }

    R = Rnext;
    const { sMin, sMax, orthoErr } = singularValuesAndOrthoErr(R, D);
    const signed0 = R[0];
    if (regime === "adversarial" && signFlipAt === -1 && signed0 <= 0) {
      signFlipAt = t;
    }

    sMinArr[t] = sMin;
    sMaxArr[t] = sMax;
    signedArr[t] = signed0;
    errArr[t] = orthoErr;
  }

  return {
    eta,
    phi,
    beta,
    a,
    regime,
    band: theorem1Band(a),
    sMinArr,
    sMaxArr,
    signedArr,
    errArr,
    divergedAt,
    signFlipAt,
  };
}

function spreadDirectLabels(items, minY, maxY, minGap = 14) {
  items.sort((a, b) => a.y - b.y);
  for (let pass = 0; pass < 5; pass++) {
    for (let i = 1; i < items.length; i++) {
      if (items[i].y - items[i - 1].y < minGap) items[i].y = items[i - 1].y + minGap;
    }
    if (items.length && items[items.length - 1].y > maxY) {
      items[items.length - 1].y = maxY;
      for (let i = items.length - 2; i >= 0; i--) {
        if (items[i + 1].y - items[i].y < minGap) items[i].y = items[i + 1].y - minGap;
      }
    }
    if (items.length && items[0].y < minY) items[0].y = minY;
  }
  return items;
}

const PRESETS = {
  safe: { eta: 0.12, phi: 0.50, beta: 0.50, regime: "adversarial" },
  boundary: { eta: 1 / 6, phi: 0.50, beta: 0.50, regime: "adversarial" },
  blowup: { eta: 0.1725, phi: 0.50, beta: 0.50, regime: "adversarial" },
  no_ortho: { eta: 0.12, phi: 0.50, beta: 0.00, regime: "adversarial" },
};

export class Theorem1Simulator {
  constructor(rootEl) {
    this.root = rootEl;
    this.state = { ...PRESETS.safe };
    this.hoverStep = -1;
    this.result = null;

    this.svCanvas = rootEl.querySelector("#sim-canvas-sv");
    this.errCanvas = rootEl.querySelector("#sim-canvas-err");
  }

  init() {
    this._bindControls();

    const qPreset = new URLSearchParams(window.location.search).get("sim");
    if (qPreset && PRESETS[qPreset]) {
      this._applyPreset(qPreset);
    } else {
      this.update();
    }

    const ro = new ResizeObserver(() => this._renderCharts());
    if (this.svCanvas) ro.observe(this.svCanvas);
    if (this.errCanvas) ro.observe(this.errCanvas);
  }

  _applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    this.state = { ...p };
    this.root.querySelector("#sim-eta").value = String(p.eta);
    this.root.querySelector("#sim-phi").value = String(p.phi);
    this.root.querySelector("#sim-beta").value = String(p.beta);
    this.root.querySelectorAll(".quiet-btn[data-preset]").forEach((b) =>
      b.classList.toggle("active", b.dataset.preset === key)
    );
    this.root.querySelectorAll(".tab-btn[data-regime]").forEach((b) =>
      b.classList.toggle("active", b.dataset.regime === p.regime)
    );
    this.update();
  }

  _bindControls() {
    const etaIn = this.root.querySelector("#sim-eta");
    const phiIn = this.root.querySelector("#sim-phi");
    const betaIn = this.root.querySelector("#sim-beta");
    const regimeBtns = this.root.querySelectorAll(".tab-btn[data-regime]");
    const presetBtns = this.root.querySelectorAll(".quiet-btn[data-preset]");

    const clearPresetActive = () =>
      presetBtns.forEach((b) => b.classList.remove("active"));

    etaIn.addEventListener("input", () => {
      clearPresetActive();
      this.state.eta = Number(etaIn.value);
      this.update();
    });
    phiIn.addEventListener("input", () => {
      clearPresetActive();
      this.state.phi = Number(phiIn.value);
      this.update();
    });
    betaIn.addEventListener("input", () => {
      clearPresetActive();
      this.state.beta = Number(betaIn.value);
      this.update();
    });

    regimeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        regimeBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.state.regime = btn.dataset.regime;
        this.update();
      });
    });

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => this._applyPreset(btn.dataset.preset));
    });

    const attachHover = (canvas, padL, padR) => {
      canvas.addEventListener("pointermove", (e) => {
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const frac = (x - padL) / Math.max(1, rect.width - padL - padR);
        this.hoverStep = frac >= 0 && frac <= 1 ? Math.round(frac * STEPS) : -1;
        this._renderCharts();
        this._updateHoverReadout();
      });
      canvas.addEventListener("pointerleave", () => {
        this.hoverStep = -1;
        this._renderCharts();
        this._updateHoverReadout();
      });
    };
    attachHover(this.svCanvas, 46, 98);
    attachHover(this.errCanvas, 52, 92);
  }

  update() {
    this.result = runSimulation(this.state);
    this._updateReadouts();
    this._renderCharts();
    this._updateHoverReadout();
  }

  _updateReadouts() {
    const r = this.result;
    this.root.querySelector("#sim-eta-val").textContent = r.eta.toFixed(4);
    this.root.querySelector("#sim-phi-val").textContent = r.phi.toFixed(2);
    this.root.querySelector("#sim-beta-val").textContent = r.beta.toFixed(2);

    const aValEl = this.root.querySelector("#sim-a-val");
    const pillEl = this.root.querySelector("#sim-status-pill");
    const floorEl = this.root.querySelector("#sim-band-val");
    const meterFill = this.root.querySelector("#sim-meter-fill");

    aValEl.textContent = r.a.toFixed(4);

    // Update speed-limit meter bar (track spans a in [0, 0.25]; tick sits at 1/9 = 44.44%)
    if (meterFill) {
      const pct = Math.max(2, Math.min(100, (r.a / 0.25) * 100));
      meterFill.style.width = `${pct.toFixed(1)}%`;
      meterFill.style.background =
        r.beta === 0 || r.a > CRIT_A + 0.0005
          ? "#C94A1A"
          : Math.abs(r.a - CRIT_A) <= 0.0005
          ? "#D98A00"
          : "#0F8A6B";
    }

    if (r.beta === 0) {
      pillEl.className = "status-tag blowup";
      pillEl.textContent = "No matrix snap (β = 0)";
      floorEl.textContent = "Unprotected";
    } else if (r.beta > 0.501) {
      pillEl.className = "status-tag boundary";
      pillEl.textContent = r.divergedAt !== -1 ? `Diverged @ t=${r.divergedAt}` : "Over-relaxed (β > 0.5)";
      floorEl.textContent = "Outside β=0.5";
    } else if (r.a <= CRIT_A - 0.0005 && Math.abs(r.beta - 0.5) < 0.01) {
      pillEl.className = "status-tag safe";
      pillEl.textContent = "Safe basin (a < 1/9)";
      floorEl.textContent = `Band [${r.band.floor.toFixed(4)}, 1]`;
    } else if (Math.abs(r.a - CRIT_A) <= 0.0005 && Math.abs(r.beta - 0.5) < 0.01) {
      pillEl.className = "status-tag boundary";
      pillEl.textContent = "Exact speed limit (a = 1/9)";
      floorEl.textContent = "Band [11/16, 1]";
    } else if (r.a > CRIT_A + 0.0005) {
      pillEl.className = "status-tag blowup";
      pillEl.textContent =
        r.signFlipAt !== -1
          ? `Torn apart @ t=${r.signFlipAt}`
          : r.divergedAt !== -1
          ? `Blowup @ t=${r.divergedAt}`
          : "Exceeds limit (a > 1/9)";
      floorEl.textContent = "No safe band";
    } else {
      pillEl.className = "status-tag safe";
      pillEl.textContent = `Sub-critical (β=${r.beta.toFixed(2)})`;
      floorEl.textContent = r.band.valid ? `Ref ≥ ${r.band.floor.toFixed(3)}` : "—";
    }
  }

  _updateHoverReadout() {
    const el = this.root.querySelector("#sim-hover-readout");
    if (!el || !this.result) return;
    const r = this.result;
    const t = this.hoverStep >= 0 ? this.hoverStep : STEPS;
    const smin = r.sMinArr[t];
    const smax = r.sMaxArr[t];
    const err = r.errArr[t];
    const prefix = this.hoverStep >= 0 ? `Step t = ${t}` : `Step t = ${STEPS}`;
    if (!Number.isFinite(smin)) {
      el.textContent = `${prefix} · Diverged numerically`;
    } else {
      const signedNote =
        r.regime === "adversarial" ? ` · signed s(x₀) = ${r.signedArr[t].toFixed(4)}` : "";
      el.textContent = `${prefix} · σ_min = ${smin.toFixed(4)} · σ_max = ${smax.toFixed(4)}${signedNote} · ‖RᵀR−I‖²_F = ${err < 1e-3 ? err.toExponential(2) : err.toFixed(4)}`;
    }
  }

  _prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 440;
    const h = canvas.clientHeight || 270;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  _renderCharts() {
    if (!this.result) return;
    this._drawSingularValuePlot();
    this._drawOrthoErrorPlot();
  }

  _drawSingularValuePlot() {
    const { ctx, w, h } = this._prepCanvas(this.svCanvas);
    const r = this.result;
    const pad = { l: 46, r: 98, t: 18, b: 34 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const yMin = r.regime === "adversarial" ? -1.15 : 0.0;
    const yMax = 1.2;
    const xOf = (t) => pad.l + (t / STEPS) * pw;
    const yOf = (v) => pad.t + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * ph;

    ctx.clearRect(0, 0, w, h);

    // Safe invariant band [11/16, 1]
    const y1 = yOf(1.0);
    const yCrit = yOf(BAND_FLOOR_CRIT);
    ctx.fillStyle = "rgba(15, 138, 107, 0.08)";
    ctx.fillRect(pad.l, y1, pw, yCrit - y1);

    if (r.band.valid && Math.abs(r.beta - 0.5) < 0.05) {
      ctx.fillStyle = "rgba(0, 102, 166, 0.10)";
      ctx.fillRect(pad.l, y1, pw, yOf(r.band.floor) - y1);
    }

    // Tufte horizontal-only hairlines
    ctx.strokeStyle = "#ECEAE4";
    ctx.lineWidth = 1;
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.fillStyle = "#737373";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    const yTicks = r.regime === "adversarial" ? [-1, -0.5, 0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1.0];
    for (const tv of yTicks) {
      const y = yOf(tv);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(tv.toFixed(tv % 1 === 0 ? 1 : 2), pad.l - 7, y);
    }

    if (yMin < 0) {
      ctx.save();
      ctx.strokeStyle = "rgba(201, 74, 26, 0.35)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.l, yOf(0));
      ctx.lineTo(w - pad.r, yOf(0));
      ctx.stroke();
      ctx.restore();
    }

    // Dashed 11/16 floor line
    ctx.save();
    ctx.strokeStyle = "#0F8A6B";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.l, yCrit);
    ctx.lineTo(w - pad.r, yCrit);
    ctx.stroke();
    ctx.restore();

    // Minimal Tufte baseline axes
    ctx.strokeStyle = "#CCC9BE";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, h - pad.b);
    ctx.lineTo(w - pad.r, h - pad.b);
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = "#737373";
    for (let t = 0; t <= STEPS; t += 50) ctx.fillText(String(t), xOf(t), h - pad.b + 6);
    ctx.fillText("Step t", pad.l + pw / 2, h - 13);

    const strokeSeries = (arr, color, width, dash = []) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      let started = false;
      for (let t = 0; t <= STEPS; t++) {
        const v = arr[t];
        if (!Number.isFinite(v)) break;
        const x = xOf(t);
        const y = yOf(v);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };

    strokeSeries(r.sMaxArr, "#8E96A4", 1.6, [4, 3]);
    strokeSeries(r.sMinArr, "#0066A6", 2.3);
    if (r.regime === "adversarial") {
      strokeSeries(r.signedArr, "#C94A1A", 1.9);
    }

    if (r.signFlipAt !== -1) {
      const xf = xOf(r.signFlipAt);
      ctx.save();
      ctx.strokeStyle = "#C94A1A";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(xf, pad.t);
      ctx.lineTo(xf, h - pad.b);
      ctx.stroke();
      ctx.fillStyle = "#C94A1A";
      ctx.textAlign = xf > w - pad.r - 85 ? "right" : "left";
      ctx.textBaseline = "top";
      ctx.fillText(`Flip @ t=${r.signFlipAt}`, xf + (xf > w - pad.r - 85 ? -5 : 5), pad.t + 2);
      ctx.restore();
    }

    // Tufte direct end-of-curve labels (collision-free)
    const lastIdx = r.divergedAt !== -1 ? Math.max(0, r.divergedAt - 1) : STEPS;
    const directLabels = [
      { label: "σ_max", y: yOf(r.sMaxArr[lastIdx]), color: "#646A75" },
      { label: "σ_min", y: yOf(r.sMinArr[lastIdx]), color: "#0066A6" },
      { label: "Floor 11/16", y: yCrit, color: "#0F8A6B" },
    ];
    if (r.regime === "adversarial") {
      directLabels.push({ label: "signed s(x₀)", y: yOf(r.signedArr[lastIdx]), color: "#C94A1A" });
    }
    spreadDirectLabels(directLabels, pad.t + 8, h - pad.b - 6, 14);
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const dl of directLabels) {
      ctx.fillStyle = dl.color;
      ctx.fillText(dl.label, w - pad.r + 7, dl.y);
    }

    if (this.hoverStep >= 0 && Number.isFinite(r.sMinArr[this.hoverStep])) {
      const hx = xOf(this.hoverStep);
      ctx.save();
      ctx.strokeStyle = "rgba(26,26,26,0.28)";
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, h - pad.b);
      ctx.stroke();
      ctx.fillStyle = "#0066A6";
      ctx.beginPath();
      ctx.arc(hx, yOf(r.sMinArr[this.hoverStep]), 3.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  _drawOrthoErrorPlot() {
    const { ctx, w, h } = this._prepCanvas(this.errCanvas);
    const r = this.result;
    const pad = { l: 52, r: 92, t: 18, b: 34 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const minExp = -8;
    const maxExp = 2;
    const xOf = (t) => pad.l + (t / STEPS) * pw;
    const yOfErr = (val) => {
      const clamped = Math.max(Math.pow(10, minExp), Math.min(Math.pow(10, maxExp), val));
      return pad.t + ((maxExp - Math.log10(clamped)) / (maxExp - minExp)) * ph;
    };

    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "#ECEAE4";
    ctx.lineWidth = 1;
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.fillStyle = "#737373";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let exp = minExp; exp <= maxExp; exp += 2) {
      const y = yOfErr(Math.pow(10, exp));
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(`1e${exp}`, pad.l - 7, y);
    }

    const directLabels = [];
    if (r.band.valid && Math.abs(r.beta - 0.5) < 0.05 && r.band.eps > 0) {
      const isAdv = r.regime === "adversarial";
      const thmBound = isAdv ? 4 * r.band.eps * r.band.eps : 4 * D * r.band.eps * r.band.eps;
      const yb = yOfErr(thmBound);
      ctx.save();
      ctx.strokeStyle = "#0F8A6B";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(pad.l, yb);
      ctx.lineTo(w - pad.r, yb);
      ctx.stroke();
      ctx.restore();
      directLabels.push({
        label: isAdv ? `Bound 4ε*²` : `Bound 4dε*²`,
        y: yb,
        color: "#0F8A6B",
      });
    }

    ctx.strokeStyle = "#CCC9BE";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, h - pad.b);
    ctx.lineTo(w - pad.r, h - pad.b);
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = "#737373";
    for (let t = 0; t <= STEPS; t += 50) ctx.fillText(String(t), xOf(t), h - pad.b + 6);
    ctx.fillText("Step t (log₁₀ Stiefel Error)", pad.l + pw / 2, h - 13);

    const curveCol = r.beta === 0 || r.a > CRIT_A + 0.0005 ? "#C94A1A" : "#0066A6";
    ctx.save();
    ctx.strokeStyle = curveCol;
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    let started = false;
    let lastValidErr = 1e-8;
    for (let t = 1; t <= STEPS; t++) {
      const v = r.errArr[t];
      if (!Number.isFinite(v)) break;
      lastValidErr = v;
      const x = xOf(t);
      const y = yOfErr(v);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();

    directLabels.push({ label: "‖RᵀR−I‖²_F", y: yOfErr(lastValidErr), color: curveCol });
    spreadDirectLabels(directLabels, pad.t + 8, h - pad.b - 6, 15);
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const dl of directLabels) {
      ctx.fillStyle = dl.color;
      ctx.fillText(dl.label, w - pad.r + 7, dl.y);
    }

    if (this.hoverStep >= 1 && Number.isFinite(r.errArr[this.hoverStep])) {
      const hx = xOf(this.hoverStep);
      const hy = yOfErr(r.errArr[this.hoverStep]);
      ctx.save();
      ctx.strokeStyle = "rgba(26,26,26,0.28)";
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, h - pad.b);
      ctx.stroke();
      ctx.fillStyle = curveCol;
      ctx.beginPath();
      ctx.arc(hx, hy, 3.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }
}
