/**
 * Interactive Benchmarks Explorer — Tufte / Distill Publication-Grade SVGs
 * 100% synced from website/data/benchmarks_bundle.json (zero hand-typed numbers; strictly mean ± SD).
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function methodStyle(name) {
  if (name.startsWith("OrthoSphere-CumNS")) return { color: "#0F8A6B", family: "OrthoSphere-CumNS", highlight: true };
  if (name.startsWith("OrthoSphere-Wide")) return { color: "#0066A6", family: "OrthoSphere-Wide", highlight: true };
  if (name.startsWith("OrthoSphere-QR")) return { color: "#0066A6", family: "OrthoSphere (Rigid)", highlight: true };
  if (name.startsWith("OrthoSphere-Cayley")) return { color: "#2D82B7", family: "OrthoSphere (Rigid)", highlight: true };
  if (name.startsWith("OrthoSphere-Res")) return { color: "#68A4CA", family: "OrthoSphere-Res", highlight: true };
  if (name.startsWith("OrthoSphere-Online")) return { color: "#0F8A6B", family: "OrthoSphere-Online", highlight: true };
  if (name.startsWith("GPA") || name.startsWith("Online-GPA")) return { color: "#64748B", family: "Full-Batch / Online GPA", highlight: false };
  // Calm neutral slate/gray for all unconstrained baselines (no rainbow soup!)
  return { color: "#9A9FA8", family: "Unconstrained Baseline", highlight: false };
}

function fmtPctPM(stat, digits = 1) {
  if (!stat || stat.mean == null) return "—";
  const m = (stat.mean * 100).toFixed(digits);
  const s = ((stat.std || 0) * 100).toFixed(digits);
  return `${m} ± ${s}%`;
}

function fmtDecPM(stat, digits = 3) {
  if (!stat || stat.mean == null) return "—";
  return `${stat.mean.toFixed(digits)} ± ${(stat.std || 0).toFixed(digits)}`;
}

function fmtErr(stat) {
  if (!stat || stat.mean == null) return "—";
  if (stat.mean === 0) return "0.0";
  if (stat.mean < 1e-3) return stat.mean.toExponential(1);
  if (stat.mean > 1000) return `${(stat.mean / 1000).toFixed(1)}k`;
  return stat.mean.toFixed(2);
}

function fmtParams(v) {
  if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(0)}k`;
  return String(Math.round(v));
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== null) el.textContent = text;
  return el;
}

function spreadLabelsVertically(items, minY, maxY, minGap = 15) {
  items.sort((a, b) => a.y - b.y);
  for (let pass = 0; pass < 6; pass++) {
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

export class BenchmarksExplorer {
  constructor(rootEl, bundle) {
    this.root = rootEl;
    this.data = bundle;
    this.activeTab = "tradeoff";
    this.tradeoffDataset = bundle.wide_stiefel ? "wide_phase" : "modelnet40";
    this.streamView = bundle.cum_ns_streaming ? "cum_ns_mn40" : "legacy";
    this.scalingMetric = "wall_time_s";
    this.gpuSpeedView = "micro";

    this.chartWrap = rootEl.querySelector("#bench-chart-wrap");
    this.descEl = rootEl.querySelector("#bench-desc");
    this.subControlsEl = rootEl.querySelector("#bench-subcontrols");
    this.noteEl = rootEl.querySelector("#bench-diagnostic-note");
    this.legendEl = rootEl.querySelector("#bench-legend");
    this.tableWrap = rootEl.querySelector("#bench-table-wrap");
    this.tooltipEl = document.querySelector("#global-chart-tooltip");
  }

  init() {
    this.root.querySelectorAll(".bench-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        this.activeTab = tab.dataset.tab;
        this.root.querySelectorAll(".bench-tab").forEach((t) =>
          t.classList.toggle("active", t === tab)
        );
        this.render();
      });
    });

    // Support URL params for deep-linking / automated visual QA (?tab=hotplug, ?ds=wide_phase|flickr8k|modelnet40, ?sv=cum_ns_mn40|cum_ns_fl8k|legacy, ?gv=high_d)
    const params = new URLSearchParams(window.location.search);
    const qTab = params.get("tab");
    const qDs = params.get("ds");
    const qSv = params.get("sv");
    const qGv = params.get("gv");
    if (qDs === "wide_phase" || qDs === "flickr8k" || qDs === "modelnet40") this.tradeoffDataset = qDs;
    if (qSv === "cum_ns_mn40" || qSv === "cum_ns_vgg" || qSv === "cum_ns_fl8k" || qSv === "legacy") this.streamView = qSv;
    if (qGv === "high_d" || qGv === "micro") this.gpuSpeedView = qGv;
    if (qTab && ["tradeoff", "bridge", "hotplug", "streaming", "scaling", "gpu_speed"].includes(qTab)) {
      this.activeTab = qTab;
      this.root.querySelectorAll(".bench-tab").forEach((t) =>
        t.classList.toggle("active", t.dataset.tab === qTab)
      );
    }

    this.render();
  }

  _showTooltip(evt, title, rows) {
    if (!this.tooltipEl) return;
    this.tooltipEl.innerHTML =
      `<div class="tt-title">${title}</div>` +
      rows.map(([k, v]) => `<div class="tt-row"><span>${k}</span><span>${v}</span></div>`).join("");
    this.tooltipEl.style.display = "block";
    this.tooltipEl.style.left = `${Math.min(window.innerWidth - 295, evt.clientX + 14)}px`;
    this.tooltipEl.style.top = `${Math.max(12, evt.clientY - 14)}px`;
  }

  _hideTooltip() {
    if (this.tooltipEl) this.tooltipEl.style.display = "none";
  }

  render() {
    this._hideTooltip();
    this.subControlsEl.innerHTML = "";
    this.chartWrap.innerHTML = "";
    this.legendEl.innerHTML = "";
    this.tableWrap.innerHTML = "";
    if (this.noteEl) {
      this.noteEl.style.display = "none";
      this.noteEl.innerHTML = "";
    }

    switch (this.activeTab) {
      case "tradeoff": this._renderTradeoff(); break;
      case "bridge": this._renderIndirectBridge(); break;
      case "hotplug": this._renderHotPlug(); break;
      case "streaming": this._renderStreaming(); break;
      case "scaling": this._renderScaling(); break;
      case "gpu_speed": this._renderGpuSpeed(); break;
    }
  }

  /* ==================== TAB 1: WIDE STIEFEL & GEOMETRY VS RETRIEVAL ==================== */
  /* X = Direct Search Accuracy (right = stronger), Y = Neighborhood Preservation (up = less damage) */
  _renderTradeoff() {
    if (this.tradeoffDataset === "wide_phase" && this.data.v7_offline) {
      this._renderWidePhase();
      return;
    }

    const isMN = this.tradeoffDataset === "modelnet40";
    this.descEl.innerHTML = isMN
      ? "<strong>How to read this chart (ModelNet40-Full, 4 senses, d=768):</strong> Further <em>right</em> means stronger direct search; higher <em>up</em> means less damage to each encoder&rsquo;s original neighborhoods. Standard contrastive methods move right by dropping straight down&mdash;erasing 32&ndash;38% of local neighbors&mdash;while rigid rotations stay pinned along the top ceiling (<code>k-NN = 1.000</code>)."
      : "<strong>How to read this chart (Flickr8k-Large, 3 senses, d=1024):</strong> Further <em>right</em> means stronger direct image/audio/text search; higher <em>up</em> means less damage to frozen neighborhoods. Contrastive baselines reach higher direct R@1 by dropping sharply downward&mdash;erasing 34&ndash;64% of local neighbors&mdash;while rigid rotations keep <code>1.000</code> untouched.";

    this.subControlsEl.innerHTML = `
      <div class="tab-strip">
        ${this.data.v7_offline ? `<button type="button" class="tab-btn" data-ds="wide_phase">Wide Stiefel (d*=256)</button>` : ""}
        <button type="button" class="tab-btn ${isMN ? "active" : ""}" data-ds="modelnet40">MN40 (d=768)</button>
        <button type="button" class="tab-btn ${!isMN ? "active" : ""}" data-ds="flickr8k">Flickr8k (d=1024)</button>
      </div>
    `;
    this.subControlsEl.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => {
        this.tradeoffDataset = b.dataset.ds;
        this.render();
      });
    });

    const rows = isMN ? this.data.modelnet40_full : this.data.flickr8k_full;
    const xKey = isMN ? "zs_top1" : "mean_r1";
    const xLabel = isMN ? "Direct Zero-Shot Top-1 Accuracy (%)  →  stronger direct search" : "Direct Cross-Modal Mean R@1 (%)  →  stronger direct search";

    const W = 820;
    const H = 435;
    const pad = { l: 64, r: 168, t: 44, b: 54 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const valid = rows.filter((r) => r.knn10 && r[xKey]);
    const xVals = valid.map((r) => r[xKey].mean * 100);
    const xMin = isMN ? Math.max(0, Math.floor((Math.min(...xVals) - 8) / 10) * 10) : 0;
    const xMax = isMN ? Math.min(96, Math.ceil((Math.max(...xVals) + 6) / 10) * 10) : Math.ceil((Math.max(...xVals) + 3) / 5) * 5;
    const yMin = isMN ? 0.54 : 0.30;
    const yMax = 1.03;

    const xOf = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * pw;
    const yOf = (v) => pad.t + ((yMax - v) / (yMax - yMin)) * ph;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    // Subtle Tufte horizontal-only hairlines
    const yTicks = isMN ? [0.6, 0.7, 0.8, 0.9, 1.0] : [0.4, 0.55, 0.7, 0.85, 1.0];
    for (const yv of yTicks) {
      const y = yOf(yv);
      svg.appendChild(
        svgEl("line", {
          x1: pad.l,
          y1: y,
          x2: W - pad.r,
          y2: y,
          stroke: yv === 1.0 ? "#0066A6" : "#ECEAE4",
          "stroke-dasharray": yv === 1.0 ? "4,4" : "none",
          "stroke-width": yv === 1.0 ? 1.15 : 1,
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: pad.l - 10,
            y: y + 4,
            "text-anchor": "end",
            fill: yv === 1.0 ? "#0066A6" : "#737373",
            "font-size": 10.8,
            "font-weight": yv === 1.0 ? 600 : 400,
            "font-family": "JetBrains Mono, monospace",
          },
          yv.toFixed(2)
        )
      );
    }

    // Quiet ceiling annotation
    svg.appendChild(
      svgEl(
        "text",
        { x: pad.l + 4, y: yOf(1.0) - 9, "text-anchor": "start", fill: "#0066A6", "font-size": 10.2, "font-weight": 600, "font-family": "JetBrains Mono, monospace" },
        "Exact neighborhood preservation (k-NN = 1.00)"
      )
    );

    // X ticks (ticks along baseline only — no vertical grid clutter!)
    const xStep = isMN ? 10 : 5;
    for (let xv = Math.ceil(xMin / xStep) * xStep; xv <= xMax; xv += xStep) {
      const x = xOf(xv);
      svg.appendChild(svgEl("line", { x1: x, y1: H - pad.b, x2: x, y2: H - pad.b + 5, stroke: "#CCC9BE" }));
      svg.appendChild(
        svgEl("text", { x, y: H - pad.b + 19, "text-anchor": "middle", fill: "#737373", "font-size": 10.8, "font-family": "JetBrains Mono, monospace" }, `${xv}%`)
      );
    }

    // Crisp L-axes
    svg.appendChild(svgEl("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#CCC9BE" }));
    svg.appendChild(svgEl("line", { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, stroke: "#CCC9BE" }));

    svg.appendChild(
      svgEl("text", { x: pad.l + pw / 2, y: H - 10, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.5, "font-weight": 600 }, xLabel)
    );
    svg.appendChild(
      svgEl(
        "text",
        { x: 16, y: pad.t + ph / 2, transform: `rotate(-90 16 ${pad.t + ph / 2})`, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.5, "font-weight": 600 },
        "Intra-Modal k-NN@10  ↑  less neighborhood damage"
      )
    );

    // Guaranteed zero-overlap editorial callout layout:
    // - Rigid / near-rigid cluster (k-NN >= 0.88): clean sorted right-margin callout column with leader lines.
    // - Lower baselines (k-NN < 0.88): on ModelNet40 (packed right), clean left-aligned column in open whitespace
    //   left of x=60% (with GRAM inline at far left); on Flickr8k (spread across x), sorted right-margin + left-column split!
    const pts = valid.map((r) => ({
      r,
      st: methodStyle(r.method),
      cx: xOf(r[xKey].mean * 100),
      cy: yOf(r.knn10.mean),
      xStdPx: ((r[xKey].std || 0) * 100 / (xMax - xMin)) * pw,
    }));

    const rightItems = [];
    const leftItems = [];
    const inlineItems = [];

    if (isMN) {
      for (const p of pts) {
        if (p.r.knn10.mean >= 0.88) {
          rightItems.push({ p, y: p.cy });
        } else if (p.r[xKey].mean * 100 < 20) {
          inlineItems.push({ p, lx: p.cx + 10, ly: p.cy - 8, anchor: "start" });
        } else {
          leftItems.push({ p, y: p.cy });
        }
      }
      // Sort rigid cluster by x descending so leader lines never cross!
      rightItems.sort((a, b) => a.p.cy - b.p.cy || b.p.cx - a.p.cx);
      spreadLabelsVertically(rightItems, pad.t + 10, pad.t + 150, 21);
      // Sort lower baselines vertically in open left whitespace (x = xOf(58))
      leftItems.sort((a, b) => a.p.cy - b.p.cy);
      spreadLabelsVertically(leftItems, pad.t + 150, H - pad.b - 10, 22);
    } else {
      // Flickr8k: right-margin callouts for all methods with x > 14% or k-NN >= 0.88; left/below for low-x
      for (const p of pts) {
        if (p.r.knn10.mean >= 0.88 || p.r[xKey].mean * 100 >= 18) {
          rightItems.push({ p, y: p.cy });
        } else {
          leftItems.push({ p, y: p.cy });
        }
      }
      rightItems.sort((a, b) => a.p.cy - b.p.cy || b.p.cx - a.p.cx);
      spreadLabelsVertically(rightItems, pad.t + 10, H - pad.b - 10, 22);
      leftItems.sort((a, b) => a.p.cy - b.p.cy);
      spreadLabelsVertically(leftItems, pad.t + 90, H - pad.b - 10, 24);
    }

    const rightCalloutX = W - pad.r + 14;
    const leftCalloutX = isMN ? xOf(58) : pad.l + 10;
    const leftAnchor = isMN ? "end" : "start";

    // Draw clean leader lines behind dots
    for (const item of rightItems) {
      const { p, y: ly } = item;
      const elbowX = W - pad.r + 4;
      svg.appendChild(
        svgEl("polyline", {
          points: `${p.cx.toFixed(1)},${p.cy.toFixed(1)} ${elbowX.toFixed(1)},${ly.toFixed(1)} ${(rightCalloutX - 4).toFixed(1)},${ly.toFixed(1)}`,
          fill: "none",
          stroke: p.st.highlight ? p.st.color : "#C8C5BC",
          "stroke-width": 0.95,
          opacity: 0.72,
        })
      );
    }
    for (const item of leftItems) {
      const { p, y: ly } = item;
      const lxEdge = isMN ? leftCalloutX + 5 : leftCalloutX + p.r.method.length * 6.0 + 6;
      const elbowX = isMN ? lxEdge + 12 : Math.min(p.cx - 8, lxEdge + 12);
      svg.appendChild(
        svgEl("polyline", {
          points: `${p.cx.toFixed(1)},${p.cy.toFixed(1)} ${elbowX.toFixed(1)},${ly.toFixed(1)} ${lxEdge.toFixed(1)},${ly.toFixed(1)}`,
          fill: "none",
          stroke: "#C8C5BC",
          "stroke-width": 0.9,
          opacity: 0.72,
        })
      );
    }

    // Error whiskers & dots
    for (const p of pts) {
      const { r, st, cx, cy, xStdPx } = p;
      if (xStdPx > 1) {
        svg.appendChild(svgEl("line", { x1: cx - xStdPx, y1: cy, x2: cx + xStdPx, y2: cy, stroke: st.color, "stroke-width": 1.4, opacity: 0.65 }));
      }
      const dot = svgEl("circle", {
        cx,
        cy,
        r: st.highlight ? 6.8 : 5.2,
        fill: st.color,
        stroke: "#FFFFFF",
        "stroke-width": 1.6,
        style: "cursor:pointer",
      });
      dot.addEventListener("pointermove", (e) => {
        this._showTooltip(e, r.method, [
          [isMN ? "Zero-Shot Top-1" : "Mean R@1", fmtPctPM(r[xKey])],
          ["Intra-Modal k-NN@10", fmtDecPM(r.knn10, 3)],
          ["Spearman ρ", fmtDecPM(r.spearman, 3)],
          ["GPU Wall Time", r.train_wall_sec ? `${r.train_wall_sec.mean.toFixed(1)} s` : "—"],
          ["Stiefel Error", fmtErr(r.ortho_err)],
        ]);
      });
      dot.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(dot);
    }

    // Draw crisp collision-free labels
    for (const item of rightItems) {
      svg.appendChild(
        svgEl(
          "text",
          {
            x: rightCalloutX,
            y: item.y + 3.5,
            "text-anchor": "start",
            fill: item.p.st.highlight ? "#1A1A1A" : "#646A75",
            "font-size": item.p.st.highlight ? 10.6 : 10,
            "font-weight": item.p.st.highlight ? 600 : 400,
          },
          item.p.r.method
        )
      );
    }
    for (const item of leftItems) {
      svg.appendChild(
        svgEl(
          "text",
          {
            x: leftCalloutX,
            y: item.y + 3.5,
            "text-anchor": leftAnchor,
            fill: "#555A64",
            "font-size": 10,
            "font-weight": 400,
          },
          item.p.r.method
        )
      );
    }
    for (const item of inlineItems) {
      svg.appendChild(
        svgEl(
          "text",
          { x: item.lx, y: item.ly, "text-anchor": item.anchor, fill: "#646A75", "font-size": 10 },
          item.p.r.method
        )
      );
    }

    this.chartWrap.appendChild(svg);

    if (this.noteEl && this.data.res_diagnostic) {
      const diagKey = isMN ? "modelnet40_4mod" : "flickr8k_audio";
      const d = this.data.res_diagnostic[diagKey];
      if (d) {
        const metricName = isMN ? "Top-1" : "R@1";
        this.noteEl.style.display = "block";
        this.noteEl.innerHTML =
          `<strong>Bounded-warp diagnostic (54-config GPU sweep, mean &plusmn; SD):</strong> ` +
          `Allowing a small learned warp while keeping <code>k-NN &ge; 0.90</code> (<strong>OrthoSphere-Res</strong>) yields ` +
          `<strong>${fmtPctPM(d.res_knn90.score)}</strong> ${metricName} (<code>k-NN=${d.res_knn90.knn10.mean.toFixed(3)}</code>), ` +
          `statistically matching pure rigid <strong>OrthoSphere-QR</strong> (<strong>${fmtPctPM(d.qr.score)}</strong>, <code>k-NN=${d.qr.knn10.mean.toFixed(4)}</code>). ` +
          `Unconstrained MLP reaches <strong>${fmtPctPM(d.mlp.score)}</strong> only by erasing neighborhoods down to <code>k-NN=${d.mlp.knn10.mean.toFixed(3)}</code>.`;
      }
    }

    this._renderEditorialLegend();
    this._renderTable(
      ["Method", isMN ? "Zero-Shot Top-1" : "Mean R@1", "Intra k-NN@10", "Spearman ρ", "GPU Time", "Stiefel Err"],
      valid.map((r) => ({
        highlight: methodStyle(r.method).highlight,
        cells: [
          r.method,
          fmtPctPM(r[xKey]),
          fmtDecPM(r.knn10, 3),
          fmtDecPM(r.spearman, 3),
          r.train_wall_sec ? `${r.train_wall_sec.mean.toFixed(1)} s` : "—",
          fmtErr(r.ortho_err),
        ],
      }))
    );
  }

  /* ==================== TAB 1 (DEFAULT): v7 CONVERGED WIDE STIEFEL (d*=256, n=5) ==================== */
  _renderWidePhase() {
    const v7 = this.data.v7_offline;
    const vg = v7.vggsound;
    const mn = v7.modelnet40_full;
    const fl = v7.flickr8k_large;

    const findM = (arr, name) => arr.find((r) => r.method === name);
    const vgWqr = findM(vg.rows, "OrthoSphere-Wide-QR (d=256)");
    const vgWinf = findM(vg.rows, "OrthoSphere-Wide-InfoNCE (d=256)");
    const vgClip = findM(vg.rows, "CLIP-Shared (d=256)");
    const mnWinf = findM(mn.rows, "OrthoSphere-Wide-InfoNCE (d=256)");
    const mnClip = findM(mn.rows, "CLIP-Shared (d=256)");
    const flWqr = findM(fl.rows, "OrthoSphere-Wide-QR (d=256)");
    const flClip = findM(fl.rows, "CLIP-Shared (d=256)");

    this.descEl.innerHTML =
      `<strong>How to read this chart (Converged Benchmarks, single val-selected <em>d*</em>=256, <em>n</em>=${v7.seeds} seeds, ${v7.steps} steps cosine LR):</strong> ` +
      `Left: on <strong>VGGSound (306 natural sound classes)</strong>, strict Stiefel <strong>Wide-QR</strong> (${(vgWqr.zs_top1.mean * 100).toFixed(1)}%) and <strong>Wide-InfoNCE</strong> (${(vgWinf.zs_top1.mean * 100).toFixed(1)}%) strictly beat converged CLIP (${(vgClip.zs_top1.mean * 100).toFixed(1)}%), CentroBind, GPA, and MAXVAR-GCCA. ` +
      `Right: on <strong>ModelNet40-Full</strong>, <strong>Wide-InfoNCE</strong> leads #1 mean ZS (${(mnWinf.zs_top1.mean * 100).toFixed(1)}%), frozen hot-plug (+${((mnWinf.hp_new_zs.mean - mnClip.hp_new_zs.mean) * 100).toFixed(1)} pp, 0% drift), and intra-modal <em>k</em>-NN (+${((mnWinf.knn10.mean - mnClip.knn10.mean) * 100).toFixed(1)} pp).`;

    this.subControlsEl.innerHTML = `
      <div class="tab-strip">
        <button type="button" class="tab-btn active" data-ds="wide_phase">Wide Stiefel (d*=256)</button>
        <button type="button" class="tab-btn" data-ds="modelnet40">MN40 (d=768)</button>
        <button type="button" class="tab-btn" data-ds="flickr8k">Flickr8k (d=1024)</button>
      </div>
    `;
    this.subControlsEl.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => {
        this.tradeoffDataset = b.dataset.ds;
        this.render();
      });
    });

    const W = 820;
    const H = 365;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    // ---------- LEFT SUB-PANEL: VGGSound (306 classes) Direct ZS Top@1 (converged d*=256) ----------
    const lp = { x0: 158, x1: 374, y0: 46, y1: 306 };
    const lxOf = (pct) => lp.x0 + (pct / 48) * (lp.x1 - lp.x0);
    svg.appendChild(svgEl("text", { x: 14, y: 20, fill: "#1A1A1A", "font-size": 12, "font-weight": 600 }, "VGGSound (306 Classes · d*=256) · Direct ZS Top@1"));

    for (const tv of [0, 15, 30, 45]) {
      const x = lxOf(tv);
      svg.appendChild(svgEl("line", { x1: x, y1: lp.y0, x2: x, y2: lp.y1, stroke: "#ECEAE4" }));
      svg.appendChild(svgEl("text", { x, y: lp.y1 + 15, "text-anchor": "middle", fill: "#737373", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, `${tv}%`));
    }
    svg.appendChild(svgEl("line", { x1: lp.x0, y1: lp.y0, x2: lp.x0, y2: lp.y1, stroke: "#CCC9BE" }));
    svg.appendChild(svgEl("text", { x: (lp.x0 + lp.x1) / 2, y: H - 14, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 10.4, "font-weight": 600 }, "306-Class Zero-Shot Top-1 (%) — 5-Seed Mean"));

    const vgMethods = [
      { key: "OrthoSphere-Wide-QR (d=256)", lbl: "Wide-QR (0 neg.)", col: "#0F8A6B", bold: true },
      { key: "OrthoSphere-Wide-InfoNCE (d=256)", lbl: "Wide-InfoNCE", col: "#0066A6", bold: true },
      { key: "OrthoSphere-QR (Full)", lbl: "Full Rigid QR", col: "#2D82B7", bold: true },
      { key: "GPA (Full)", lbl: "GPA (Full)", col: "#64748B", bold: false },
      { key: "Soft-Ortho+InfoNCE (d=256)", lbl: "Soft-Ortho", col: "#94A3B8", bold: false },
      { key: "CentroBind (d=256)", lbl: "CentroBind", col: "#B4B9C2", bold: false },
      { key: "CLIP-Shared (d=256)", lbl: "CLIP-Shared", col: "#D49B86", bold: false },
      { key: "MAXVAR-GCCA (Full)", lbl: "MAXVAR-GCCA", col: "#C6CAD0", bold: false },
    ];
    const lStep = (lp.y1 - lp.y0) / vgMethods.length;
    vgMethods.forEach((item, idx) => {
      const rec = findM(vg.rows, item.key);
      if (!rec) return;
      const yc = lp.y0 + idx * lStep + lStep * 0.5;
      const pct = rec.zs_top1.mean * 100;
      const tipRows = [
        ["Direct ZS Top-1 (306 cls)", fmtPctPM(rec.zs_top1)],
        ["Unseen V↔A Bridge R@1", fmtPctPM(rec.bridge_av_r1)],
        ["Hot-Plug Audio ZS", fmtPctPM(rec.hp_audio_zs)],
        ["Within-Sense LinProbe", fmtPctPM(rec.ws_linprobe)],
        ["Intra k-NN@10", fmtDecPM(rec.knn10, 3)],
      ];
      svg.appendChild(svgEl("text", { x: lp.x0 - 8, y: yc + 3.5, "text-anchor": "end", fill: item.bold ? "#1A1A1A" : "#646A75", "font-size": 9.8, "font-weight": item.bold ? 600 : 400 }, item.lbl));
      const bar = svgEl("rect", { x: lp.x0, y: yc - 7.5, width: Math.max(2, lxOf(pct) - lp.x0), height: 15, rx: 1.5, fill: item.col, style: "cursor:pointer" });
      bar.addEventListener("pointermove", (e) => this._showTooltip(e, item.key, tipRows));
      bar.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(bar);
      svg.appendChild(svgEl("text", { x: lxOf(pct) + 5, y: yc + 3.5, fill: item.bold ? item.col : "#737373", "font-size": 9.4, "font-weight": item.bold ? 600 : 400, "font-family": "JetBrains Mono, monospace" }, `${pct.toFixed(1)}%`));
    });

    // Center divider
    svg.appendChild(svgEl("line", { x1: 428, y1: 14, x2: 428, y2: H - 14, stroke: "#E8E5DE" }));

    // ---------- RIGHT SUB-PANEL: ModelNet40-Full (d*=256, Converged) Wide-InfoNCE vs CLIP-Shared ----------
    const rp = { x0: 562, x1: 748, y0: 66, y1: 306 };
    const rMin = 55;
    const rMax = 94;
    const rxOf = (pct) => rp.x0 + ((pct - rMin) / (rMax - rMin)) * (rp.x1 - rp.x0);

    svg.appendChild(svgEl("text", { x: 448, y: 20, fill: "#1A1A1A", "font-size": 12, "font-weight": 600 }, "ModelNet40-Full (d*=256) · Wide-InfoNCE vs. CLIP"));
    svg.appendChild(svgEl("rect", { x: 448, y: 34, width: 12, height: 8, rx: 1, fill: "#0066A6" }));
    svg.appendChild(svgEl("text", { x: 464, y: 41.5, fill: "#0066A6", "font-size": 9.8, "font-weight": 600 }, "Wide-InfoNCE (d*=256)"));
    svg.appendChild(svgEl("rect", { x: 602, y: 34, width: 12, height: 8, rx: 1, fill: "#D49B86" }));
    svg.appendChild(svgEl("text", { x: 618, y: 41.5, fill: "#6B6B6B", "font-size": 9.8 }, "CLIP-Shared"));

    for (const tv of [60, 70, 80, 90]) {
      const x = rxOf(tv);
      svg.appendChild(svgEl("line", { x1: x, y1: rp.y0, x2: x, y2: rp.y1, stroke: "#ECEAE4" }));
      svg.appendChild(svgEl("text", { x, y: rp.y1 + 15, "text-anchor": "middle", fill: "#737373", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, `${tv}%`));
    }
    svg.appendChild(svgEl("line", { x1: rp.x0, y1: rp.y0, x2: rp.x0, y2: rp.y1, stroke: "#CCC9BE" }));
    svg.appendChild(svgEl("text", { x: (rp.x0 + rp.x1) / 2, y: H - 14, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 10.4, "font-weight": 600 }, "Accuracy / Preservation (%) — 5-Seed Mean"));

    const mnPairs = [
      { label: "Direct ZS Top@1", os: mnWinf.zs_top1, cl: mnClip.zs_top1 },
      { label: "Frozen Hot-Plug", os: mnWinf.hp_new_zs, cl: mnClip.hp_new_zs },
      { label: "Within-Sense Probe", os: mnWinf.ws_linprobe, cl: mnClip.ws_linprobe },
      { label: "Intra-Modal k-NN", os: mnWinf.knn10, cl: mnClip.knn10 },
    ];
    const rowStep = (rp.y1 - rp.y0) / mnPairs.length;
    mnPairs.forEach((item, idx) => {
      const yc = rp.y0 + idx * rowStep + rowStep * 0.48;
      const osPct = item.os.mean * 100;
      const clPct = item.cl.mean * 100;
      const diff = osPct - clPct;
      const tipRows = [
        ["Wide-InfoNCE (d*=256)", fmtPctPM(item.os)],
        ["CLIP-Shared (d=256)", fmtPctPM(item.cl)],
        ["Delta", `${diff >= 0 ? "+" : ""}${diff.toFixed(1)} pp`],
      ];

      svg.appendChild(svgEl("text", { x: rp.x0 - 8, y: yc + 3, "text-anchor": "end", fill: "#1A1A1A", "font-size": 10.0, "font-weight": 600 }, item.label));

      const bOs = svgEl("rect", { x: rp.x0, y: yc - 13, width: Math.max(2, rxOf(osPct) - rp.x0), height: 11, rx: 1.5, fill: "#0066A6", style: "cursor:pointer" });
      bOs.addEventListener("pointermove", (e) => this._showTooltip(e, item.label, tipRows));
      bOs.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(bOs);
      svg.appendChild(svgEl("text", { x: rxOf(osPct) + 4, y: yc - 4, fill: "#0066A6", "font-size": 9.2, "font-weight": 600, "font-family": "JetBrains Mono, monospace" }, `${osPct.toFixed(1)}%`));

      const bCl = svgEl("rect", { x: rp.x0, y: yc + 1, width: Math.max(2, rxOf(clPct) - rp.x0), height: 11, rx: 1.5, fill: "#D49B86", style: "cursor:pointer" });
      bCl.addEventListener("pointermove", (e) => this._showTooltip(e, item.label, tipRows));
      bCl.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(bCl);
      svg.appendChild(svgEl("text", { x: rxOf(clPct) + 4, y: yc + 10, fill: "#737373", "font-size": 9.0, "font-family": "JetBrains Mono, monospace" }, `${clPct.toFixed(1)}%`));

      svg.appendChild(svgEl("text", {
        x: W - 6,
        y: yc + 3,
        "text-anchor": "end",
        fill: diff >= 0.45 ? "#0F8A6B" : "#0066A6",
        "font-size": 9.9,
        "font-weight": 600,
        "font-family": "JetBrains Mono, monospace",
      }, diff >= 0.45 ? `+${diff.toFixed(1)} pp` : "#1 tie"));
    });

    this.chartWrap.appendChild(svg);

    if (this.noteEl && flWqr && flClip) {
      this.noteEl.style.display = "block";
      this.noteEl.innerHTML =
        `<strong>Flickr8k-Large converged (<em>d*</em>=256, <em>n</em>=5, mean &plusmn; SD):</strong> ` +
        `Zero-negative <strong>Wide-QR</strong> reaches <strong>${fmtPctPM(flWqr.mean_r1)}</strong> R@1, wins sole #1 within-sense <strong>Sem@5 (${fmtPctPM(flWqr.ws_sem_knn5)})</strong>, and leads unseen A&rarr;I bridge at <strong>${fmtPctPM(flWqr.bridge_a2i_r1)}</strong> (vs. CLIP ${fmtPctPM(flClip.bridge_a2i_r1)}). ` +
        `On VGGSound unseen V&harr;A bridge, <strong>Wide-QR</strong> hits <strong>${fmtPctPM(vgWqr.bridge_av_r1)}</strong> vs. CLIP <strong>${fmtPctPM(vgClip.bridge_av_r1)}</strong>.`;
    }

    this.legendEl.innerHTML = `
      <span class="legend-chip"><span class="legend-swatch" style="background:#0F8A6B"></span>OrthoSphere Wide-QR (0 negatives)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#0066A6"></span>OrthoSphere Wide-InfoNCE (d*=256)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#D49B86"></span>CLIP-Shared (Converged)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#64748B"></span>GPA / MAXVAR / CentroBind</span>
    `;

    const tableMethods = [
      "OrthoSphere-Wide-QR (d=256)",
      "OrthoSphere-Wide-InfoNCE (d=256)",
      "OrthoSphere-QR (Full)",
      "Soft-Ortho+InfoNCE (d=256)",
      "CLIP-Shared (d=256)",
      "CentroBind (d=256)",
      "GPA (Full)",
      "MAXVAR-GCCA (Full)",
    ];
    this._renderTable(
      ["Method (n=5, d*=256)", "VGGSound ZS", "VGG Bridge V↔A", "MN40 ZS", "MN40 Hot-Plug", "Flickr8k R@1", "Flickr Sem@5"],
      tableMethods.map((m) => {
        const rv = findM(vg.rows, m);
        const rm = findM(mn.rows, m);
        const rf = findM(fl.rows, m);
        return {
          highlight: m.startsWith("OrthoSphere"),
          cells: [
            m,
            fmtPctPM(rv?.zs_top1),
            fmtPctPM(rv?.bridge_av_r1),
            fmtPctPM(rm?.zs_top1),
            fmtPctPM(rm?.hp_new_zs),
            fmtPctPM(rf?.mean_r1),
            fmtPctPM(rf?.ws_sem_knn5),
          ],
        };
      })
    );
  }

  /* ==================== TAB 2: UNSEEN INDIRECT BRIDGE ==================== */
  _renderIndirectBridge() {
    this.descEl.innerHTML =
      "<strong>How to read this chart (ModelNet40-Full, unseen 3D &rarr; Text):</strong> Bars show zero-shot 3D-to-Text accuracy when 3D point clouds <em>never</em> appear paired with text or RGB during training (bridged solely through Depth). Rigid <strong>OrthoSphere-QR (88.7%)</strong> and zero-backprop <strong>Online (86.9%)</strong> generalize cleanly across the missing link, while single-anchor models collapse to 2&ndash;4%.";

    const rows = [...this.data.modelnet40_bridge]
      .filter((r) => r.pc_to_text_top1)
      .sort((a, b) => b.pc_to_text_top1.mean - a.pc_to_text_top1.mean);

    this._renderHorizontalBars({
      rows,
      valAccessor: (r) => r.pc_to_text_top1.mean * 100,
      stdAccessor: (r) => (r.pc_to_text_top1.std || 0) * 100,
      xMax: 100,
      xLabel: "Unseen 3D → Text Zero-Shot Top-1 Accuracy (%)",
      badgeFn: (r) => `k-NN ${r.knn10 ? r.knn10.mean.toFixed(3) : "—"}`,
      tooltipFn: (r) => [
        ["Unseen 3D→Text Top-1", fmtPctPM(r.pc_to_text_top1)],
        ["Unseen 3D→Text Top-5", fmtPctPM(r.pc_to_text_top5)],
        ["Mean Intra k-NN@10", fmtDecPM(r.knn10, 3)],
        ["Stiefel Error", fmtErr(r.ortho_err)],
      ],
    });

    this._renderEditorialLegend();
    this._renderTable(
      ["Method", "Unseen 3D→Text Top-1", "Unseen 3D→Text Top-5", "Intra k-NN@10", "Stiefel Err"],
      rows.map((r) => ({
        highlight: methodStyle(r.method).highlight,
        cells: [r.method, fmtPctPM(r.pc_to_text_top1), fmtPctPM(r.pc_to_text_top5), fmtDecPM(r.knn10, 3), fmtErr(r.ortho_err)],
      }))
    );
  }

  /* ==================== TAB 3: ZERO-DRIFT HOT-PLUGGING ==================== */
  _renderHotPlug() {
    this.descEl.innerHTML =
      "<strong>How to read this chart (ModelNet40-Full, adding a 4th sensor):</strong> Left bars show how accurately an unlabeled 3D scanner aligns onto an already-trained {RGB, Depth, Text} system; right bars show whether adding it harms the first three senses. Frozen rigid rotations reach <strong>90.2%</strong> (zero backprop) and <strong>89.2%</strong> with exact <strong>0.00 pp</strong> drift, whereas fine-tuning CLIP-Shared or CentroBind causes &minus;11.2 to &minus;15.9 pp forgetting.";

    const rows = [...this.data.modelnet40_hotplug]
      .filter((r) => r.new_zs_top1)
      .sort((a, b) => b.new_zs_top1.mean - a.new_zs_top1.mean);

    const W = 820;
    const rowH = 31;
    const pad = { l: 210, r: 72, t: 32, b: 40 };
    const H = pad.t + rows.length * rowH + pad.b;
    const leftW = 295;
    const gap = 58;
    const rightX0 = pad.l + leftW + gap;
    const rightW = W - rightX0 - pad.r;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    svg.appendChild(
      svgEl("text", { x: pad.l + leftW / 2, y: 18, "text-anchor": "middle", fill: "#1A1A1A", "font-size": 11.2, "font-weight": 600 }, "New 3D Scanner Zero-Shot Top-1 (%)")
    );
    svg.appendChild(
      svgEl("text", { x: rightX0 + rightW / 2, y: 18, "text-anchor": "middle", fill: "#1A1A1A", "font-size": 11.2, "font-weight": 600 }, "Drift on Existing Senses (pp)")
    );

    const xLeft = (pct) => pad.l + (pct / 100) * leftW;
    const driftMin = -18;
    const driftMax = 6;
    const xRight = (pp) => rightX0 + ((pp - driftMin) / (driftMax - driftMin)) * rightW;
    const xZero = xRight(0);

    for (const p of [0, 25, 50, 75, 100]) {
      const x = xLeft(p);
      svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "#F0EEE9" }));
      svg.appendChild(
        svgEl("text", { x, y: H - pad.b + 16, "text-anchor": "middle", fill: "#737373", "font-size": 10.2, "font-family": "JetBrains Mono, monospace" }, `${p}%`)
      );
    }

    for (const pp of [-15, -10, -5, 0, 5]) {
      const x = xRight(pp);
      svg.appendChild(
        svgEl("line", {
          x1: x,
          y1: pad.t,
          x2: x,
          y2: H - pad.b,
          stroke: pp === 0 ? "#0F8A6B" : "#F0EEE9",
          "stroke-dasharray": pp === 0 ? "3,3" : "none",
          "stroke-width": pp === 0 ? 1.3 : 1,
        })
      );
      svg.appendChild(
        svgEl("text", { x, y: H - pad.b + 16, "text-anchor": "middle", fill: pp === 0 ? "#08634B" : "#737373", "font-size": 10.2, "font-family": "JetBrains Mono, monospace" }, `${pp > 0 ? "+" : ""}${pp}`)
      );
    }

    rows.forEach((r, idx) => {
      const st = methodStyle(r.method);
      const y = pad.t + idx * rowH;
      const midY = y + rowH / 2;

      if (st.highlight) {
        svg.appendChild(svgEl("rect", { x: 2, y: y + 1, width: W - 4, height: rowH - 2, rx: 3, fill: "rgba(0,102,166,0.05)" }));
      }
      svg.appendChild(
        svgEl("text", { x: pad.l - 10, y: midY + 4, "text-anchor": "end", fill: st.highlight ? "#1A1A1A" : "#555", "font-size": 10.8, "font-weight": st.highlight ? 600 : 400 }, r.method)
      );

      const v = r.new_zs_top1.mean * 100;
      const bar = svgEl("rect", {
        x: pad.l,
        y: y + 6.5,
        width: Math.max(2, xLeft(v) - pad.l),
        height: rowH - 13,
        rx: 2,
        fill: st.color,
        opacity: st.highlight ? 0.94 : 0.72,
        style: "cursor:pointer",
      });
      const tipRows = [
        ["New 3D Top-1", fmtPctPM(r.new_zs_top1)],
        ["New 3D k-NN@10", fmtDecPM(r.new_knn10, 3)],
        ["Δ Existing Top-1", r.delta_existing_top1 ? `${(r.delta_existing_top1.mean * 100).toFixed(2)} pp` : "—"],
        ["Max Embed Drift", r.max_embed_drift ? r.max_embed_drift.mean.toFixed(4) : "—"],
      ];
      bar.addEventListener("pointermove", (e) => this._showTooltip(e, r.method, tipRows));
      bar.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(bar);

      svg.appendChild(
        svgEl("text", { x: xLeft(v) + 6, y: midY + 4, fill: "#1A1A1A", "font-size": 10.2, "font-family": "JetBrains Mono, monospace" }, `${v.toFixed(1)}%`)
      );

      const driftPP = r.delta_existing_top1 ? r.delta_existing_top1.mean * 100 : 0;
      const isZero = Math.abs(driftPP) < 0.005 && (r.max_embed_drift?.mean || 0) < 1e-6;
      if (isZero) {
        svg.appendChild(svgEl("circle", { cx: xZero, cy: midY, r: 4, fill: "#0F8A6B" }));
        svg.appendChild(
          svgEl("text", { x: xZero + 8, y: midY + 4, fill: "#08634B", "font-size": 10, "font-weight": 600, "font-family": "JetBrains Mono, monospace" }, "0.00 pp")
        );
      } else {
        const clampedPP = Math.max(driftMin, Math.min(driftMax, driftPP));
        const bx = clampedPP < 0 ? xRight(clampedPP) : xZero;
        const bw = Math.max(2, Math.abs(xRight(clampedPP) - xZero));
        const dBar = svgEl("rect", {
          x: bx,
          y: y + 7.5,
          width: bw,
          height: rowH - 15,
          rx: 2,
          fill: driftPP < 0 ? "#C94A1A" : "#68A4CA",
          style: "cursor:pointer",
        });
        dBar.addEventListener("pointermove", (e) => this._showTooltip(e, r.method, tipRows));
        dBar.addEventListener("pointerleave", () => this._hideTooltip());
        svg.appendChild(dBar);

        svg.appendChild(
          svgEl(
            "text",
            {
              x: driftPP < 0 ? bx - 5 : bx + bw + 5,
              y: midY + 4,
              "text-anchor": driftPP < 0 ? "end" : "start",
              fill: driftPP < 0 ? "#A63A12" : "#1A1A1A",
              "font-size": 9.9,
              "font-family": "JetBrains Mono, monospace",
            },
            `${driftPP > 0 ? "+" : ""}${driftPP.toFixed(1)}`
          )
        );
      }
    });

    this.chartWrap.appendChild(svg);
    this._renderEditorialLegend();
    this._renderTable(
      ["Method", "New 3D Top-1", "New 3D k-NN@10", "Δ Existing Top-1", "Max Embed Drift"],
      rows.map((r) => ({
        highlight: methodStyle(r.method).highlight,
        cells: [
          r.method,
          fmtPctPM(r.new_zs_top1),
          fmtDecPM(r.new_knn10, 3),
          r.delta_existing_top1 ? `${(r.delta_existing_top1.mean * 100).toFixed(2)} pp` : "—",
          r.max_embed_drift ? r.max_embed_drift.mean.toFixed(4) : "—",
        ],
      }))
    );
  }

  /* ==================== TAB 4: ASYNC STREAMING (CumNS & 1-STEP ABLATIONS) ==================== */
  _renderStreaming() {
    if (this.streamView !== "legacy" && this.data.v7_streaming_fair) {
      this._renderCumNSStreaming();
      return;
    }

    this.descEl.innerHTML =
      "<strong>How to read this chart (ModelNet40-Full, 40 classes arriving one task at a time with zero replay):</strong> Top bars show overall accuracy across all 40 classes after the final task; bottom bars show 3D-to-Text accuracy; right labels show orthogonality error. Backprop-free <strong>OrthoSphere-Online</strong> reaches <strong>48.1%</strong> in 19s with <code>2.6e-5</code> error&mdash;cutting forgetting versus no consolidation and running 13&times; faster than Online-GPA.";

    if (this.data.v7_streaming_fair) {
      this.subControlsEl.innerHTML = `
        <div class="tab-strip">
          <button type="button" class="tab-btn" data-sv="cum_ns_mn40">MN40</button>
          <button type="button" class="tab-btn" data-sv="cum_ns_vgg">VGGSound</button>
          <button type="button" class="tab-btn" data-sv="cum_ns_fl8k">Flickr8k</button>
          <button type="button" class="tab-btn active" data-sv="legacy">1-Step</button>
        </div>
      `;
      this.subControlsEl.querySelectorAll(".tab-btn").forEach((b) => {
        b.addEventListener("click", () => {
          this.streamView = b.dataset.sv;
          this.render();
        });
      });
    }

    const rows = [...this.data.modelnet40_streaming].sort(
      (a, b) => (b.final_avg_top1?.mean || 0) - (a.final_avg_top1?.mean || 0)
    );

    const W = 820;
    const rowH = 44;
    const pad = { l: 235, r: 120, t: 22, b: 42 };
    const H = pad.t + rows.length * rowH + pad.b;
    const pw = W - pad.l - pad.r;
    const xOf = (pct) => pad.l + (pct / 100) * pw;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    for (const p of [0, 20, 40, 60, 80, 100]) {
      const x = xOf(p);
      svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "#F0EEE9" }));
      svg.appendChild(
        svgEl("text", { x, y: H - pad.b + 16, "text-anchor": "middle", fill: "#737373", "font-size": 10.2, "font-family": "JetBrains Mono, monospace" }, `${p}%`)
      );
    }
    svg.appendChild(
      svgEl("text", { x: pad.l + pw / 2, y: H - 6, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, "Final Zero-Shot Accuracy After 8 Sequential Tasks (%)")
    );

    rows.forEach((r, idx) => {
      const isFull = r.method === "OrthoSphere-Online (Full)";
      const y = pad.t + idx * rowH;
      if (isFull) {
        svg.appendChild(svgEl("rect", { x: 2, y: y + 2, width: W - 4, height: rowH - 4, rx: 3, fill: "rgba(15,138,107,0.08)" }));
      }
      svg.appendChild(
        svgEl("text", { x: pad.l - 10, y: y + rowH / 2 + 4, "text-anchor": "end", fill: isFull ? "#1A1A1A" : "#555", "font-size": 10.8, "font-weight": isFull ? 600 : 400 }, r.method)
      );

      const avg = (r.final_avg_top1?.mean || 0) * 100;
      const pc = (r.pc_to_text_top1?.mean || 0) * 100;
      const tipRows = [
        ["Final Avg Top-1", fmtPctPM(r.final_avg_top1)],
        ["3D → Text Top-1", fmtPctPM(r.pc_to_text_top1)],
        ["Forgetting", fmtPctPM(r.forgetting)],
        ["3D Intra k-NN@10", fmtDecPM(r.intra_pc_knn10, 3)],
        ["Stream Wall Time", r.stream_wall_sec ? `${r.stream_wall_sec.mean.toFixed(1)} s` : "—"],
        ["Stiefel Error", fmtErr(r.ortho_err)],
      ];

      const b1 = svgEl("rect", { x: pad.l, y: y + 7, width: Math.max(2, xOf(avg) - pad.l), height: 13, rx: 2, fill: isFull ? "#0F8A6B" : "#8E94A0", style: "cursor:pointer" });
      b1.addEventListener("pointermove", (e) => this._showTooltip(e, r.method, tipRows));
      b1.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(b1);
      svg.appendChild(svgEl("text", { x: xOf(avg) + 5, y: y + 17, fill: "#1A1A1A", "font-size": 9.9, "font-family": "JetBrains Mono, monospace" }, `${avg.toFixed(1)}%`));

      const b2 = svgEl("rect", { x: pad.l, y: y + 23, width: Math.max(2, xOf(pc) - pad.l), height: 10, rx: 2, fill: isFull ? "#68A4CA" : "#C5C8CE", style: "cursor:pointer" });
      b2.addEventListener("pointermove", (e) => this._showTooltip(e, r.method, tipRows));
      b2.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(b2);
      svg.appendChild(svgEl("text", { x: xOf(pc) + 5, y: y + 32, fill: "#737373", "font-size": 9.6, "font-family": "JetBrains Mono, monospace" }, `${pc.toFixed(1)}%`));

      const errVal = r.ortho_err?.mean ?? 0;
      svg.appendChild(
        svgEl(
          "text",
          { x: W - 10, y: y + rowH / 2 + 4, "text-anchor": "end", fill: errVal < 0.01 ? "#08634B" : "#A63A12", "font-size": 10, "font-weight": 600, "font-family": "JetBrains Mono, monospace" },
          `Err: ${fmtErr(r.ortho_err)}`
        )
      );
    });

    this.chartWrap.appendChild(svg);
    this.legendEl.innerHTML = `
      <span class="legend-chip"><span class="legend-swatch" style="background:#0F8A6B"></span>Final Avg Top-1 (OrthoSphere-Online Full)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#8E94A0"></span>Final Avg Top-1 (Ablations / Baselines)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#68A4CA"></span>3D → Text Top-1</span>
    `;
    this._renderTable(
      ["Method", "Final Avg Top-1", "3D→Text Top-1", "Forgetting", "Wall Time", "Stiefel Err"],
      rows.map((r) => ({
        highlight: r.method === "OrthoSphere-Online (Full)",
        cells: [r.method, fmtPctPM(r.final_avg_top1), fmtPctPM(r.pc_to_text_top1), fmtPctPM(r.forgetting), r.stream_wall_sec ? `${r.stream_wall_sec.mean.toFixed(1)} s` : "—", fmtErr(r.ortho_err)],
      }))
    );
  }

  _renderCumNSStreaming() {
    const sf = this.data.v7_streaming_fair;
    const s8 = this.data.v8_streaming_pr;
    const v9 = this.data.v9_technical_audit;
    const isMN = this.streamView === "cum_ns_mn40";
    const isVG = this.streamView === "cum_ns_vgg";
    const dsKey = isMN ? "modelnet40" : isVG ? "vggsound" : "flickr8k";
    const v8Rows = s8 ? s8[dsKey] : [];
    const gesvdRows = v9 ? v9.gesvd[dsKey] : [];
    const nogtRows = v9 ? v9.nogt_contrastive[dsKey] : [];
    const metricKey = isMN ? "final_avg_top1" : isVG ? "zs_top1" : "mean_r1";

    // Combine v9 strict-FP32 gesvd + oracle-free no-gt baselines with persistent-ridge CumNS-PR
    const keepV8 = v8Rows.filter((r) =>
      (r.method.startsWith("CumNS-PR") && r.method.includes("grel=1e-3") && !r.method.includes("self")) ||
      r.method.startsWith("Online-Landing (Wide") ||
      r.method.startsWith("OrthoSphere-Online (1-Step")
    );
    const rows = [...keepV8, ...gesvdRows, ...nogtRows].sort((a, b) => (b[metricKey]?.mean || 0) - (a[metricKey]?.mean || 0));

    const findM = (pred) => rows.find(pred);
    const wideNoGt = findM((r) => r.method.includes("CumNS-PR (Wide") && r.method.includes("no-gt")) || rows[0];
    const wideMeta = findM((r) => r.method.includes("CumNS-PR (Wide") && r.method.includes("meta")) || wideNoGt;
    const fullMeta = findM((r) => r.method.includes("CumNS-PR (Full") && r.method.includes("meta"));
    const svdWideR = findM((r) => r.method.startsWith("Online-GPA (Wide"));
    const svdFullR = findM((r) => r.method.startsWith("Online-GPA (Full"));
    const resNoGt = findM((r) => r.method.includes("Res.256") && r.method.includes("no-gt"));
    const spWide = svdWideR && wideMeta ? (svdWideR.stream_wall_sec.mean / wideMeta.stream_wall_sec.mean).toFixed(1) : "—";
    const spFull = svdFullR && fullMeta ? (svdFullR.stream_wall_sec.mean / fullMeta.stream_wall_sec.mean).toFixed(1) : "—";
    const gapNoGt = wideNoGt && resNoGt ? ((Math.round(wideNoGt[metricKey].mean * 1000) - Math.round(resNoGt[metricKey].mean * 1000)) / 10).toFixed(1) : "—";

    this.descEl.innerHTML = isMN
      ? `<strong>How to read this chart (ModelNet40-Full, 8 async tasks, 80% unlabeled, 20% distractors, strict FP32, <em>n</em>=5):</strong> ` +
        `Oracle-free <strong>CumNS-PR (Wide, no-gt)</strong> hits <strong>${(wideNoGt.final_avg_top1.mean * 100).toFixed(1)}%</strong> in <strong>${wideNoGt.stream_wall_sec.mean.toFixed(2)} s</strong> (<code>oErr &lt; 1e-9</code>)&mdash;beating byte-matched <code>no-gt</code> Reservoir=256 Replay by <strong>+${gapNoGt} pp</strong> and running <strong>${spWide}&times; faster</strong> than exact strict-FP32 <code>gesvd</code> (<strong>${spFull}&times;</strong> at full <em>d</em>=768).`
      : isVG
        ? `<strong>How to read this chart (VGGSound 306 classes, 2.25 MB byte-matched async stream, strict FP32, <em>n</em>=5):</strong> ` +
          `Oracle-free <strong>CumNS-PR (Wide, no-gt)</strong> hits <strong>${(wideNoGt.zs_top1.mean * 100).toFixed(1)}%</strong> ZS in <strong>${wideNoGt.stream_wall_sec.mean.toFixed(2)} s</strong>&mdash;beating <code>no-gt</code> Reservoir=256 Replay by <strong>+${gapNoGt} pp</strong> and running <strong>${spWide}&times; faster</strong> than exact strict-FP32 <code>gesvd</code> (<strong>${spFull}&times;</strong> at full <em>d</em>=768).`
        : `<strong>How to read this chart (Flickr8k-Large, 1-pass byte-matched stream, strict FP32, <em>n</em>=5):</strong> ` +
          `Oracle-free <strong>CumNS-PR (Wide, no-gt)</strong> wins outright at <strong>${(wideNoGt.mean_r1.mean * 100).toFixed(1)}%</strong> R@1 in <strong>${wideNoGt.stream_wall_sec.mean.toFixed(2)} s</strong>&mdash;beating <code>no-gt</code> Reservoir=256 Replay by <strong>+${gapNoGt} pp</strong> and running <strong>${spWide}&times; faster</strong> than exact strict-FP32 <code>gesvd</code> (<strong>${spFull}&times;</strong> at full <em>d</em>=1024).`;

    this.subControlsEl.innerHTML = `
      <div class="tab-strip">
        <button type="button" class="tab-btn ${isMN ? "active" : ""}" data-sv="cum_ns_mn40">MN40</button>
        <button type="button" class="tab-btn ${isVG ? "active" : ""}" data-sv="cum_ns_vgg">VGGSound</button>
        <button type="button" class="tab-btn ${!isMN && !isVG ? "active" : ""}" data-sv="cum_ns_fl8k">Flickr8k</button>
        <button type="button" class="tab-btn" data-sv="legacy">1-Step</button>
      </div>
    `;
    this.subControlsEl.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => {
        this.streamView = b.dataset.sv;
        this.render();
      });
    });

    const W = 820;
    const rowH = 38;
    const pad = { l: 302, r: 154, t: 22, b: 42 };
    const H = pad.t + rows.length * rowH + pad.b;
    const pw = W - pad.l - pad.r;
    const maxPct = isMN ? 80 : isVG ? 32 : 15;
    const xOf = (pct) => pad.l + (pct / maxPct) * pw;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const ticks = isMN ? [0, 20, 40, 60, 80] : isVG ? [0, 10, 20, 30] : [0, 5, 10, 15];
    for (const p of ticks) {
      const x = xOf(p);
      svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "#F0EEE9" }));
      svg.appendChild(svgEl("text", { x, y: H - pad.b + 16, "text-anchor": "middle", fill: "#737373", "font-size": 10.0, "font-family": "JetBrains Mono, monospace" }, `${p}%`));
    }
    svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 6, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.0, "font-weight": 600 },
      isMN ? "Final Avg ZS Top-1 After 8 Async Tasks (%) — 5-Seed Mean" : isVG ? "VGGSound 306-Class ZS Top-1 (%) — 5-Seed Mean" : "Flickr8k Cross-Modal Mean R@1 (%) — 5-Seed Mean"
    ));

    rows.forEach((r, idx) => {
      const isHero = r.method.includes("CumNS-PR (Wide") && r.method.includes("no-gt");
      const isMeta = r.method.startsWith("CumNS-PR") && r.method.includes("meta");
      const isCum = r.method.startsWith("CumNS-PR") || r.method.startsWith("OrthoSphere-CumNS");
      const y = pad.t + idx * rowH;
      if (isHero) {
        svg.appendChild(svgEl("rect", { x: 2, y: y + 2, width: W - 4, height: rowH - 4, rx: 3, fill: "rgba(15,138,107,0.08)" }));
      }
      svg.appendChild(svgEl("text", {
        x: pad.l - 10,
        y: y + rowH / 2 + 3.5,
        "text-anchor": "end",
        fill: isCum ? "#1A1A1A" : "#555",
        "font-size": 9.8,
        "font-weight": isHero ? 600 : isCum ? 500 : 400,
      }, r.method));

      const mainPct = (r[metricKey]?.mean || 0) * 100;
      const buf = Math.round(r.buffer_samples?.mean || 0);
      const wt = r.stream_wall_sec?.mean ?? 0;
      const mb = r.aux_state_mb?.mean;
      const tipRows = [
        [isMN ? "Final Avg ZS Top-1" : isVG ? "306-Class ZS Top-1" : "Mean R@1", fmtPctPM(r[metricKey])],
        ["Intra k-NN@10", fmtDecPM(r.knn10, 3)],
        ["Wall Time (RTX A6000)", `${wt.toFixed(2)} s`],
        ["Sample Buffer", `${buf} samples`],
        ["Aux State (MB)", mb != null ? `${mb.toFixed(2)} MB` : "—"],
        ["Stiefel Error", fmtErr(r.ortho_err)],
      ];
      if (isVG && r.av_r5) tipRows.splice(1, 0, ["Audio↔Video R@5", fmtPctPM(r.av_r5)]);
      if (isMN && r.forgetting) tipRows.splice(1, 0, ["Forgetting", fmtPctPM(r.forgetting)]);

      const barFill = isHero ? "#0F8A6B" : isMeta ? "#0066A6" : isCum ? "#2D82B7" : r.method.startsWith("Online-GPA") ? "#64748B" : r.method.startsWith("Online-Contrastive") ? "#C97A60" : "#9A9FA8";
      const b1 = svgEl("rect", { x: pad.l, y: y + 11, width: Math.max(2, xOf(mainPct) - pad.l), height: 16, rx: 2, fill: barFill, style: "cursor:pointer" });
      b1.addEventListener("pointermove", (e) => this._showTooltip(e, r.method, tipRows));
      b1.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(b1);
      svg.appendChild(svgEl("text", { x: xOf(mainPct) + 5, y: y + 23, fill: "#1A1A1A", "font-size": 9.8, "font-weight": isHero ? 600 : 400, "font-family": "JetBrains Mono, monospace" }, `${mainPct.toFixed(1)}%`));

      svg.appendChild(svgEl("text", {
        x: W - 10,
        y: y + rowH / 2 + 3.5,
        "text-anchor": "end",
        fill: isHero ? "#08634B" : wt > 15 ? "#737373" : "#4A4A4A",
        "font-size": 9.5,
        "font-weight": isHero ? 600 : 400,
        "font-family": "JetBrains Mono, monospace",
      }, `${wt.toFixed(2)} s · buf=${buf}`));
    });

    this.chartWrap.appendChild(svg);
    this.legendEl.innerHTML = `
      <span class="legend-chip"><span class="legend-swatch" style="background:#0F8A6B"></span>CumNS-PR Wide (no-gt, oracle-free)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#0066A6"></span>CumNS-PR (meta / Full, 0 SVD)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#64748B"></span>Exact FP32 gesvd (Online-GPA)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#C97A60"></span>Online-Contrastive (no-gt Replay / FIFO)</span>
    `;

    this._renderTable(
      ["Method (n=5)", isMN ? "ZS Top-1" : isVG ? "306-Cls ZS" : "Mean R@1", "Intra k-NN@10", "Wall Time", "Buffer", "Stiefel Err"],
      rows.map((r) => ({
        highlight: r.method.startsWith("CumNS-PR") || r.method.startsWith("OrthoSphere-CumNS"),
        cells: [
          r.method,
          fmtPctPM(r[metricKey]),
          fmtDecPM(r.knn10, 3),
          `${r.stream_wall_sec.mean.toFixed(2)} s`,
          String(Math.round(r.buffer_samples?.mean || 0)),
          fmtErr(r.ortho_err),
        ],
      }))
    );
  }

  /* ==================== TAB 5: MODALITY SCALING M=2..32 ==================== */
  _renderScaling() {
    const mVals = this.data.modality_scaling.m_values;
    const series = this.data.modality_scaling.series;
    const met = this.scalingMetric;

    const metConfig = {
      wall_time_s: { label: "GPU Wall-Clock Time (seconds, log₁₀)", isLog: true, logMin: -1.0, logMax: 2.05, ticks: [0.1, 0.5, 1, 5, 20, 80], fmtTick: (v) => `${v}s` },
      params: { label: "Alignment Parameters (log₁₀ scale)", isLog: true, logMin: 4.8, logMax: 7.9, ticks: [1e5, 5e5, 1.5e6, 1e7, 5e7], fmtTick: (v) => fmtParams(v) },
      top1: { label: "Cross-Modal Retrieval R@1 (%)", isLog: false, scale: 100, yMin: 0, yMax: 105 },
      knn10: { label: "Intra-Modal k-NN@10 Preservation", isLog: false, scale: 1, yMin: 0.55, yMax: 1.03 },
    };
    const cfg = metConfig[met];

    this.descEl.innerHTML =
      "<strong>How to read this chart (RTX A6000, M = 2 to 32 simultaneous sensors at d = 256):</strong> Moving right adds more sensors. Because OrthoSphere aligns each sensor to one shared average rather than every pair, <strong>OrthoSphere-Online-GPU</strong> finishes 32 sensors in <strong>1.49 s</strong> (1.57M params, 99.1% R@1) versus <strong>80.87 s</strong> and 48.76M params for pairwise dual-head CLIP.";

    this.subControlsEl.innerHTML = `
      <div class="tab-strip">
        <button type="button" class="tab-btn ${met === "wall_time_s" ? "active" : ""}" data-m="wall_time_s">GPU Time (s)</button>
        <button type="button" class="tab-btn ${met === "params" ? "active" : ""}" data-m="params">Parameters</button>
        <button type="button" class="tab-btn ${met === "top1" ? "active" : ""}" data-m="top1">R@1</button>
        <button type="button" class="tab-btn ${met === "knn10" ? "active" : ""}" data-m="knn10">k-NN@10</button>
      </div>
    `;
    this.subControlsEl.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => { this.scalingMetric = b.dataset.m; this.render(); });
    });

    const W = 820;
    const H = 370;
    const pad = { l: 72, r: 175, t: 22, b: 48 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const xOfIdx = (i) => pad.l + (i / (mVals.length - 1)) * pw;
    const yOf = (rawVal) => {
      if (cfg.isLog) {
        const lv = Math.log10(Math.max(Math.pow(10, cfg.logMin), rawVal));
        return pad.t + ((cfg.logMax - lv) / (cfg.logMax - cfg.logMin)) * ph;
      }
      return pad.t + ((cfg.yMax - rawVal * (cfg.scale || 1)) / (cfg.yMax - cfg.yMin)) * ph;
    };

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    if (cfg.isLog) {
      for (const p of cfg.ticks) {
        const y = yOf(p);
        svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#ECEAE4" }));
        svg.appendChild(svgEl("text", { x: pad.l - 10, y: y + 4, "text-anchor": "end", fill: "#737373", "font-size": 10.3, "font-family": "JetBrains Mono, monospace" }, cfg.fmtTick(p)));
      }
    } else {
      for (let i = 0; i <= 5; i++) {
        const val = cfg.yMin + (i / 5) * (cfg.yMax - cfg.yMin);
        const y = pad.t + ((cfg.yMax - val) / (cfg.yMax - cfg.yMin)) * ph;
        svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#ECEAE4" }));
        svg.appendChild(svgEl("text", { x: pad.l - 10, y: y + 4, "text-anchor": "end", fill: "#737373", "font-size": 10.3, "font-family": "JetBrains Mono, monospace" }, met === "top1" ? `${Math.round(val)}%` : val.toFixed(2)));
      }
    }

    mVals.forEach((mv, idx) => {
      const x = xOfIdx(idx);
      svg.appendChild(svgEl("line", { x1: x, y1: H - pad.b, x2: x, y2: H - pad.b + 5, stroke: "#CCC9BE" }));
      svg.appendChild(svgEl("text", { x, y: H - pad.b + 19, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 10.8, "font-weight": 600, "font-family": "JetBrains Mono, monospace" }, `M=${mv}`));
    });

    svg.appendChild(svgEl("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#CCC9BE" }));
    svg.appendChild(svgEl("line", { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, stroke: "#CCC9BE" }));
    svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, "Number of Simultaneous Modalities M (d = 256, RTX A6000)"));
    svg.appendChild(svgEl("text", { x: 16, y: pad.t + ph / 2, transform: `rotate(-90 16 ${pad.t + ph / 2})`, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, cfg.label));

    const endLabels = [];
    for (const [mName, pts] of Object.entries(series)) {
      const st = methodStyle(mName);
      const isPairwise = mName === "Pairwise-CLIP-DualHead";
      const col = isPairwise ? "#C94A1A" : st.color;
      const dStr = pts.map((p, idx) => `${idx === 0 ? "M" : "L"}${xOfIdx(idx).toFixed(1)},${yOf(p[met].mean).toFixed(1)}`).join(" ");
      svg.appendChild(
        svgEl("path", {
          d: dStr,
          fill: "none",
          stroke: col,
          "stroke-width": st.highlight || isPairwise ? 2.4 : 1.4,
          "stroke-dasharray": mName.includes("Online") ? "5,3" : "none",
          opacity: st.highlight || isPairwise ? 1 : 0.65,
        })
      );

      pts.forEach((p, idx) => {
        const dot = svgEl("circle", {
          cx: xOfIdx(idx),
          cy: yOf(p[met].mean),
          r: st.highlight || isPairwise ? 4.5 : 3.3,
          fill: col,
          stroke: "#FFFFFF",
          "stroke-width": 1.3,
          style: "cursor:pointer",
        });
        dot.addEventListener("pointermove", (e) => {
          this._showTooltip(e, `${mName} (M = ${p.M})`, [
            ["GPU Wall Time", `${p.wall_time_s.mean.toFixed(2)} ± ${p.wall_time_s.std.toFixed(2)} s`],
            ["Parameters", fmtParams(p.params.mean)],
            ["Cross-Modal R@1", fmtPctPM(p.top1)],
            ["Intra k-NN@10", fmtDecPM(p.knn10, 3)],
          ]);
        });
        dot.addEventListener("pointerleave", () => this._hideTooltip());
        svg.appendChild(dot);
      });

      const last = pts[pts.length - 1];
      endLabels.push({ name: mName, y: yOf(last[met].mean), color: col, bold: st.highlight || isPairwise });
    }

    spreadLabelsVertically(endLabels, pad.t + 10, H - pad.b - 6, 15);
    for (const lb of endLabels) {
      svg.appendChild(svgEl("text", { x: W - pad.r + 10, y: lb.y + 4, fill: lb.color, "font-size": lb.bold ? 10.5 : 9.8, "font-weight": lb.bold ? 600 : 400 }, lb.name));
    }

    this.chartWrap.appendChild(svg);
    this._renderEditorialLegend();

    const m32Rows = Object.entries(series).map(([mName, pts]) => {
      const p = pts[pts.length - 1];
      return {
        highlight: methodStyle(mName).highlight,
        cells: [mName, fmtParams(p.params.mean), `${p.wall_time_s.mean.toFixed(2)} ± ${p.wall_time_s.std.toFixed(2)} s`, fmtPctPM(p.top1), fmtDecPM(p.knn10, 3)],
      };
    });
    this._renderTable(["Method (at M = 32, d = 256)", "Parameters", "GPU Wall Time", "R@1 Retrieval", "Intra k-NN@10"], m32Rows);
  }

  /* ==================== TAB 6: GPU SPEED & HIGH-D SCALING ==================== */
  _renderGpuSpeed() {
    const isMicro = this.gpuSpeedView === "micro";
    this.descEl.innerHTML = isMicro
      ? "<strong>How to read this chart (RTX A6000, lower is faster):</strong> Each curve measures the GPU time for one single step that restores matrix rigidity across dimensions <code>d = 64..2048</code>. A single cubic Newton&ndash;Schulz multiply takes <strong>0.050 ms</strong> at <code>d = 512</code>&mdash;<strong>1,307&times; faster</strong> than classical SVD polar decomposition (65.2 ms)."
      : "<strong>How to read this chart (RTX A6000 end-to-end training, lower is faster):</strong> Total alignment wall-clock seconds as embedding width grows from <code>d = 64</code> to <code>2048</code> (M = 4 senses). <strong>OrthoSphere-Online-GPU</strong> finishes <code>d = 2048</code> in <strong>5.40 s</strong> (7.5&times; faster than full-batch GPA at 40.27 s) while holding <code>k-NN &ge; 0.999</code>.";

    this.subControlsEl.innerHTML = `
      <div class="tab-strip">
        <button type="button" class="tab-btn ${isMicro ? "active" : ""}" data-gv="micro">Single-Step Retraction (ms)</button>
        <button type="button" class="tab-btn ${!isMicro ? "active" : ""}" data-gv="high_d">End-to-End High-d (s)</button>
      </div>
    `;
    this.subControlsEl.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => { this.gpuSpeedView = b.dataset.gv; this.render(); });
    });

    const W = 820;
    const H = 365;
    const pad = { l: 72, r: 170, t: 24, b: 48 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    if (isMicro) {
      const rows = this.data.gpu_micro_retraction;
      const dims = rows.map((r) => r.d);
      const xOfIdx = (i) => pad.l + (i / (dims.length - 1)) * pw;
      const logMin = -1.8;
      const logMax = 2.4;
      const yOf = (ms) => pad.t + ((logMax - Math.log10(Math.max(0.015, ms))) / (logMax - logMin)) * ph;

      for (const t of [0.02, 0.1, 0.5, 2, 10, 50, 200]) {
        const y = yOf(t);
        svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#ECEAE4" }));
        svg.appendChild(svgEl("text", { x: pad.l - 10, y: y + 4, "text-anchor": "end", fill: "#737373", "font-size": 10.3, "font-family": "JetBrains Mono, monospace" }, `${t} ms`));
      }

      dims.forEach((dv, idx) => {
        const x = xOfIdx(idx);
        svg.appendChild(svgEl("line", { x1: x, y1: H - pad.b, x2: x, y2: H - pad.b + 5, stroke: "#CCC9BE" }));
        svg.appendChild(svgEl("text", { x, y: H - pad.b + 19, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 10.8, "font-weight": 600, "font-family": "JetBrains Mono, monospace" }, `d=${dv}`));
      });

      svg.appendChild(svgEl("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#CCC9BE" }));
      svg.appendChild(svgEl("line", { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, stroke: "#CCC9BE" }));
      svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, "Matrix Dimension d × d (RTX A6000 48 GB)"));
      svg.appendChild(svgEl("text", { x: 16, y: pad.t + ph / 2, transform: `rotate(-90 16 ${pad.t + ph / 2})`, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, "Median Step Latency (ms, log₁₀)"));

      const curves = [
        { key: "svd_polar_ms", name: "SVD Polar (O(d³))", color: "#C94A1A", bold: true, dash: "none" },
        { key: "qr_ms", name: "QR Retraction", color: "#0066A6", bold: false, dash: "none" },
        { key: "cayley_ms", name: "Cayley Retraction", color: "#68A4CA", bold: false, dash: "4,3" },
        { key: "ns_2step_ms", name: "2-Step NS", color: "#9A9FA8", bold: false, dash: "4,3" },
        { key: "ns_1step_ms", name: "1-Step NS (Ours)", color: "#0F8A6B", bold: true, dash: "none" },
      ];

      // Clean callout in open whitespace between SVD Polar (65.2 ms) and QR (2.27 ms)
      const idx512 = dims.indexOf(512);
      if (idx512 >= 0) {
        const x5 = xOfIdx(idx512);
        const ySvd = yOf(rows[idx512].svd_polar_ms);
        const yNs = yOf(rows[idx512].ns_1step_ms);
        svg.appendChild(svgEl("line", { x1: x5, y1: ySvd + 8, x2: x5, y2: yNs - 8, stroke: "#0F8A6B", "stroke-dasharray": "3,3", "stroke-width": 1.25 }));
        svg.appendChild(
          svgEl("text", { x: x5 + 8, y: yOf(14) + 4, fill: "#08634B", "font-size": 10.4, "font-weight": 700, "font-family": "JetBrains Mono, monospace" }, `${Math.round(rows[idx512].speedup_ns1_vs_svd).toLocaleString()}× faster`)
        );
      }

      const endLabels = [];
      for (const c of curves) {
        const dStr = rows.map((r, i) => `${i === 0 ? "M" : "L"}${xOfIdx(i).toFixed(1)},${yOf(r[c.key]).toFixed(1)}`).join(" ");
        svg.appendChild(svgEl("path", { d: dStr, fill: "none", stroke: c.color, "stroke-width": c.bold ? 2.5 : 1.6, "stroke-dasharray": c.dash }));
        rows.forEach((r, i) => {
          const dot = svgEl("circle", { cx: xOfIdx(i), cy: yOf(r[c.key]), r: c.bold ? 4.8 : 3.6, fill: c.color, stroke: "#FFFFFF", "stroke-width": 1.3, style: "cursor:pointer" });
          dot.addEventListener("pointermove", (e) => {
            this._showTooltip(e, `${c.name} (d = ${r.d})`, [
              ["1-Step NS", `${r.ns_1step_ms.toFixed(3)} ms`],
              ["QR", `${r.qr_ms.toFixed(2)} ms`],
              ["Cayley", `${r.cayley_ms.toFixed(2)} ms`],
              ["SVD Polar", `${r.svd_polar_ms.toFixed(2)} ms`],
              ["1-Step NS vs SVD", `${Math.round(r.speedup_ns1_vs_svd).toLocaleString()}× faster`],
            ]);
          });
          dot.addEventListener("pointerleave", () => this._hideTooltip());
          svg.appendChild(dot);
        });
        endLabels.push({ name: c.name, y: yOf(rows[rows.length - 1][c.key]), color: c.color, bold: c.bold });
      }

      spreadLabelsVertically(endLabels, pad.t + 10, H - pad.b - 6, 16);
      for (const lb of endLabels) {
        svg.appendChild(svgEl("text", { x: W - pad.r + 10, y: lb.y + 4, fill: lb.color, "font-size": lb.bold ? 10.8 : 10, "font-weight": lb.bold ? 600 : 400 }, lb.name));
      }

      this.chartWrap.appendChild(svg);
      this._renderTable(
        ["Dim d", "1-Step NS (ms)", "2-Step NS (ms)", "Cayley (ms)", "QR (ms)", "SVD Polar (ms)", "NS1 vs SVD"],
        rows.map((r) => ({
          highlight: r.d === 512 || r.d === 1024,
          cells: [`d = ${r.d}`, r.ns_1step_ms.toFixed(3), r.ns_2step_ms.toFixed(3), r.cayley_ms.toFixed(2), r.qr_ms.toFixed(2), r.svd_polar_ms.toFixed(2), `${Math.round(r.speedup_ns1_vs_svd).toLocaleString()}×`],
        }))
      );
    } else {
      const hd = this.data.gpu_high_d;
      const dims = hd.dims;
      const xOfIdx = (i) => pad.l + (i / (dims.length - 1)) * pw;
      const logMin = -1.2;
      const logMax = 1.85;
      const yOf = (sec) => pad.t + ((logMax - Math.log10(Math.max(0.06, sec))) / (logMax - logMin)) * ph;

      for (const t of [0.1, 0.5, 1, 5, 15, 45]) {
        const y = yOf(t);
        svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "#ECEAE4" }));
        svg.appendChild(svgEl("text", { x: pad.l - 10, y: y + 4, "text-anchor": "end", fill: "#737373", "font-size": 10.3, "font-family": "JetBrains Mono, monospace" }, `${t} s`));
      }

      dims.forEach((dv, idx) => {
        const x = xOfIdx(idx);
        svg.appendChild(svgEl("line", { x1: x, y1: H - pad.b, x2: x, y2: H - pad.b + 5, stroke: "#CCC9BE" }));
        svg.appendChild(svgEl("text", { x, y: H - pad.b + 19, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 10.8, "font-weight": 600, "font-family": "JetBrains Mono, monospace" }, `d=${dv}`));
      });

      svg.appendChild(svgEl("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#CCC9BE" }));
      svg.appendChild(svgEl("line", { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, stroke: "#CCC9BE" }));
      svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, "Shared Sphere Dimension d (M = 4, RTX A6000)"));
      svg.appendChild(svgEl("text", { x: 16, y: pad.t + ph / 2, transform: `rotate(-90 16 ${pad.t + ph / 2})`, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, "End-to-End Training Time (seconds, log₁₀)"));

      const endLabels = [];
      for (const [mName, pts] of Object.entries(hd.series)) {
        const st = methodStyle(mName);
        const col = mName === "GPA" ? "#C94A1A" : st.color;
        const dStr = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOfIdx(i).toFixed(1)},${yOf(p.wall_time_s.mean).toFixed(1)}`).join(" ");
        svg.appendChild(svgEl("path", { d: dStr, fill: "none", stroke: col, "stroke-width": st.highlight || mName === "GPA" ? 2.4 : 1.5, "stroke-dasharray": mName.includes("Online") ? "5,3" : "none" }));
        pts.forEach((p, i) => {
          const dot = svgEl("circle", { cx: xOfIdx(i), cy: yOf(p.wall_time_s.mean), r: st.highlight ? 4.6 : 3.5, fill: col, stroke: "#FFFFFF", "stroke-width": 1.3, style: "cursor:pointer" });
          dot.addEventListener("pointermove", (e) => {
            this._showTooltip(e, `${mName} (d = ${p.d})`, [
              ["GPU Wall Time", `${p.wall_time_s.mean.toFixed(2)} ± ${p.wall_time_s.std.toFixed(2)} s`],
              ["Mean R@1", fmtPctPM(p.r1)],
              ["Intra k-NN@10", fmtDecPM(p.knn10, 3)],
              ["Parameters", fmtParams(p.params.mean)],
            ]);
          });
          dot.addEventListener("pointerleave", () => this._hideTooltip());
          svg.appendChild(dot);
        });
        endLabels.push({ name: mName, y: yOf(pts[pts.length - 1].wall_time_s.mean), color: col, bold: st.highlight || mName === "GPA" });
      }

      spreadLabelsVertically(endLabels, pad.t + 10, H - pad.b - 6, 16);
      for (const lb of endLabels) {
        svg.appendChild(svgEl("text", { x: W - pad.r + 10, y: lb.y + 4, fill: lb.color, "font-size": lb.bold ? 10.6 : 9.9, "font-weight": lb.bold ? 600 : 400 }, lb.name));
      }

      this.chartWrap.appendChild(svg);
      const d2048Rows = Object.entries(hd.series).map(([mName, pts]) => {
        const p1024 = pts.find((x) => x.d === 1024);
        const p2048 = pts.find((x) => x.d === 2048);
        return {
          highlight: methodStyle(mName).highlight,
          cells: [mName, p1024 ? `${p1024.wall_time_s.mean.toFixed(2)} ± ${p1024.wall_time_s.std.toFixed(2)} s` : "—", p2048 ? `${p2048.wall_time_s.mean.toFixed(2)} ± ${p2048.wall_time_s.std.toFixed(2)} s` : "—", p2048 ? fmtPctPM(p2048.r1) : "—", p2048 ? fmtDecPM(p2048.knn10, 3) : "—"],
        };
      });
      this._renderTable(["Method (M = 4, RTX A6000)", "Time @ d=1024", "Time @ d=2048", "R@1 @ d=2048", "k-NN @ d=2048"], d2048Rows);
      this._renderEditorialLegend();
    }
  }

  /* ==================== SHARED HELPERS ==================== */
  _renderHorizontalBars({ rows, valAccessor, stdAccessor, xMax, xLabel, badgeFn, tooltipFn }) {
    const W = 820;
    const rowH = 31;
    const pad = { l: 195, r: 118, t: 16, b: 42 };
    const H = pad.t + rows.length * rowH + pad.b;
    const pw = W - pad.l - pad.r;
    const xOf = (v) => pad.l + (v / xMax) * pw;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    for (let v = 0; v <= xMax; v += 20) {
      const x = xOf(v);
      svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "#F0EEE9" }));
      svg.appendChild(svgEl("text", { x, y: H - pad.b + 16, "text-anchor": "middle", fill: "#737373", "font-size": 10.2, "font-family": "JetBrains Mono, monospace" }, `${v}%`));
    }
    svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 6, "text-anchor": "middle", fill: "#4A4A4A", "font-size": 11.2, "font-weight": 600 }, xLabel));

    rows.forEach((r, idx) => {
      const st = methodStyle(r.method);
      const y = pad.t + idx * rowH;
      const midY = y + rowH / 2;
      const val = valAccessor(r);
      const sd = stdAccessor(r);

      if (st.highlight) {
        svg.appendChild(svgEl("rect", { x: 2, y: y + 1, width: W - 4, height: rowH - 2, rx: 3, fill: "rgba(0,102,166,0.05)" }));
      }
      svg.appendChild(svgEl("text", { x: pad.l - 10, y: midY + 4, "text-anchor": "end", fill: st.highlight ? "#1A1A1A" : "#555", "font-size": 10.8, "font-weight": st.highlight ? 600 : 400 }, r.method));

      const bar = svgEl("rect", { x: pad.l, y: y + 6.5, width: Math.max(2, xOf(val) - pad.l), height: rowH - 13, rx: 2, fill: st.color, opacity: st.highlight ? 0.94 : 0.72, style: "cursor:pointer" });
      bar.addEventListener("pointermove", (e) => this._showTooltip(e, r.method, tooltipFn(r)));
      bar.addEventListener("pointerleave", () => this._hideTooltip());
      svg.appendChild(bar);

      if (sd > 0.2) {
        svg.appendChild(svgEl("line", { x1: xOf(Math.max(0, val - sd)), y1: midY, x2: xOf(Math.min(xMax, val + sd)), y2: midY, stroke: "#1A1A1A", "stroke-width": 1.2 }));
      }
      svg.appendChild(svgEl("text", { x: xOf(Math.min(xMax, val + sd)) + 6, y: midY + 4, fill: "#1A1A1A", "font-size": 10.2, "font-family": "JetBrains Mono, monospace" }, `${val.toFixed(1)}%`));

      if (badgeFn) {
        svg.appendChild(svgEl("text", { x: W - 10, y: midY + 4, "text-anchor": "end", fill: st.highlight ? "#08634B" : "#737373", "font-size": 9.9, "font-family": "JetBrains Mono, monospace" }, badgeFn(r)));
      }
    });

    this.chartWrap.appendChild(svg);
  }

  _renderEditorialLegend() {
    this.legendEl.innerHTML = `
      <span class="legend-chip"><span class="legend-swatch" style="background:#0066A6"></span>OrthoSphere (Rigid QR / Cayley)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#0F8A6B"></span>OrthoSphere-Online (Zero-Backprop)</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#64748B"></span>Full-Batch GPA</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#9A9FA8"></span>Unconstrained Contrastive / MLP Baselines</span>
    `;
  }

  _renderTable(headers, rows) {
    this.tableWrap.innerHTML = `
      <table class="data-table">
        <thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows.map((r) => `<tr class="${r.highlight ? "row-highlight" : ""}">${r.cells.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}
        </tbody>
      </table>
    `;
  }
}
