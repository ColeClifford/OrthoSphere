import { Sphere3DSandbox } from "./sphere3d.js";
import { Theorem1Simulator } from "./theorem1_sim.js";
import { BenchmarksExplorer } from "./benchmarks.js";

function wireCopyButtons() {
  document.querySelectorAll(".copy-btn[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      const text = target.textContent.trim();
      try {
        await navigator.clipboard.writeText(text);
        const prev = btn.textContent;
        btn.textContent = "Copied";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = prev;
          btn.classList.remove("copied");
        }, 1600);
      } catch (_) {
        const range = document.createRange();
        range.selectNodeContents(target);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
      }
    });
  });
}

function wireNavScrollSpy() {
  const links = Array.from(document.querySelectorAll(".nav-links a[href^='#']"));
  const sections = links
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);
  if (!sections.length) return;

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          const id = `#${entry.target.id}`;
          links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === id));
        }
      }
    },
    { rootMargin: "-30% 0px -60% 0px" }
  );
  sections.forEach((s) => observer.observe(s));
}

function hydrateInlineMetrics(bundle) {
  const h = bundle.headlines;
  if (!h) return;
  const set = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };
  set("m-bridge-qr", `${(h.indirect_bridge_3d_text * 100).toFixed(1)}%`);
  if (h.indirect_bridge_vgg != null) set("m-bridge-vgg", `${(h.indirect_bridge_vgg * 100).toFixed(1)}%`);
  set("m-hotplug-qr", `${(h.hotplug_qr_3d_text * 100).toFixed(1)}%`);
  if (h.hotplug_wide_3d_text != null) set("m-hotplug-wide", `${(h.hotplug_wide_3d_text * 100).toFixed(1)}%`);
  set("m-hotplug-drift", `${(h.hotplug_drift * 100).toFixed(1)}%`);
  set("m-knn", h.rigid_knn10.toFixed(3));
  set("m-ns-ms", `${h.ns_ms_512.toFixed(3)} ms`);
  set("m-ns-speedup", `${Math.round(h.ns_speedup_512).toLocaleString()}×`);
}

async function bootstrap() {
  wireCopyButtons();
  wireNavScrollSpy();

  const simRoot = document.getElementById("theorem1-root");
  if (simRoot) {
    const sim = new Theorem1Simulator(simRoot);
    sim.init();
  }

  try {
    const res = await fetch("./data/benchmarks_bundle.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const bundle = await res.json();
    hydrateInlineMetrics(bundle);

    const benchRoot = document.getElementById("benchmarks-root");
    if (benchRoot) {
      const explorer = new BenchmarksExplorer(benchRoot, bundle);
      explorer.init();
    }
  } catch (err) {
    console.error("Failed to load benchmarks bundle:", err);
    const wrap = document.getElementById("bench-chart-wrap");
    if (wrap) {
      wrap.innerHTML = `<p style="color:#A63A12;font-size:0.88rem">Could not load <code>data/benchmarks_bundle.json</code>. Serve this folder over HTTP (<code>python3 -m http.server</code>).</p>`;
    }
  }

  const sphereRoot = document.getElementById("sphere-sandbox-root");
  if (sphereRoot) {
    try {
      const sandbox = new Sphere3DSandbox(sphereRoot);
      await sandbox.init();
    } catch (err) {
      console.error("Failed to initialize 3D Sphere Sandbox:", err);
      const vp = document.getElementById("sphere-viewport");
      if (vp) {
        vp.innerHTML = `<div style="padding:2rem;color:#737373;font-size:0.9rem">Interactive 3D sphere requires WebGL and HTTP serving (<code>python3 -m http.server</code>).</div>`;
      }
    }
  }

  // Optional instant section jump (for direct deep links without smooth-scroll lag)
  const qSec = new URLSearchParams(window.location.search).get("section");
  if (qSec) {
    const target = document.getElementById(qSec);
    if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
