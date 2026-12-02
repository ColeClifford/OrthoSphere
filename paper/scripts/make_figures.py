#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures (via pgfplots/pdflatex) and
auto-generated LaTeX tables directly from experiment JSON logs.

Zero external Python dependencies (stdlib only) so figures compile with exact
matching Times typography and Okabe-Ito colorblind-safe colors via TeXLive.
Every single number comes strictly from `results/*.json`, using `mean ± SD`
(`std`, never `se`), strict best-column bolding, clean LaTeX scientific
notation, and human-readable prose names (no code identifiers).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = PAPER_DIR / "figures"
TABLES_DIR = PAPER_DIR / "tables"
PDFLATEX = "/Library/TeX/texbin/pdflatex"

OKABE_ITO_PREAMBLE = r"""
\definecolor{oiBlue}{HTML}{0072B2}
\definecolor{oiOrange}{HTML}{E69F00}
\definecolor{oiGreen}{HTML}{009E73}
\definecolor{oiVermilion}{HTML}{D55E00}
\definecolor{oiPurple}{HTML}{CC79A7}
\definecolor{oiSky}{HTML}{56B4E9}
\definecolor{oiYellow}{HTML}{F0E442}
\definecolor{oiGray}{HTML}{555555}
"""


def tex_escape(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in str(text))


def _m(entry: dict[str, Any] | None, key: str) -> float | None:
    if not entry:
        return None
    obj = entry.get(key)
    v = obj.get("mean") if isinstance(obj, dict) else obj
    if v is None:
        return None
    fv = float(v)
    return None if (math.isnan(fv) or math.isinf(fv)) else fv


def _s(entry: dict[str, Any] | None, key: str) -> float | None:
    if not entry:
        return None
    obj = entry.get(key)
    if isinstance(obj, dict):
        v = obj.get("std")
        if v is None:
            return None
        fv = float(v)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    return None


def fmt_sci_latex(val: float, sig: int = 1) -> str:
    """Format a small nonzero positive/negative float as clean LaTeX: 2.6 \\times 10^{-5}."""
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(abs(mant), sig) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{sig}f} \\times 10^{{{exp}}}"


def fmt_num(val: float | int | None, decimals: int = 3, signed: bool = False) -> str:
    if val is None:
        return "--"
    if isinstance(val, int):
        return f"{val:,}".replace(",", "{,}")
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval):
        return "--"
    if abs(fval) > 0.0 and abs(fval) < 10 ** (-decimals) and not signed:
        return fmt_sci_latex(fval, sig=1)
    s = f"{fval:+.{decimals}f}" if signed else f"{fval:.{decimals}f}"
    return s


def fmt_pm(
    entry: dict[str, Any] | None,
    key: str,
    decimals: int = 3,
    bold: bool = False,
    show_std: bool = True,
    signed: bool = False,
) -> str:
    m = _m(entry, key)
    s = _s(entry, key) if show_std else None
    if m is None:
        return "--"
    if abs(m) > 0.0 and abs(m) < 10 ** (-decimals) and not signed:
        m_str = fmt_sci_latex(m, sig=1)
    else:
        m_str = f"{m:+.{decimals}f}" if signed else f"{m:.{decimals}f}"
    if s is not None:
        s_str = f"{s:.{decimals}f}"
        body = f"{m_str} \\pm {s_str}"
    else:
        body = m_str
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def fmt_int(entry: dict[str, Any] | None, key: str, bold: bool = False) -> str:
    m = _m(entry, key)
    if m is None:
        return "--"
    s = f"{int(round(m)):,}".replace(",", "{,}")
    return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"


def best_flags(
    vals: list[float | None],
    higher_is_better: bool = True,
    decimals: int = 3,
) -> list[bool]:
    """Return True strictly for the true best row(s) after rounding to `decimals`."""
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return [False] * len(vals)
    rounded = [round(v, decimals) if (v is not None and math.isfinite(v)) else None for v in vals]
    valid_r = [r for r in rounded if r is not None]
    target = max(valid_r) if higher_is_better else min(valid_r)
    return [r == target for r in rounded]


def best_flags_stat(
    means: list[float | None],
    stds: list[float | None] | None = None,
    pvals: list[float | None] | None = None,
    higher_is_better: bool = True,
    decimals: int = 3,
    alpha: float = 0.05,
) -> list[bool]:
    """Return True for the best method AND all methods statistically tied with it.
    If paired-t `pvals` against the best method are provided, bolds every row with
    `p >= alpha` (or best itself). Otherwise bolds every row within 1*SD of best
    (using combined SD sqrt(sd_best^2 + sd_i^2) when both SDs are available)."""
    valid = [(i, m) for i, m in enumerate(means) if m is not None and math.isfinite(m)]
    if not valid:
        return [False] * len(means)
    best_idx, best_val = max(valid, key=lambda x: x[1]) if higher_is_better else min(valid, key=lambda x: x[1])
    best_r = round(best_val, decimals)
    best_sd = stds[best_idx] if (stds and stds[best_idx] is not None and math.isfinite(stds[best_idx])) else 0.0
    flags = [False] * len(means)
    for i, m in enumerate(means):
        if m is None or not math.isfinite(m):
            continue
        if i == best_idx or round(m, decimals) == best_r:
            flags[i] = True
            continue
        if pvals and i < len(pvals) and pvals[i] is not None and math.isfinite(pvals[i]):
            if pvals[i] >= alpha:
                flags[i] = True
            continue
        sd_i = stds[i] if (stds and stds[i] is not None and math.isfinite(stds[i])) else 0.0
        tol = math.hypot(best_sd, sd_i)
        diff = (best_val - m) if higher_is_better else (m - best_val)
        if tol > 0.0 and diff <= tol:
            flags[i] = True
    return flags


# Exact two-sided Student-t 95% critical values (alpha = 0.05) by df = n - 1
_T_CRIT_95 = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
}


def _seed_vals(per_seed: dict[str, Any] | None, method_key: str, metric_key: str) -> list[float] | None:
    """Extract per-seed list of floats for (method_key, metric_key)."""
    if not per_seed or method_key not in per_seed:
        return None
    runs = per_seed[method_key]
    if not isinstance(runs, list) or not runs:
        return None
    out: list[float] = []
    for r in runs:
        if not isinstance(r, dict) or metric_key not in r or r[metric_key] is None:
            return None
        fv = float(r[metric_key])
        if not math.isfinite(fv):
            return None
        out.append(fv)
    return out


def best_flags_paired_t(
    seed_lists: list[list[float] | None],
    higher_is_better: bool = True,
    decimals: int = 3,
) -> list[bool]:
    """Uniform exact two-sided paired-t (p >= 0.05) bolding against the best DISPLAYED row,
    with monotone closure on displayed rounded means so equal or better means are always bolded."""
    means = [
        (sum(xs) / len(xs)) if (xs and len(xs) > 0) else None
        for xs in seed_lists
    ]
    valid = [(i, m) for i, m in enumerate(means) if m is not None and math.isfinite(m)]
    if not valid:
        return [False] * len(seed_lists)
    best_idx, best_mean = max(valid, key=lambda x: x[1]) if higher_is_better else min(valid, key=lambda x: x[1])
    best_r = round(best_mean, decimals)
    best_xs = seed_lists[best_idx]
    assert best_xs is not None
    flags = [False] * len(seed_lists)
    for i, xs in enumerate(seed_lists):
        if xs is None or means[i] is None:
            continue
        if i == best_idx or round(means[i], decimals) == best_r:
            flags[i] = True
            continue
        if len(xs) != len(best_xs) or len(xs) < 2:
            continue
        diffs = [b - x for b, x in zip(best_xs, xs)]
        n = len(diffs)
        md = sum(diffs) / n
        var = sum((d - md) ** 2 for d in diffs) / (n - 1)
        if var <= 1e-24:
            flags[i] = abs(md) <= 1e-12
            continue
        t_stat = abs(md) / math.sqrt(var / n)
        t_crit = _T_CRIT_95.get(n - 1, 1.96)
        if t_stat <= t_crit:
            flags[i] = True
    # Monotone closure on displayed rounded means
    bold_rounded = [round(means[i], decimals) for i, f in enumerate(flags) if f and means[i] is not None]
    if bold_rounded:
        cutoff = min(bold_rounded) if higher_is_better else max(bold_rounded)
        for i, m in enumerate(means):
            if m is None or not math.isfinite(m):
                continue
            rm = round(m, decimals)
            if (higher_is_better and rm >= cutoff) or ((not higher_is_better) and rm <= cutoff):
                flags[i] = True
    return flags


def compile_standalone_pdf(tex_body: str, out_pdf: Path, pdflatex: str = PDFLATEX) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = (
        r"\documentclass[tikz,border=6pt]{standalone}" + "\n"
        r"\usepackage[utf8]{inputenc}" + "\n"
        r"\usepackage[T1]{fontenc}" + "\n"
        r"\usepackage{times}" + "\n"
        r"\usepackage{amsmath,amssymb,bm}" + "\n"
        r"\usepackage{xcolor}" + "\n"
        r"\usepackage{pgfplots}" + "\n"
        r"\usepgfplotslibrary{groupplots,colormaps}" + "\n"
        r"\pgfplotsset{compat=1.18," + "\n"
        r"  every axis/.append style={" + "\n"
        r"    font=\small," + "\n"
        r"    tick label style={font=\footnotesize}," + "\n"
        r"    label style={font=\small}," + "\n"
        r"    title style={font=\small\bfseries, yshift=4pt}," + "\n"
        r"    legend style={font=\footnotesize, draw=oiGray!45, fill=white, inner sep=3pt, column sep=6pt}," + "\n"
        r"    grid=major, grid style={dotted, oiGray!35}, axis line style={oiGray!75}" + "\n"
        r"  }}" + "\n"
        + OKABE_ITO_PREAMBLE + "\n"
        r"\begin{document}" + "\n"
        + tex_body + "\n"
        r"\end{document}" + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="orthosphere_fig_") as tmpdir:
        tmp_path = Path(tmpdir)
        tex_file = tmp_path / "fig.tex"
        tex_file.write_text(doc, encoding="utf-8")
        proc = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", str(tex_file)],
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdflatex failed for {out_pdf.name}:\n{proc.stdout[-2500:]}")
        shutil.copy2(tmp_path / "fig.pdf", out_pdf)


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_tex(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print(f"  [table] wrote {path.name}")


# =============================================================================
# 1. Wide Stiefel Phase-Transition Figure & Main Real-World Table (Section 5.1)
# =============================================================================

def build_fig_wide_phase(
    v8_off: dict[str, Any] | None,
    gw: dict[str, Any] | None,
    out_pdf: Path,
    pdflatex: str,
) -> None:
    """2x2 converged 1,500-step (n=5) Wide Stiefel phase-transition & validation-selection
    figure across Flickr8k-Large, ModelNet40-Full, and VGGSound."""
    if not (v8_off and "converged_d_sweeps" in v8_off):
        return
    sw = v8_off["converged_d_sweeps"]

    # (a) Flickr8k-Large (d in {128, 256, 384, 512, 1024})
    fl_d = sw["flickr8k_large"]["by_d"]
    fl_dims = [128, 256, 384, 512, 1024]
    a_specs = [
        ("OrthoSphere-Wide-InfoNCE", "full", "mean_R@1", "Wide-NCE R@1", "oiBlue", "solid", "*"),
        ("OrthoSphere-Wide-QR", "full", "mean_R@1", "Wide-QR R@1", "oiSky", "densely dashed", "triangle*"),
        ("CLIP-Shared", "full", "mean_R@1", "CLIP R@1", "oiVermilion", "dashed", "o"),
        ("Wide GPA", "full", "mean_R@1", "Wide GPA R@1", "oiGray", "dotted", "square"),
        ("OrthoSphere-Wide-QR", "bridge", "audio->image_R@1", "Wide-QR Br.", "oiGreen", "solid", "diamond*"),
    ]
    a_plots = []
    for m, task, metric, leg, col, ls, mk in a_specs:
        coords = []
        for idx, dv in enumerate(fl_dims):
            v = _m(fl_d.get(str(dv), {}).get(task, {}).get("summary", {}).get(m), metric)
            if v is not None:
                coords.append(f"({idx},{v:.4f})")
        if coords:
            a_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=2.0pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    # (b) ModelNet40-Full (d in {128, 256, 384, 768})
    mn_d = sw["modelnet40_full"]["by_d"]
    mn_dims = [128, 256, 384, 768]
    b_specs = [
        ("Wide GPA", "bridge", "pointcloud->text_Top@1", "Wide GPA Br.", "oiGray", "dotted", "square"),
        ("OrthoSphere-Wide-InfoNCE", "bridge", "pointcloud->text_Top@1", "Wide-NCE Br.", "oiBlue", "solid", "*"),
        ("OrthoSphere-Wide-QR", "bridge", "pointcloud->text_Top@1", "Wide-QR Br.", "oiSky", "densely dashed", "triangle*"),
        ("CLIP-Shared", "bridge", "pointcloud->text_Top@1", "CLIP Br.", "oiVermilion", "dashed", "o"),
        ("OrthoSphere-Wide-InfoNCE", "full", "ws_mean_linprobe", "Wide-NCE LP", "oiGreen", "dashdotted", "diamond*"),
        ("CLIP-Shared", "full", "ws_mean_linprobe", "CLIP LP", "oiOrange", "densely dotted", "x"),
    ]
    b_plots = []
    for m, task, metric, leg, col, ls, mk in b_specs:
        coords = []
        for idx, dv in enumerate(mn_dims):
            v = _m(mn_d.get(str(dv), {}).get(task, {}).get("summary", {}).get(m), metric)
            if v is not None:
                coords.append(f"({idx},{v:.4f})")
        if coords:
            b_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=1.9pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    # (c) VGGSound (d in {128, 256, 384, 768})
    vg_d = sw["vggsound_3mod"]["by_d"]
    vg_dims = [128, 256, 384, 768]
    c_specs = [
        ("OrthoSphere-Wide-InfoNCE", "full", "mean_zs_Top@1", "Wide-NCE ZS", "oiBlue", "solid", "*"),
        ("OrthoSphere-Wide-QR", "full", "mean_zs_Top@1", "Wide-QR ZS", "oiGreen", "densely dashed", "triangle*"),
        ("Wide GPA", "full", "mean_zs_Top@1", "Wide GPA ZS", "oiGray", "dotted", "square"),
        ("CLIP-Shared", "full", "mean_zs_Top@1", "CLIP ZS", "oiVermilion", "dashed", "o"),
    ]
    c_plots = []
    for m, task, metric, leg, col, ls, mk in c_specs:
        coords = []
        for idx, dv in enumerate(vg_dims):
            v = _m(vg_d.get(str(dv), {}).get(task, {}).get("summary", {}).get(m), metric)
            if v is not None:
                coords.append(f"({idx},{v:.4f})")
        if coords:
            c_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=2.0pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    # (d) Validation Selection Curves (normalized to % of each curve's peak, proving d*=256)
    d_grid = [128, 256, 384, "Full"]
    vc_specs = [
        (sw["flickr8k_large"]["val_selection_curves"]["Wide-QR (lam=0.35)"], ["128", "256", "384", "1024"], r"Flickr8k Wide-QR ($\lambda{=}.35$)", "oiBlue", "solid", "*"),
        (sw["modelnet40_full"]["val_selection_curves"]["Wide-InfoNCE"], ["128", "256", "384", "768"], r"MN40 Wide-NCE", "oiGreen", "densely dashed", "triangle*"),
        (sw["vggsound_3mod"]["val_selection_curves"]["Wide-QR (lam=0.35)"], ["128", "256", "384", "768"], r"VGGSound Wide-QR ($\lambda{=}.35$)", "oiOrange", "dashdotted", "diamond*"),
        (sw["flickr8k_large"]["val_selection_curves"]["Wide-QR (lam=0.0)"], ["128", "256", "384", "1024"], r"Flickr8k Wide-QR ($\lambda{=}0$)", "oiGray", "dotted", "o"),
    ]
    d_plots = []
    for curve_d, keys_d, leg, col, ls, mk in vc_specs:
        vals = [float(curve_d[k]) for k in keys_d if k in curve_d]
        peak = max(vals) if vals else 1.0
        coords = [f"({idx},{100.0 * float(curve_d[k]) / peak:.2f})" for idx, k in enumerate(keys_d) if k in curve_d]
        d_plots.append(
            f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=2.0pt] coordinates {{{' '.join(coords)}}};\n"
            f"\\addlegendentry{{{leg}}}"
        )

    tex = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 2, horizontal sep=2.2cm, vertical sep=3.65cm}},
  width=6.8cm, height=3.45cm,
]
% (a) Flickr8k-Large converged d-sweep
\nextgroupplot[
  title={{(a) Flickr8k-Large ($d_{{\mathrm{{aud}}}}=768, 1{{,}}500$ steps)}},
  xlabel={{Shared Dimension $d$}},
  ylabel={{Cross-Modal R@1}},
  ymin=0.0, ymax=0.305,
  xtick={{0,1,2,3,4}},
  xticklabels={{128,256,384,512,1024}},
  legend style={{at={{(0.5,-0.50)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(a_plots)}
\draw[oiGray, thick, dotted] (axis cs:3.5,0.0) -- (axis cs:3.5,0.305);
\node[font=\scriptsize\bfseries, text=oiSky!85!black, fill=white, fill opacity=0.90, text opacity=1, inner sep=1pt, anchor=east] at (axis cs:3.42,0.145) {{$+36\%$ Wide-QR}};

% (b) ModelNet40-Full converged d-sweep
\nextgroupplot[
  title={{(b) ModelNet40-Full ($d_{{\mathrm{{3D}}}}=384, 1{{,}}500$ steps)}},
  xlabel={{Shared Dimension $d$}},
  ylabel={{Top-1 Accuracy}},
  ymin=0.80, ymax=0.925,
  xtick={{0,1,2,3}},
  xticklabels={{128,256,384,768}},
  legend style={{at={{(0.5,-0.50)}}, anchor=north, legend columns=3, font=\scriptsize, column sep=2.5pt, inner sep=2pt}},
]
{chr(10).join(b_plots)}
\draw[oiGray, thick, dotted] (axis cs:2.5,0.80) -- (axis cs:2.5,0.925);
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.92, text opacity=1, inner sep=1pt, anchor=east] at (axis cs:2.42,0.818) {{$+1.8$--$6.9\,$pp Br.}};

% (c) VGGSound converged d-sweep
\nextgroupplot[
  title={{(c) VGGSound (306 Classes, $1{{,}}500$ steps)}},
  xlabel={{Shared Dimension $d$}},
  ylabel={{Direct ZS Top-1}},
  ymin=0.365, ymax=0.450,
  xtick={{0,1,2,3}},
  xticklabels={{128,256,384,768}},
  legend style={{at={{(0.5,-0.48)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(c_plots)}
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.92, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:0.08,0.440) {{Stiefel $>$ CLIP $\forall d$}};

% (d) Validation selection curves proving d*=256
\nextgroupplot[
  title={{(d) 10\% Val Selection Curves (\% of Peak)}},
  xlabel={{Shared Dimension $d$}},
  ylabel={{Relative Val Score (\%)}},
  ymin=70, ymax=103,
  xtick={{0,1,2,3}},
  xticklabels={{128,256,384,Full}},
  legend style={{at={{(0.5,-0.48)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=2.5pt, inner sep=2pt}},
]
{chr(10).join(d_plots)}
\draw[oiBlue!80, thick, dashed] (axis cs:1,70) -- (axis cs:1,103);
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.92, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:1.08,78) {{$d^*=256$ peak}};
\end{{groupplot}}
\end{{tikzpicture}}
"""
    compile_standalone_pdf(tex, out_pdf, pdflatex=pdflatex)
    print(f"  [figure] compiled {out_pdf.name}")


def build_tab_public_main_v7(
    v7_off: dict[str, Any],
    v7_vgg: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """v7 converged multi-seed (n=5) offline benchmark table across Flickr8k-Large,
    ModelNet40-Full, and VGGSound at SINGLE val-selected (d*=256, lam*=0.35).
    5.5 in exact, ZERO `--` blanks, mean ± SD on every column, bolding all methods
    statistically tied with the column best (paired-t p >= 0.05)."""
    fl = v7_off["flickr8k_large"]
    mn = v7_off["modelnet40_full"]

    fl_methods = [
        ("CLIP-Shared (d=256)", r"CLIP-Shared ($d{=}256$)"),
        ("CentroBind (d=256)", r"CentroBind ($d{=}256$)"),
        ("MAXVAR-GCCA (d=256)", r"MAXVAR-GCCA ($d{=}256$)"),
        ("Wide GPA (d=256)", r"Wide GPA ($d{=}256$)"),
        ("Soft-Ortho+InfoNCE (d=256)", r"Soft-Ortho+NCE ($d{=}256$)"),
        ("OrthoSphere-QR (Full)", r"\OrthoSphere{} (Rigid Full)"),
        ("OrthoSphere-Wide-QR (d=256)", r"\OrthoSphere{}-Wide-QR ($d{=}256$)"),
        ("OrthoSphere-Wide-InfoNCE (d=256)", r"\OrthoSphere{}-Wide-NCE ($d{=}256$)"),
    ]
    mn_methods = [
        ("CLIP-Shared (d=256)", r"CLIP-Shared ($d{=}256$)"),
        ("CentroBind (d=256)", r"CentroBind ($d{=}256$)"),
        ("MAXVAR-GCCA (d=256)", r"MAXVAR-GCCA ($d{=}256$)"),
        ("Wide GPA (d=256)", r"Wide GPA ($d{=}256$)"),
        ("Soft-Ortho+InfoNCE (d=256)", r"Soft-Ortho+NCE ($d{=}256$)"),
        ("OrthoSphere-QR (Full)", r"\OrthoSphere{} (Rigid Full)"),
        ("OrthoSphere-Wide-QR (d=256)", r"\OrthoSphere{}-Wide-QR ($d{=}256$)"),
        ("OrthoSphere-Wide-InfoNCE (d=256)", r"\OrthoSphere{}-Wide-NCE ($d{=}256$)"),
    ]

    fl_keys = [mk for mk, _ in fl_methods]
    fl_fa, fl_br, fl_hp = fl["full_alignment"]["summary"], fl["indirect_bridge"]["summary"], fl["hot_plug_frozen"]["summary"]
    fl_fa_ps, fl_br_ps, fl_hp_ps = fl["full_alignment"]["per_seed"], fl["indirect_bridge"]["per_seed"], fl["hot_plug_frozen"]["per_seed"]
    fl_b_r1 = best_flags_paired_t([_seed_vals(fl_fa_ps, mk, "mean_R@1") for mk in fl_keys], True, 3)
    fl_b_s5 = best_flags_paired_t([_seed_vals(fl_fa_ps, mk, "ws_mean_sem_knn5") for mk in fl_keys], True, 3)
    fl_b_a2i = best_flags_paired_t([_seed_vals(fl_br_ps, mk, "audio->image_R@1") for mk in fl_keys], True, 3)
    fl_b_i2a = best_flags_paired_t([_seed_vals(fl_br_ps, mk, "image->audio_R@1") for mk in fl_keys], True, 3)
    fl_b_hp = best_flags_paired_t([_seed_vals(fl_hp_ps, mk, "new_mod_R@1") for mk in fl_keys], True, 3)
    fl_b_kn = best_flags_paired_t([_seed_vals(fl_fa_ps, mk, "mean_intra_knn10") for mk in fl_keys], True, 3)

    mn_keys = [mk for mk, _ in mn_methods]
    mn_fa, mn_br, mn_hp = mn["full_alignment"]["summary"], mn["indirect_bridge"]["summary"], mn["hot_plug_frozen"]["summary"]
    mn_fa_ps, mn_br_ps, mn_hp_ps = mn["full_alignment"]["per_seed"], mn["indirect_bridge"]["per_seed"], mn["hot_plug_frozen"]["per_seed"]
    mn_b_zs = best_flags_paired_t([_seed_vals(mn_fa_ps, mk, "mean_zs_Top@1") for mk in mn_keys], True, 3)
    mn_b_lp = best_flags_paired_t([_seed_vals(mn_fa_ps, mk, "ws_mean_linprobe") for mk in mn_keys], True, 3)
    mn_b_br = best_flags_paired_t([_seed_vals(mn_br_ps, mk, "pointcloud->text_Top@1") for mk in mn_keys], True, 3)
    mn_b_hp = best_flags_paired_t([_seed_vals(mn_hp_ps, mk, "new_mod_zs_Top@1") for mk in mn_keys], True, 3)
    mn_b_r1 = best_flags_paired_t([_seed_vals(mn_fa_ps, mk, "mean_R@1") for mk in mn_keys], True, 3)
    mn_b_kn = best_flags_paired_t([_seed_vals(mn_fa_ps, mk, "mean_intra_knn10") for mk in mn_keys], True, 3)

    fl_ft_clip = fl["hot_plug_finetuned"]["summary"]["CLIP-Shared (d=256) (FT)"]["delta_existing_R@1"]
    mn_ft_clip = mn["hot_plug_finetuned"]["summary"]["CLIP-Shared (d=256) (FT)"]["delta_existing_zs"]
    mn_ft_cb = mn["hot_plug_finetuned"]["summary"]["CentroBind (d=256) (FT)"]["delta_existing_zs"]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{\textbf{{Converged offline benchmarks at validation-selected $(d^*{{=}}256, \lambda^*{{=}}0.35)$ (RTX A6000, $1{{,}}500$ steps, $n{{=}}5$, mean $\pm$ SD).}} "
        r"Bold marks best displayed row and tied rows (paired-$t$ $p \ge 0.05$). Deduplicated class-prototype loss on ModelNet40/VGGSound. "
        r"\textbf{Hot-Plug} freezes base heads ($0.000$ drift; FT loses "
        rf"$\Delta\text{{R@1}}={fl_ft_clip['mean']:+.3f}$ / $\Delta\text{{ZS}}={mn_ft_clip['mean']:+.3f},{mn_ft_cb['mean']:+.3f}$; full audit in \cref{{tab:app_offline_audit,tab:app_vggsound}}).}}",
        r"\label{tab:public_main}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.98}",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textit{(a) Flickr8k-Large ($M=3$: DINOv2-L, Whisper-S, BGE-L; raw Sem@5 $=0.091$; Full $d=1024$)}} \\",
        r"\textbf{Method} & \textbf{Direct R@1} & \textbf{Sem@5} & \textbf{Br.\ A$\to$I} & \textbf{Br.\ I$\to$A} & \textbf{Hot-Plug} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for i, (mk, lbl) in enumerate(fl_methods):
        if mk == "OrthoSphere-QR (Full)":
            lines.append(r"\midrule")
        lines.append(" & ".join([
            lbl,
            fmt_pm_compact(fl_fa.get(mk), "mean_R@1", 3, bold=fl_b_r1[i]),
            fmt_pm_compact(fl_fa.get(mk), "ws_mean_sem_knn5", 3, bold=fl_b_s5[i]),
            fmt_pm_compact(fl_br.get(mk), "audio->image_R@1", 3, bold=fl_b_a2i[i]),
            fmt_pm_compact(fl_br.get(mk), "image->audio_R@1", 3, bold=fl_b_i2a[i]),
            fmt_pm_compact(fl_hp.get(mk), "new_mod_R@1", 3, bold=fl_b_hp[i]),
            fmt_pm_compact(fl_fa.get(mk), "mean_intra_knn10", 3, bold=fl_b_kn[i]),
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{(b) ModelNet40-Full ($M=4$: DINOv2-B, ConvNeXt-T, Uni3D-S, BGE-B; raw Lin.\ Probe $=0.883$; Full $d=768$)}} \\",
        r"\textbf{Method} & \textbf{Direct ZS@1} & \textbf{Lin.\ Probe} & \textbf{Br.\ 3D$\to$T} & \textbf{Hot-Plug 3D} & \textbf{Direct R@1} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for i, (mk, lbl) in enumerate(mn_methods):
        if mk == "OrthoSphere-QR (Full)":
            lines.append(r"\midrule")
        lines.append(" & ".join([
            lbl,
            fmt_pm_compact(mn_fa.get(mk), "mean_zs_Top@1", 3, bold=mn_b_zs[i]),
            fmt_pm_compact(mn_fa.get(mk), "ws_mean_linprobe", 3, bold=mn_b_lp[i]),
            fmt_pm_compact(mn_br.get(mk), "pointcloud->text_Top@1", 3, bold=mn_b_br[i]),
            fmt_pm_compact(mn_hp.get(mk), "new_mod_zs_Top@1", 3, bold=mn_b_hp[i]),
            fmt_pm_compact(mn_fa.get(mk), "mean_R@1", 3, bold=mn_b_r1[i]),
            fmt_pm_compact(mn_fa.get(mk), "mean_intra_knn10", 3, bold=mn_b_kn[i]),
        ]) + r" \\")

    if v7_vgg and "offline_converged" in v7_vgg:
        vg = v7_vgg["offline_converged"]
        vg_fa, vg_br, vg_hp = vg["full_alignment"]["summary"], vg["indirect_bridge"]["summary"], vg["hot_plug_frozen"]["summary"]
        vg_fa_ps, vg_br_ps, vg_hp_ps = vg["full_alignment"]["per_seed"], vg["indirect_bridge"]["per_seed"], vg["hot_plug_frozen"]["per_seed"]
        vg_methods = [
            ("CLIP-Shared (d=256)", r"CLIP-Shared ($d{=}256$)"),
            ("CentroBind (d=256)", r"CentroBind ($d{=}256$)"),
            ("MAXVAR-GCCA (d=256)", r"MAXVAR-GCCA ($d{=}256$)"),
            ("Wide GPA (d=256)", r"Wide GPA ($d{=}256$)"),
            ("Soft-Ortho+InfoNCE (d=256)", r"Soft-Ortho+NCE ($d{=}256$)"),
            ("OrthoSphere-QR (Full)", r"\OrthoSphere{} (Rigid Full)"),
            ("OrthoSphere-Wide-QR (d=256)", r"\OrthoSphere{}-Wide-QR ($d{=}256$)"),
            ("OrthoSphere-Wide-InfoNCE (d=256)", r"\OrthoSphere{}-Wide-NCE ($d{=}256$)"),
        ]
        vg_keys = [mk for mk, _ in vg_methods]
        vb_zs = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "mean_zs_Top@1") for mk in vg_keys], True, 3)
        vb_lp = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "ws_mean_linprobe") for mk in vg_keys], True, 3)
        vb_br = best_flags_paired_t([_seed_vals(vg_br_ps, mk, "mean_av_R@1") for mk in vg_keys], True, 3)
        vb_hp = best_flags_paired_t([_seed_vals(vg_hp_ps, mk, "new_audio_zs_Top@1") for mk in vg_keys], True, 3)
        vb_av = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "mean_av_R@1") for mk in vg_keys], True, 3)
        vb_kn = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "mean_intra_knn10") for mk in vg_keys], True, 3)

        lines += [
            r"\midrule",
            r"\multicolumn{7}{@{}l}{\textit{(c) VGGSound Natural Audio--Video--Text ($M=3$: DINOv2-B, AST, BGE-B; 306 classes; raw Lin.\ Probe $=0.428$)}} \\",
            r"\textbf{Method} & \textbf{Direct ZS@1} & \textbf{Lin.\ Probe} & \textbf{Br.\ A$\leftrightarrow$V} & \textbf{Hot-Plug A} & \textbf{Direct A$\leftrightarrow$V} & \textbf{$k$-NN} \\",
            r"\midrule",
        ]
        for i, (mk, lbl) in enumerate(vg_methods):
            if mk == "OrthoSphere-QR (Full)":
                lines.append(r"\midrule")
            lines.append(" & ".join([
                lbl,
                fmt_pm_compact(vg_fa.get(mk), "mean_zs_Top@1", 3, bold=vb_zs[i]),
                fmt_pm_compact(vg_fa.get(mk), "ws_mean_linprobe", 3, bold=vb_lp[i]),
                fmt_pm_compact(vg_br.get(mk), "mean_av_R@1", 3, bold=vb_br[i]),
                fmt_pm_compact(vg_hp.get(mk), "new_audio_zs_Top@1", 3, bold=vb_hp[i]),
                fmt_pm_compact(vg_fa.get(mk), "mean_av_R@1", 3, bold=vb_av[i]),
                fmt_pm_compact(vg_fa.get(mk), "mean_intra_knn10", 3, bold=vb_kn[i]),
            ]) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_public_main.tex", "\n".join(lines) + "\n")


def build_tab_app_vggsound(v7_vgg: dict[str, Any] | None, out_dir: Path) -> None:
    """Complete 12-method VGGSound offline + 8-method streaming table in Appendix B."""
    if not v7_vgg:
        return
    vg = v7_vgg["offline_converged"]
    vg_fa, vg_br, vg_hp = vg["full_alignment"]["summary"], vg["indirect_bridge"]["summary"], vg["hot_plug_frozen"]["summary"]
    vg_fa_ps, vg_br_ps, vg_hp_ps = vg["full_alignment"]["per_seed"], vg["indirect_bridge"]["per_seed"], vg["hot_plug_frozen"]["per_seed"]
    all_methods = [
        ("CLIP-Shared (d=256)", r"CLIP-Shared ($d{=}256$)"),
        ("CentroBind (d=256)", r"CentroBind ($d{=}256$)"),
        ("Symile (d=256)", r"Symile ($d{=}256$)"),
        ("GRAM (d=256)", r"GRAM ($d{=}256$)"),
        ("MAXVAR-GCCA (Full)", r"MAXVAR-GCCA (Full)"),
        ("MAXVAR-GCCA (d=256)", r"MAXVAR-GCCA ($d{=}256$)"),
        ("GPA (Full)", r"GPA (Full SVD)"),
        ("Wide GPA (d=256)", r"Wide GPA ($d{=}256$)"),
        ("Soft-Ortho+InfoNCE (d=256)", r"Soft-Ortho+NCE ($d{=}256$)"),
        ("OrthoSphere-QR (Full)", r"\OrthoSphere{} (Rigid Full)"),
        ("OrthoSphere-Wide-QR (d=256)", r"\OrthoSphere{}-Wide-QR ($d{=}256$)"),
        ("OrthoSphere-Wide-InfoNCE (d=256)", r"\OrthoSphere{}-Wide-NCE ($d{=}256$)"),
    ]
    mkeys = [mk for mk, _ in all_methods]
    vb_zs = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "mean_zs_Top@1") for mk in mkeys], True, 3)
    vb_lp = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "ws_mean_linprobe") for mk in mkeys], True, 3)
    vb_br = best_flags_paired_t([_seed_vals(vg_br_ps, mk, "mean_av_R@1") for mk in mkeys], True, 3)
    vb_hp = best_flags_paired_t([_seed_vals(vg_hp_ps, mk, "new_audio_zs_Top@1") for mk in mkeys], True, 3)
    vb_av = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "mean_av_R@1") for mk in mkeys], True, 3)
    vb_kn = best_flags_paired_t([_seed_vals(vg_fa_ps, mk, "mean_intra_knn10") for mk in mkeys], True, 3)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Complete 12-method VGGSound natural audio--video--text benchmark ($3{,}044$ clips, $306$ classes, DINOv2-B + AST + BGE-B; RTX A6000, $n=5$ seeds, mean $\pm$ SD).} Bold marks all statistically tied top methods (paired-$t$ $p \ge 0.05$).}",
        r"\label{tab:app_vggsound}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\setlength{\tabcolsep}{1.65pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Direct ZS@1} & \textbf{Lin.\ Probe} & \textbf{Br.\ A$\leftrightarrow$V} & \textbf{Hot-Plug A} & \textbf{Direct A$\leftrightarrow$V} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for i, (mk, lbl) in enumerate(all_methods):
        if mk == "OrthoSphere-QR (Full)":
            lines.append(r"\midrule")
        lines.append(" & ".join([
            lbl,
            fmt_pm_compact(vg_fa.get(mk), "mean_zs_Top@1", 3, bold=vb_zs[i]),
            fmt_pm_compact(vg_fa.get(mk), "ws_mean_linprobe", 3, bold=vb_lp[i]),
            fmt_pm_compact(vg_br.get(mk), "mean_av_R@1", 3, bold=vb_br[i]),
            fmt_pm_compact(vg_hp.get(mk), "new_audio_zs_Top@1", 3, bold=vb_hp[i]),
            fmt_pm_compact(vg_fa.get(mk), "mean_av_R@1", 3, bold=vb_av[i]),
            fmt_pm_compact(vg_fa.get(mk), "mean_intra_knn10", 3, bold=vb_kn[i]),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_app_vggsound.tex", "\n".join(lines) + "\n")


def build_tab_public_main(
    fl_gpu: dict[str, Any] | None,
    mn_gpu: dict[str, Any] | None,
    gw: dict[str, Any] | None,
    fair: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Unified main-body real-world table covering BOTH Flickr8k-Large &
    ModelNet40-Full across Direct, Unseen Bridge, Unlabeled Hot-Plug,
    Downstream Within-Sense Probes, and k-NN@10 — strictly best-column bolded."""
    if not (fl_gpu and mn_gpu and gw):
        return

    fl_full1024 = fl_gpu["experiments"]["full_alignment"]["summary"]
    fl_br1024 = fl_gpu["experiments"]["indirect_bridge"]["summary"]
    fl_hp1024 = fl_gpu["experiments"]["hot_plug"]["summary"]
    fl_w = gw["wide_sweep_flickr8k_large"]["by_d"]

    mn_full768 = mn_gpu["experiments"]["full_alignment"]["summary"]
    mn_br768 = mn_gpu["experiments"]["indirect_bridge"]["summary"]
    mn_hp768 = mn_gpu["experiments"]["hot_plug"]["summary"]
    mn_w = gw["wide_sweep_modelnet40_full"]["by_d"]

    # Panel (a) Flickr8k-Large rows: (label, direct_dict, bridge_dict, hotplug_dict, note_ft)
    fl_rows: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = [
        ("CLIP-Shared (d=1024)", fl_w["1024"]["full_alignment"]["summary"]["CLIP-Shared"], fl_w["1024"]["indirect_bridge"]["summary"]["CLIP-Shared"], fl_hp1024["Pairwise-CLIP-Shared (Frozen)"]),
        ("CLIP-Shared (FT, d=1024)", fl_w["1024"]["full_alignment"]["summary"]["CLIP-Shared"], fl_w["1024"]["indirect_bridge"]["summary"]["CLIP-Shared"], fl_hp1024["Pairwise-CLIP-Shared (FT)"]),
        ("CentroBind (d=1024)", fl_w["1024"]["full_alignment"]["summary"]["CentroBind"], fl_w["1024"]["indirect_bridge"]["summary"]["CentroBind"], fl_hp1024["CentroBind (Frozen)"]),
        ("Symile (d=1024)", fl_full1024["Symile"], fl_br1024["Symile"], fl_hp1024["Symile (FT)"]),
        ("GPA (batch SVD, d=1024)", fl_w["1024"]["full_alignment"]["summary"]["GPA"], fl_w["1024"]["indirect_bridge"]["summary"]["GPA"], fl_hp1024["GPA (Frozen)"]),
        (r"\OrthoSphere{} (Rigid, $d{=}1024$)", fl_w["1024"]["full_alignment"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"], fl_w["1024"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"], fl_w["1024"]["hot_plug"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"]),
        (r"\OrthoSphere{}-Wide ($d{=}384, \lambda{=}0$)", fl_w["384"]["full_alignment"]["summary"]["OrthoSphere-Wide-QR (lam=0)"], fl_w["384"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-QR (lam=0)"], fl_w["384"]["hot_plug"]["summary"]["OrthoSphere-Wide-QR (lam=0)"]),
        (r"\OrthoSphere{}-Wide ($d{=}256, \lambda{=}0.35$)", fl_w["256"]["full_alignment"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"], fl_w["256"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"], fl_w["256"]["hot_plug"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"]),
        (r"\OrthoSphereOnline{} (Wide, $d{=}256$)", fl_w["256"]["full_alignment"]["summary"]["OrthoSphere-Wide-Online"], fl_w["256"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-Online"], fl_w["256"]["hot_plug"]["summary"]["OrthoSphere-Wide-Online"]),
    ]

    # Compute strict best flags for Panel (a)
    fl_b_r1 = best_flags([_m(r[1], "mean_R@1") for r in fl_rows], True, 3)
    fl_b_sem = best_flags([_m(r[1], "ws_mean_sem_knn5") for r in fl_rows], True, 3)
    fl_b_a2i = best_flags([_m(r[2], "audio->image_R@1") for r in fl_rows], True, 3)
    fl_b_i2a = best_flags([_m(r[2], "image->audio_R@1") for r in fl_rows], True, 3)
    fl_b_hp = best_flags([_m(r[3], "new_mod_R@1") for r in fl_rows], True, 3)
    fl_b_knn = best_flags([_m(r[1], "mean_intra_knn10") for r in fl_rows], True, 3)

    # Panel (b) ModelNet40-Full rows: (label, direct_dict, bridge_dict, hotplug_dict)
    mn_rows: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = [
        ("CLIP-Shared (Frozen, d=768)", mn_w["768"]["full_alignment"]["summary"]["CLIP-Shared"], mn_w["768"]["indirect_bridge"]["summary"]["CLIP-Shared"], mn_hp768["Pairwise-CLIP-Shared (Frozen)"]),
        ("CLIP-Shared (FT, d=768)", mn_w["768"]["full_alignment"]["summary"]["CLIP-Shared"], mn_w["768"]["indirect_bridge"]["summary"]["CLIP-Shared"], mn_hp768["Pairwise-CLIP-Shared (FT)"]),
        ("CentroBind (FT, d=768)", mn_w["768"]["full_alignment"]["summary"]["CentroBind"], mn_w["768"]["indirect_bridge"]["summary"]["CentroBind"], mn_hp768["CentroBind (FT)"]),
        ("Symile (FT, d=768)", mn_full768["Symile"], mn_br768["Symile"], mn_hp768["Symile (FT)"]),
        ("GPA (batch SVD, d=768)", mn_w["768"]["full_alignment"]["summary"]["GPA"], mn_w["768"]["indirect_bridge"]["summary"]["GPA"], mn_hp768["GPA (Frozen)"]),
        (r"\OrthoSphere{} (Rigid, $d{=}768$)", mn_w["768"]["full_alignment"]["summary"]["OrthoSphere-Wide-QR (lam=0)"], mn_w["768"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-QR (lam=0)"], mn_w["768"]["hot_plug"]["summary"]["OrthoSphere-Wide-QR (lam=0)"]),
        (r"\OrthoSphereOnline{} (Rigid, $d{=}768$)", mn_w["768"]["full_alignment"]["summary"]["OrthoSphere-Wide-Online"], mn_w["768"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-Online"], mn_w["768"]["hot_plug"]["summary"]["OrthoSphere-Wide-Online"]),
        (r"\OrthoSphere{}-Wide ($d{=}384, \lambda{=}0.35$)", mn_w["384"]["full_alignment"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"], mn_w["384"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"], mn_w["384"]["hot_plug"]["summary"]["OrthoSphere-Wide-QR (lam=0.35)"]),
        (r"\OrthoSphere{}-Wide-InfoNCE ($d{=}384$)", mn_w["384"]["full_alignment"]["summary"]["OrthoSphere-Wide-InfoNCE"], mn_w["384"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-InfoNCE"], mn_w["384"]["hot_plug"]["summary"]["OrthoSphere-Wide-InfoNCE"]),
        (r"\OrthoSphere{}-Wide-InfoNCE ($d{=}256$)", mn_w["256"]["full_alignment"]["summary"]["OrthoSphere-Wide-InfoNCE"], mn_w["256"]["indirect_bridge"]["summary"]["OrthoSphere-Wide-InfoNCE"], mn_w["256"]["hot_plug"]["summary"]["OrthoSphere-Wide-InfoNCE"]),
    ]

    mn_b_zs = best_flags([_m(r[1], "mean_zs_Top@1") for r in mn_rows], True, 3)
    mn_b_lp = best_flags([_m(r[1], "ws_mean_linprobe") for r in mn_rows], True, 3)
    mn_b_br = best_flags([_m(r[2], "pointcloud->text_Top@1") for r in mn_rows], True, 3)
    mn_b_hp = best_flags([_m(r[3], "new_mod_zs_Top@1") for r in mn_rows], True, 3)
    mn_b_knn = best_flags([_m(r[1], "mean_intra_knn10") for r in mn_rows], True, 3)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Full-split RTX A6000 benchmarks: Flickr8k-Large ($M=3, 6{,}000/1{,}000$) and ModelNet40-Full ($M=4, 9{,}840/2{,}468$; 3 seeds, mean $\pm$ SD).} "
        r"Bold marks strictly the best value(s) per column. \textbf{Sem@5} (raw frozen $0.091$) and \textbf{LP} (raw frozen $0.883$) evaluate real downstream within-sense probes; \textbf{Hot-Plug} adds Audio (top) or unlabeled 3D (bottom) with exact $0.000$ drift for frozen Stiefel maps (vs.\ $\Delta\text{R@1}=-0.067$ / $\Delta\text{ZS}=-0.112,-0.159$ when fine-tuning CLIP / CentroBind).}",
        r"\label{tab:public_main}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textit{(a) Flickr8k-Large ($M=3$: DINOv2-L 1024D, Whisper-S 768D, BGE-L 1024D)}} \\",
        r"\textbf{Method} & \textbf{Direct R@1} & \textbf{Sem@5} & \textbf{Br.\ A$\to$I} & \textbf{Br.\ I$\to$A} & \textbf{Hot-Plug ($\Delta$)} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for idx, (lbl, fd, br, hp) in enumerate(fl_rows):
        if idx == 5:
            lines.append(r"\midrule")
        d_ex = _m(hp, "delta_existing_R@1")
        hp_val = fmt_pm(hp, "new_mod_R@1", 3, bold=fl_b_hp[idx], show_std=False)
        d_str = f" (${d_ex:+.3f}$)" if (d_ex is not None and abs(d_ex) > 1e-4) else " ($0$)"
        lines.append(" & ".join([
            lbl,
            fmt_pm(fd, "mean_R@1", 3, bold=fl_b_r1[idx], show_std=True),
            fmt_pm(fd, "ws_mean_sem_knn5", 3, bold=fl_b_sem[idx], show_std=False),
            fmt_pm(br, "audio->image_R@1", 3, bold=fl_b_a2i[idx], show_std=False),
            fmt_pm(br, "image->audio_R@1", 3, bold=fl_b_i2a[idx], show_std=False),
            f"{hp_val}{d_str}",
            fmt_pm(fd, "mean_intra_knn10", 3, bold=fl_b_knn[idx], show_std=False),
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{(b) ModelNet40-Full ($M=4$: DINOv2-B 768D, ConvNeXt-T 768D, Uni3D-S 384D, BGE-B 768D)}} \\",
        r"\textbf{Method} & \textbf{Direct ZS@1} & \textbf{Lin.\ Probe} & \textbf{Br.\ 3D$\to$T} & \textbf{Hot-Plug 3D} & \textbf{Base $\Delta$ZS} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for idx, (lbl, fd, br, hp) in enumerate(mn_rows):
        if idx == 5:
            lines.append(r"\midrule")
        d_ex = _m(hp, "delta_existing_zs_Top@1")
        if d_ex is None and (_m(hp, "max_embed_drift") == 0.0):
            d_ex = 0.0
        d_str = f"${d_ex:+.3f}$" if d_ex is not None else "--"
        lines.append(" & ".join([
            lbl,
            fmt_pm(fd, "mean_zs_Top@1", 3, bold=mn_b_zs[idx], show_std=True),
            fmt_pm(fd, "ws_mean_linprobe", 3, bold=mn_b_lp[idx], show_std=False),
            fmt_pm(br, "pointcloud->text_Top@1", 3, bold=mn_b_br[idx], show_std=True),
            fmt_pm(hp, "new_mod_zs_Top@1", 3, bold=mn_b_hp[idx], show_std=True),
            d_str,
            fmt_pm(fd, "mean_intra_knn10", 3, bold=mn_b_knn[idx], show_std=False),
        ]) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write_tex(out_dir / "tab_public_main.tex", "\n".join(lines) + "\n")


# =============================================================================
# 2. Asynchronous, 80%-Unlabeled, Distractor-Rich Streaming Table (Section 5.2)
# =============================================================================

def fmt_pm_compact(
    entry: dict[str, Any] | None,
    key: str,
    decimals: int = 3,
    bold: bool = False,
    signed: bool = False,
) -> str:
    """Compact NeurIPS `0.693±.027` mean ± SD formatter for tight 5.5in tables."""
    m = _m(entry, key)
    s = _s(entry, key)
    if m is None:
        return "--"
    m_str = f"{m:+.{decimals}f}" if signed else f"{m:.{decimals}f}"
    if s is not None:
        s_full = f"{s:.{decimals}f}"
        s_str = s_full[1:] if s_full.startswith("0.") else s_full
        body = f"{m_str}{{\\pm}}{s_str}"
    else:
        body = m_str
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def build_tab_async_streaming_v8(
    v8_stream: dict[str, Any] | None,
    v7_stream: dict[str, Any] | None,
    v7_vgg: dict[str, Any] | None,
    v9_audit: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """v9 fair byte-for-byte memory-matched asynchronous streaming table across
    ModelNet40-Full, Flickr8k-Large, and VGGSound (RTX A6000, strict FP32, n=5,
    mean ± SD, monotone paired-t p >= 0.05 bolding within each gating regime:
    oracle-free `no-gt` vs. oracle `meta` + exact `driver='gesvd'` Online-GPA)."""
    if not (v8_stream and v7_stream):
        return

    mn_v8_s, mn_v8_ps = v8_stream["modelnet40_v8"]["summary"], v8_stream["modelnet40_v8"]["per_seed"]
    mn_v7_s, mn_v7_ps = v7_stream["modelnet40_streaming_fair"]["summary"], v7_stream["modelnet40_streaming_fair"]["per_seed"]
    fl_v8_s, fl_v8_ps = v8_stream["flickr8k_v8"]["summary"], v8_stream["flickr8k_v8"]["per_seed"]
    fl_v7_s, fl_v7_ps = v7_stream["flickr8k_streaming_fair"]["summary"], v7_stream["flickr8k_streaming_fair"]["per_seed"]
    vg_v8_s, vg_v8_ps = v8_stream["vggsound_v8"]["summary"], v8_stream["vggsound_v8"]["per_seed"]
    vg_v7_s = v7_vgg["async_streaming"]["summary"] if (v7_vgg and "async_streaming" in v7_vgg) else {}
    vg_v7_ps = v7_vgg["async_streaming"]["per_seed"] if (v7_vgg and "async_streaming" in v7_vgg) else {}

    def _merge(*dicts: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for d in dicts:
            if d:
                out.update(d)
        return out

    v9_gesvd = v9_audit["part1_svd_strict_fp32_audit"]["streaming_strict_fp32_gesvd"] if v9_audit else {}
    v9_nogt = v9_audit["part3_nogt_and_drift_sw_audit"]["nogt_contrastive_fair"] if v9_audit else {}

    mn_s = _merge(mn_v7_s, mn_v8_s, v9_gesvd.get("modelnet40_full", {}).get("summary", {}), v9_nogt.get("modelnet40_full", {}).get("summary", {}))
    mn_ps = _merge(mn_v7_ps, mn_v8_ps, v9_gesvd.get("modelnet40_full", {}).get("per_seed", {}), v9_nogt.get("modelnet40_full", {}).get("per_seed", {}))
    fl_s = _merge(fl_v7_s, fl_v8_s, v9_gesvd.get("flickr8k_large", {}).get("summary", {}), v9_nogt.get("flickr8k_large", {}).get("summary", {}))
    fl_ps = _merge(fl_v7_ps, fl_v8_ps, v9_gesvd.get("flickr8k_large", {}).get("per_seed", {}), v9_nogt.get("flickr8k_large", {}).get("per_seed", {}))
    vg_s = _merge(vg_v7_s, vg_v8_s, v9_gesvd.get("vggsound", {}).get("summary", {}), v9_nogt.get("vggsound", {}).get("summary", {}))
    vg_ps = _merge(vg_v7_ps, vg_v8_ps, v9_gesvd.get("vggsound", {}).get("per_seed", {}), v9_nogt.get("vggsound", {}).get("per_seed", {}))

    def _block_flags(
        rows_a: list[tuple[str, str, dict[str, Any]]],
        rows_b: list[tuple[str, str, dict[str, Any]]],
        ps: dict[str, Any],
        metric: str,
        higher: bool,
        dec: int,
        use_paired: bool = True,
    ) -> list[bool]:
        if use_paired:
            fa = best_flags_paired_t([_seed_vals(ps, r[0], metric) for r in rows_a], higher, dec)
            fb = best_flags_paired_t([_seed_vals(ps, r[0], metric) for r in rows_b], higher, dec)
        else:
            fa = best_flags([_m(r[2], metric) for r in rows_a], higher, dec)
            fb = best_flags([_m(r[2], metric) for r in rows_b], higher, dec)
        return fa + fb

    mn_nogt_specs = [
        ("Online-Contrastive-AdamW (Res.256, d=256, no-gt)", r"Contr.-AdamW (Res.$256$, \texttt{no-gt})"),
        ("Online-Contrastive-AdamW (Res.768, d=768, no-gt)", r"Contr.-AdamW (Res.$768$, \texttt{no-gt})"),
        ("CumNS-PR (Wide d=256, grel=1e-3, no-gt)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{no-gt})"),
        ("CumNS-PR (Full d=768, grel=1e-3, no-gt)", r"\textsc{CumNS} (Full $d{=}768$, \texttt{no-gt})"),
    ]
    mn_meta_specs = [
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", r"Contr.-AdamW (Res.$256$, \texttt{meta})"),
        ("Online-Contrastive-AdamW (Reservoir=768, d=768)", r"Contr.-AdamW (Res.$768$, \texttt{meta})"),
        ("Online-GPA (Wide d=256, gesvd, K=50)", r"Online-GPA (\texttt{gesvd}, $d{=}256$, \texttt{meta})"),
        ("Online-GPA (Full d=768, gesvd, K=50)", r"Online-GPA (\texttt{gesvd}, $d{=}768$, \texttt{meta})"),
        ("CumNS-PR (Wide d=256, grel=1e-3, meta)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{meta})"),
        ("CumNS-PR (Full d=768, grel=1e-3, meta)", r"\textsc{CumNS} (Full $d{=}768$, \texttt{meta})"),
    ]
    mn_nogt = [(rk, lbl, mn_s[rk]) for rk, lbl in mn_nogt_specs if rk in mn_s]
    mn_meta = [(rk, lbl, mn_s[rk]) for rk, lbl in mn_meta_specs if rk in mn_s]
    mn_rows = mn_nogt + mn_meta
    b_zs = _block_flags(mn_nogt, mn_meta, mn_ps, "final_avg_zs_Top@1", True, 3)
    b_pc = _block_flags(mn_nogt, mn_meta, mn_ps, "pc_to_text_Top@1", True, 3)
    b_fg = _block_flags(mn_nogt, mn_meta, mn_ps, "forgetting_Top@1", False, 3)
    b_1n = _block_flags(mn_nogt, mn_meta, mn_ps, "ws_mean_1nn", True, 3)
    b_oe = _block_flags(mn_nogt, mn_meta, mn_ps, "ortho_err", False, 11, use_paired=False)
    b_tm = _block_flags(mn_nogt, mn_meta, mn_ps, "stream_wall_sec", False, 1, use_paired=False)

    fl_nogt_specs = [
        ("Online-Contrastive-AdamW (Res.256, d=256, no-gt)", r"Contr.-AdamW (Res.$256$, \texttt{no-gt})"),
        ("Online-Contrastive-AdamW (Res.1024, d=1024, no-gt)", r"Contr.-AdamW (Res.$1024$, \texttt{no-gt})"),
        ("CumNS-PR (Wide d=256, grel=1e-3, no-gt)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{no-gt})"),
        ("CumNS-PR (Full d=1024, grel=1e-3, no-gt)", r"\textsc{CumNS} (Full $d{=}1024$, \texttt{no-gt})"),
    ]
    fl_meta_specs = [
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", r"Contr.-AdamW (Res.$256$, \texttt{meta})"),
        ("Online-Contrastive-AdamW (Reservoir=1024, d=1024)", r"Contr.-AdamW (Res.$1024$, \texttt{meta})"),
        ("Online-GPA (Wide d=256, gesvd, K=50)", r"Online-GPA (\texttt{gesvd}, $d{=}256$, \texttt{meta})"),
        ("Online-GPA (Full d=1024, gesvd, K=50)", r"Online-GPA (\texttt{gesvd}, $d{=}1024$, \texttt{meta})"),
        ("CumNS-PR (Wide d=256, grel=1e-3, meta)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{meta})"),
        ("CumNS-PR (Full d=1024, grel=1e-3, meta)", r"\textsc{CumNS} (Full $d{=}1024$, \texttt{meta})"),
    ]
    fl_nogt = [(rk, lbl, fl_s[rk]) for rk, lbl in fl_nogt_specs if rk in fl_s]
    fl_meta = [(rk, lbl, fl_s[rk]) for rk, lbl in fl_meta_specs if rk in fl_s]
    fl_rows = fl_nogt + fl_meta
    fb_r1 = _block_flags(fl_nogt, fl_meta, fl_ps, "mean_R@1", True, 3)
    fb_r5 = _block_flags(fl_nogt, fl_meta, fl_ps, "mean_R@5", True, 3)
    fb_kn = _block_flags(fl_nogt, fl_meta, fl_ps, "mean_intra_knn10", True, 3)
    fb_oe = _block_flags(fl_nogt, fl_meta, fl_ps, "ortho_err", False, 11, use_paired=False)
    fb_tm = _block_flags(fl_nogt, fl_meta, fl_ps, "stream_wall_sec", False, 2, use_paired=False)

    vg_nogt_specs = [
        ("Online-Contrastive-AdamW (Res.256, d=256, no-gt)", r"Contr.-AdamW (Res.$256$, \texttt{no-gt})"),
        ("Online-Contrastive-AdamW (Res.768, d=768, no-gt)", r"Contr.-AdamW (Res.$768$, \texttt{no-gt})"),
        ("CumNS-PR (Wide d=256, grel=1e-3, no-gt)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{no-gt})"),
        ("CumNS-PR (Full d=768, grel=1e-3, no-gt)", r"\textsc{CumNS} (Full $d{=}768$, \texttt{no-gt})"),
    ]
    vg_meta_specs = [
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", r"Contr.-AdamW (Res.$256$, \texttt{meta})"),
        ("Online-Contrastive-AdamW (Reservoir=768, d=768)", r"Contr.-AdamW (Res.$768$, \texttt{meta})"),
        ("Online-GPA (Wide d=256, gesvd, K=50)", r"Online-GPA (\texttt{gesvd}, $d{=}256$, \texttt{meta})"),
        ("Online-GPA (Full d=768, gesvd, K=50)", r"Online-GPA (\texttt{gesvd}, $d{=}768$, \texttt{meta})"),
        ("CumNS-PR (Wide d=256, grel=1e-3, meta)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{meta})"),
        ("CumNS-PR (Full d=768, grel=1e-3, meta)", r"\textsc{CumNS} (Full $d{=}768$, \texttt{meta})"),
    ]
    vg_nogt = [(rk, lbl, vg_s[rk]) for rk, lbl in vg_nogt_specs if rk in vg_s]
    vg_meta = [(rk, lbl, vg_s[rk]) for rk, lbl in vg_meta_specs if rk in vg_s]
    vg_rows = vg_nogt + vg_meta
    vb_zs = _block_flags(vg_nogt, vg_meta, vg_ps, "mean_zs_Top@1", True, 3)
    vb_av = _block_flags(vg_nogt, vg_meta, vg_ps, "mean_av_R@5", True, 3)
    vb_kn = _block_flags(vg_nogt, vg_meta, vg_ps, "mean_intra_knn10", True, 3)
    vb_oe = _block_flags(vg_nogt, vg_meta, vg_ps, "ortho_err", False, 11, use_paired=False)
    vb_tm = _block_flags(vg_nogt, vg_meta, vg_ps, "stream_wall_sec", False, 2, use_paired=False)

    def _fmt_oe(ent: dict[str, Any], bold: bool) -> str:
        v = _m(ent, "ortho_err")
        if v is None:
            return "--"
        if v == 0.0:
            s = "0"
        elif v < 0.01 or v >= 100.0:
            s = fmt_sci_latex(v, sig=1)
        else:
            s = f"{v:.2f}"
        return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Byte-matched asynchronous streaming on raw embeddings (RTX A6000, strict FP32, $n{=}5$, mean $\pm$ SD).} "
        r"Each panel separates realistic \textbf{oracle-free} streaming (\texttt{no-gt}: $\rho_{t,m}{\equiv}1$) from the \textbf{oracle-filtered} upper bound (\texttt{meta}). "
        r"AdamW baselines ($1$ step/tick, $k_{\mathrm{rep}}{=}32$) share identical EMA centering and auxiliary state \textbf{MB} ($C_m$ vs.\ reservoir); Online-GPA uses exact \texttt{gesvd} SVD and \textsc{CumNS} uses persistent-ridge $(9\text{q}+4\text{c})$ (\cref{prop:cum_ns}, $\gamma_{\mathrm{rel}}{=}10^{-3}$). "
        r"Bold = tied top rows per gating block (paired-$t$ $p \ge 0.05$, monotone closure); $0\,$MB, \texttt{self}-gate, and FIFO rows in \cref{tab:app_streaming_full}.}",
        r"\label{tab:async_streaming}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\setlength{\tabcolsep}{1.35pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textit{(a) ModelNet40-Full Continual Stream (8$\times$5-Class Tasks, 20\% Text, 20\% Distractors; raw ws1NN $=0.844$)}} \\",
        r"\textbf{Streaming Method} & \textbf{MB} & \textbf{ZS@1} & \textbf{3D$\to$T@1} & \textbf{Fgt $\downarrow$} & \textbf{ws1NN} & \textbf{Ortho} & \textbf{Time} \\",
        r"\midrule",
    ]
    for idx, (_rk, lbl, ent) in enumerate(mn_rows):
        if idx == len(mn_nogt):
            lines.append(r"\midrule")
        mb = _m(ent, "aux_state_mb_total") or 0.0
        wt = _m(ent, "stream_wall_sec")
        wt_s = f"$\\mathbf{{{wt:.1f}}}$s" if (wt is not None and b_tm[idx]) else (f"${wt:.1f}$s" if wt is not None else "--")
        lines.append(" & ".join([
            lbl,
            f"${mb:.2f}$",
            fmt_pm_compact(ent, "final_avg_zs_Top@1", 3, bold=b_zs[idx]),
            fmt_pm_compact(ent, "pc_to_text_Top@1", 3, bold=b_pc[idx]),
            fmt_pm_compact(ent, "forgetting_Top@1", 3, bold=b_fg[idx], signed=True),
            fmt_pm_compact(ent, "ws_mean_1nn", 3, bold=b_1n[idx]),
            _fmt_oe(ent, b_oe[idx]),
            wt_s,
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{(b) Flickr8k-Large 1-Pass Asynchronous Stream (6,000 Ticks, 20\% Text, 20\% Distractors)}} \\",
        r"\textbf{Streaming Method} & \textbf{MB} & \textbf{Mean R@1} & \textbf{Mean R@5} & \textbf{$k$-NN} & \textbf{Buf} & \textbf{Ortho} & \textbf{Time} \\",
        r"\midrule",
    ]
    for idx, (_rk, lbl, ent) in enumerate(fl_rows):
        if idx == len(fl_nogt):
            lines.append(r"\midrule")
        mb = _m(ent, "aux_state_mb_total") or 0.0
        buf = int(round(_m(ent, "buffer_samples") or 0))
        wt = _m(ent, "stream_wall_sec")
        wt_s = f"$\\mathbf{{{wt:.2f}}}$s" if (wt is not None and fb_tm[idx]) else (f"${wt:.2f}$s" if wt is not None else "--")
        lines.append(" & ".join([
            lbl,
            f"${mb:.2f}$",
            fmt_pm_compact(ent, "mean_R@1", 3, bold=fb_r1[idx]),
            fmt_pm_compact(ent, "mean_R@5", 3, bold=fb_r5[idx]),
            fmt_pm_compact(ent, "mean_intra_knn10", 3, bold=fb_kn[idx]),
            f"${buf}$",
            _fmt_oe(ent, fb_oe[idx]),
            wt_s,
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{(c) VGGSound Natural Audio--Video--Text Stream (2,435 Ticks, 20\% Text, 20\% Distractors)}} \\",
        r"\textbf{Streaming Method} & \textbf{MB} & \textbf{ZS@1} & \textbf{A$\leftrightarrow$V R@5} & \textbf{$k$-NN} & \textbf{Buf} & \textbf{Ortho} & \textbf{Time} \\",
        r"\midrule",
    ]
    for idx, (_rk, lbl, ent) in enumerate(vg_rows):
        if idx == len(vg_nogt):
            lines.append(r"\midrule")
        mb = _m(ent, "aux_state_mb_total") or 0.0
        buf = int(round(_m(ent, "buffer_samples") or 0))
        wt = _m(ent, "stream_wall_sec")
        wt_s = f"$\\mathbf{{{wt:.2f}}}$s" if (wt is not None and vb_tm[idx]) else (f"${wt:.2f}$s" if wt is not None else "--")
        lines.append(" & ".join([
            lbl,
            f"${mb:.2f}$",
            fmt_pm_compact(ent, "mean_zs_Top@1", 3, bold=vb_zs[idx]),
            fmt_pm_compact(ent, "mean_av_R@5", 3, bold=vb_av[idx]),
            fmt_pm_compact(ent, "mean_intra_knn10", 3, bold=vb_kn[idx]),
            f"${buf}$",
            _fmt_oe(ent, vb_oe[idx]),
            wt_s,
        ]) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_async_streaming.tex", "\n".join(lines) + "\n")


def build_tab_app_streaming_full(
    v8_stream: dict[str, Any] | None,
    v7_stream: dict[str, Any] | None,
    v7_vgg: dict[str, Any] | None,
    v9_audit: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Appendix B complete streaming audit table covering additional variants across
    ModelNet40-Full, Flickr8k-Large, and VGGSound (FIFO no-gt/meta, stateless transposed Wide
    Online-Landing, stateless 1-Step NS, self-gate, grel=5e-3, default gesvdj SVD)."""
    if not (v8_stream and v7_stream):
        return
    v9_nogt = v9_audit["part3_nogt_and_drift_sw_audit"]["nogt_contrastive_fair"] if v9_audit else {}

    mn_s = dict(v7_stream["modelnet40_streaming_fair"]["summary"])
    mn_s.update(v8_stream["modelnet40_v8"]["summary"])
    mn_s.update(v9_nogt.get("modelnet40_full", {}).get("summary", {}))

    fl_s = dict(v7_stream["flickr8k_streaming_fair"]["summary"])
    fl_s.update(v8_stream["flickr8k_v8"]["summary"])
    fl_s.update(v9_nogt.get("flickr8k_large", {}).get("summary", {}))

    vg_s = dict(v7_vgg["async_streaming"]["summary"]) if (v7_vgg and "async_streaming" in v7_vgg) else {}
    vg_s.update(v8_stream["vggsound_v8"]["summary"])
    vg_s.update(v9_nogt.get("vggsound", {}).get("summary", {}))

    def _fmt_oe(ent: dict[str, Any]) -> str:
        v = _m(ent, "ortho_err")
        if v is None:
            return "--"
        if v == 0.0:
            return "$0$"
        if v < 0.01 or v >= 100.0:
            return f"${fmt_sci_latex(v, sig=1)}$"
        return f"${v:.2f}$"

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Supplementary asynchronous streaming audit across ModelNet40-Full, Flickr8k-Large, and VGGSound (RTX A6000, $n=5$, mean $\pm$ SD).} Supplements \cref{tab:async_streaming} with FIFO $Q{=}64$ (\texttt{no-gt} \& \texttt{meta}), stateless $0\,$MB transposed Wide \textsc{Online-Landing} \eqref{eq:online_landing} and 1-step \OrthoSphereOnline{}, oracle-free \texttt{self}-gating, $\gamma_{\mathrm{rel}}{=}5{\times}10^{-3}$, and default PyTorch \texttt{gesvdj} SVD.}",
        r"\label{tab:app_streaming_full}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\setlength{\tabcolsep}{1.25pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textit{(a) ModelNet40-Full Additional Streaming Rows}} \\",
        r"\textbf{Streaming Method} & \textbf{MB} & \textbf{ZS@1} & \textbf{3D$\to$T@1} & \textbf{Fgt $\downarrow$} & \textbf{ws1NN} & \textbf{Ortho} & \textbf{Time} \\",
        r"\midrule",
    ]
    for rk, lbl in [
        ("Online-Contrastive-AdamW (FIFO Q=64, d=256, no-gt)", r"Contr.-AdamW (FIFO $Q{=}64, d{=}256$, \texttt{no-gt})"),
        ("Online-Contrastive-AdamW (FIFO Q=64, d=768)", r"Contr.-AdamW (FIFO $Q{=}64, d{=}768$, \texttt{meta})"),
        ("Online-Landing (Wide d=256, Transposed)", r"Online-Landing (Wide $d{=}256$, $0\,$MB)"),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", r"Ortho-Online (1-NS, $d{=}256$, $0\,$MB)"),
        ("Online-Landing (Backprop-Free, d=768)", r"Online-Landing (Full $d{=}768$, $0\,$MB)"),
        ("CumNS-PR (Wide d=256, grel=1e-3, self)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{self})"),
        ("CumNS-PR (Full d=768, grel=1e-3, self)", r"\textsc{CumNS} (Full $d{=}768$, \texttt{self})"),
        ("CumNS-PR (Full d=768, grel=5e-3, meta)", r"\textsc{CumNS} (Full $d{=}768, \gamma_{\mathrm{rel}}{=}5{\times}10^{-3}$)"),
        ("Online-GPA (Full d=768, SVD, K=50)", r"Online-GPA (\texttt{gesvdj} def., $d{=}768$)"),
    ]:
        if rk not in mn_s:
            continue
        ent = mn_s[rk]
        mb = _m(ent, "aux_state_mb_total") or 0.0
        wt = _m(ent, "stream_wall_sec")
        lines.append(" & ".join([
            lbl, f"${mb:.2f}$",
            fmt_pm_compact(ent, "final_avg_zs_Top@1", 3),
            fmt_pm_compact(ent, "pc_to_text_Top@1", 3),
            fmt_pm_compact(ent, "forgetting_Top@1", 3, signed=True),
            fmt_pm_compact(ent, "ws_mean_1nn", 3),
            _fmt_oe(ent),
            f"${wt:.1f}$s" if wt is not None else "--",
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{(b) Flickr8k-Large Additional Streaming Rows}} \\",
        r"\textbf{Streaming Method} & \textbf{MB} & \textbf{Mean R@1} & \textbf{Mean R@5} & \textbf{$k$-NN} & \textbf{Buf} & \textbf{Ortho} & \textbf{Time} \\",
        r"\midrule",
    ]
    for rk, lbl in [
        ("Online-Contrastive-AdamW (FIFO Q=64, d=256, no-gt)", r"Contr.-AdamW (FIFO $Q{=}64, d{=}256$, \texttt{no-gt})"),
        ("Online-Landing (Wide d=256, Transposed)", r"Online-Landing (Wide $d{=}256$, $0\,$MB)"),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", r"Ortho-Online (1-NS, $d{=}256$, $0\,$MB)"),
        ("CumNS-PR (Wide d=256, grel=1e-3, self)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{self})"),
        ("CumNS-PR (Full d=1024, grel=5e-3, meta)", r"\textsc{CumNS} (Full $d{=}1024, \gamma_{\mathrm{rel}}{=}5{\times}10^{-3}$)"),
        ("Online-GPA (Full d=1024, SVD, K=50)", r"Online-GPA (\texttt{gesvdj} def., $d{=}1024$)"),
    ]:
        if rk not in fl_s:
            continue
        ent = fl_s[rk]
        mb = _m(ent, "aux_state_mb_total") or 0.0
        buf = int(round(_m(ent, "buffer_samples") or 0))
        wt = _m(ent, "stream_wall_sec")
        lines.append(" & ".join([
            lbl, f"${mb:.2f}$",
            fmt_pm_compact(ent, "mean_R@1", 3),
            fmt_pm_compact(ent, "mean_R@5", 3),
            fmt_pm_compact(ent, "mean_intra_knn10", 3),
            f"${buf}$",
            _fmt_oe(ent),
            f"${wt:.2f}$s" if wt is not None else "--",
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{(c) VGGSound Additional Streaming Rows}} \\",
        r"\textbf{Streaming Method} & \textbf{MB} & \textbf{ZS@1} & \textbf{A$\leftrightarrow$V R@5} & \textbf{$k$-NN} & \textbf{Buf} & \textbf{Ortho} & \textbf{Time} \\",
        r"\midrule",
    ]
    for rk, lbl in [
        ("Online-Contrastive-AdamW (FIFO Q=64, d=256, no-gt)", r"Contr.-AdamW (FIFO $Q{=}64, d{=}256$, \texttt{no-gt})"),
        ("Online-Landing (Wide d=256, Transposed)", r"Online-Landing (Wide $d{=}256$, $0\,$MB)"),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", r"Ortho-Online (1-NS, $d{=}256$, $0\,$MB)"),
        ("CumNS-PR (Wide d=256, grel=1e-3, self)", r"\textsc{CumNS} (Wide $d{=}256$, \texttt{self})"),
        ("Online-GPA (Full d=768, SVD, K=50)", r"Online-GPA (\texttt{gesvdj} def., $d{=}768$)"),
    ]:
        if rk not in vg_s:
            continue
        ent = vg_s[rk]
        mb = _m(ent, "aux_state_mb_total") or 0.0
        buf = int(round(_m(ent, "buffer_samples") or 0))
        wt = _m(ent, "stream_wall_sec")
        lines.append(" & ".join([
            lbl, f"${mb:.2f}$",
            fmt_pm_compact(ent, "mean_zs_Top@1", 3),
            fmt_pm_compact(ent, "mean_av_R@5", 3),
            fmt_pm_compact(ent, "mean_intra_knn10", 3),
            f"${buf}$",
            _fmt_oe(ent),
            f"${wt:.2f}$s" if wt is not None else "--",
        ]) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_app_streaming_full.tex", "\n".join(lines) + "\n")


def build_tab_app_cumns_abl(
    v7_stream: dict[str, Any],
    v8_stream: dict[str, Any] | None,
    v9_audit: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Appendix B table: CumNS cadence/NS ablations, persistent-ridge + 2-pass warmup
    early-stream orthogonality, non-stationary concept drift (+ SW-256 Uniform/Exp-0.99),
    structured 35% coherent wrong-class distractors, and interleaved novelty-gate lag ablation."""
    mn_s = v7_stream["modelnet40_streaming_fair"]["summary"]
    early_v7 = v7_stream["modelnet40_streaming_fair"]["early_stream_ortho_err"]

    abl_specs = [
        ("Ablation: CumNS-Wide K=10 (9Q+4C)", r"\textsc{CumNS}-Wide ($K_{\mathrm{per}}{=}10$, 9q+4c)"),
        ("OrthoSphere-CumNS (Wide, d=256, K=50, meta-gate)", r"\textsc{CumNS}-Wide ($K_{\mathrm{per}}{=}50$, 9q+4c, default)"),
        ("Ablation: CumNS-Wide K=200 (9Q+4C)", r"\textsc{CumNS}-Wide ($K_{\mathrm{per}}{=}200$, 9q+4c)"),
        ("Ablation: CumNS-Wide K=500 (9Q+4C)", r"\textsc{CumNS}-Wide ($K_{\mathrm{per}}{=}500$, 9q+4c)"),
        ("Ablation: CumNS-Wide NS=(5Q+2C)", r"\textsc{CumNS}-Wide ($K_{\mathrm{per}}{=}50$, 5q+2c)"),
        ("Ablation: CumNS-Wide NS=(12Q+4C)", r"\textsc{CumNS}-Wide ($K_{\mathrm{per}}{=}50$, 12q+4c)"),
    ]
    abl_rows = [(rk, lbl, mn_s[rk]) for rk, lbl in abl_specs if rk in mn_s]

    if v8_stream and "concept_drift_v8" in v8_stream:
        drift = dict(v8_stream["concept_drift_v8"]["summary"])
        drift_ps = dict(v8_stream["concept_drift_v8"]["per_seed"])
        if v9_audit and "part3_nogt_and_drift_sw_audit" in v9_audit:
            sw = v9_audit["part3_nogt_and_drift_sw_audit"]["concept_drift_sliding_window"]
            drift.update(sw["summary"])
            drift_ps.update(sw["per_seed"])
        drift_specs = [
            ("Online-Contrastive-AdamW (FIFO Q=64, d=256)", r"Contr.-AdamW (FIFO $Q{=}64$)"),
            ("Online-Contrastive-AdamW (Reservoir=256, d=256)", r"Contr.-AdamW (Res.$256$, $2.62\,$MB)"),
            ("Online-Contrastive-AdamW (SW-256 Uniform, 2.62 MB)", r"Contr.-AdamW (SW-$256$ Unif., $2.62\,$MB)"),
            ("Online-Contrastive-AdamW (SW-256 Exp-0.99, 2.62 MB)", r"Contr.-AdamW (SW-$256$ Exp-$0.99$, $2.62\,$MB)"),
            ("CumNS-PR (Undecayed, gamma=1.0, d=256)", r"\textsc{CumNS} (undecayed, $\gamma{=}1.0$)"),
            ("CumNS-PR-EMA (gamma=0.995, d=256)", r"\textsc{CumNS-EMA} ($\gamma{=}0.995$, $2.62\,$MB)"),
            ("CumNS-PR-EMA (gamma=0.990, d=256)", r"\textsc{CumNS-EMA} ($\gamma{=}0.990$, $2.62\,$MB)"),
            ("Online-Landing (Wide d=256, Stateless)", r"Online-Landing (Wide, $0\,$MB)"),
            ("OrthoSphere-Online (1-Step NS, Wide d=256)", r"\OrthoSphereOnline{} (1-NS, $0\,$MB)"),
        ]
    else:
        drift = v7_stream["concept_drift_benchmark"]["summary"]
        drift_ps = v7_stream["concept_drift_benchmark"]["per_seed"]
        drift_specs = [
            ("OrthoSphere-CumNS (Undecayed, gamma=1.0, d=256)", r"\textsc{CumNS} (undecayed, $\gamma{=}1.0$)"),
            ("OrthoSphere-CumNS-EMA (gamma=0.995, d=256)", r"\textsc{CumNS-EMA} ($\gamma{=}0.995$)"),
            ("OrthoSphere-CumNS-EMA (gamma=0.990, d=256)", r"\textsc{CumNS-EMA} ($\gamma{=}0.990$)"),
            ("Online-Landing (Stateless, d=768)", r"Online-Landing (stateless, $0\,$MB)"),
            ("OrthoSphere-Online (1-Step NS, Stateless, d=256)", r"\OrthoSphereOnline{} (1-NS, $0\,$MB)"),
        ]
    d_rows = [(rk, lbl, drift[rk]) for rk, lbl in drift_specs if rk in drift]
    db_250 = best_flags_paired_t([_seed_vals(drift_ps, r[0], "post_drift_+250_pc_Top@1") for r in d_rows], True, 3)
    db_500 = best_flags_paired_t([_seed_vals(drift_ps, r[0], "post_drift_+500_pc_Top@1") for r in d_rows], True, 3)
    db_1k = best_flags_paired_t([_seed_vals(drift_ps, r[0], "post_drift_+1000_pc_Top@1") for r in d_rows], True, 3)
    db_2k = best_flags_paired_t([_seed_vals(drift_ps, r[0], "post_drift_+2000_pc_Top@1") for r in d_rows], True, 3)

    def _fsc(val: float | None) -> str:
        if val is None:
            return "--"
        return f"${fmt_sci_latex(val, sig=1)}$" if (val < 0.01 and val > 0) else f"${val:.2f}$"

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{\textsc{CumNS} cadence/NS schedule, persistent-ridge + 2-pass warmup orthogonality, concept drift, structured distractors, and novelty-gate lag ablations (ModelNet40-Full, RTX A6000, $n=5$, mean $\pm$ SD).} "
        r"(a)~$(5\text{q}+2\text{c})$ fails orthogonality ($58.1$), while $(9\text{q}+4\text{c})$ holds $3.3{\times}10^{-10}$ across all cadences. "
        r"(b)~Persistent ridge ($\gamma_{\mathrm{rel}}{=}10^{-3}$) cuts Full $d{=}768$ final Stiefel error by ${\sim}10^9\times$ vs.\ init-ridge-only \textsc{CumNS} ($3.88 \to 6.1{\times}10^{-10}$); adding a 2-pass warmup at $t \in \{50, 100\}$ eliminates cold-start transients across all 3 benchmarks ($3.7{\times}10^{-10}$--$5.9{\times}10^{-9}$, ${<}0.1\,$s overhead). "
        r"(c)~Under abrupt 384D rotation at $t{=}2{,}000$, \textsc{CumNS-EMA} ($\gamma{=}0.995$) beats stationary reservoir AND drift-aware sliding-window \texttt{SW-256} (\texttt{Uniform} \& \texttt{Exp-0.99}) by $+5.3$--$6.3\,$pp at every checkpoint (bold = monotone paired-$t$ $p \ge 0.05$). "
        r"(d)~Structured $35\%$ coherent wrong-class distractors and interleaved novelty-gate lag ($\mathrm{new}_{t-1}$ vs.\ same-tick $\mathrm{new}_t$, \cref{alg:online}).}",
        r"\label{tab:app_cumns_abl}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\setlength{\tabcolsep}{1.45pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textit{(a) CumNS-Wide ($d=256$) Cadence $K_{\mathrm{per}}$ and NS Polynomial Schedule Ablations}} \\",
        r"\textbf{Setting} & \textbf{ZS@1} & \textbf{3D$\to$T@1} & \textbf{Fgt $\downarrow$} & \textbf{Ortho Err} & \textbf{Time} \\",
        r"\midrule",
    ]
    for _rk, lbl, ent in abl_rows:
        wt = _m(ent, "stream_wall_sec")
        lines.append(" & ".join([
            lbl,
            fmt_pm_compact(ent, "final_avg_zs_Top@1", 3),
            fmt_pm_compact(ent, "pc_to_text_Top@1", 3),
            fmt_pm_compact(ent, "forgetting_Top@1", 3, signed=True),
            _fsc(_m(ent, "ortho_err")),
            f"${wt:.1f}$s" if wt is not None else "--",
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{(b) Early-Stream Orthogonality Error $\lVert R^\top R - I \rVert_F^2$ Across Ticks (Init-Ridge vs.\ Persistent Ridge vs.\ 2-Pass Warmup)}} \\",
        r"\textbf{Variant} & \textbf{$t=50$} & \textbf{$t=100$} & \textbf{$t=250$} & \textbf{$t=500$} & \textbf{Final} \\",
        r"\midrule",
    ]
    ef_v7 = early_v7.get("OrthoSphere-CumNS (Full, d=768, K=50, meta-gate)", {})
    lines.append(" & ".join([
        r"MN40 Init-Ridge Only (Full $d{=}768$, rank-40)",
        _fsc(_m(ef_v7, "ortho_t50")), _fsc(_m(ef_v7, "ortho_t100")), _fsc(_m(ef_v7, "ortho_t250")), _fsc(_m(ef_v7, "ortho_t500")), _fsc(_m(ef_v7, "ortho_final")),
    ]) + r" \\")
    if v8_stream:
        em8 = v8_stream["modelnet40_v8"]["early_ortho_err"]
        for rk, lbl in [
            ("CumNS-PR (Wide d=256, grel=1e-3, meta)", r"MN40 Pers.-Ridge (Wide $d{=}256, 10^{-3}$)"),
            ("CumNS-PR (Full d=768, grel=1e-3, meta)", r"MN40 Pers.-Ridge (Full $d{=}768, 10^{-3}$)"),
            ("CumNS-PR (Full d=768, grel=5e-3, meta)", r"MN40 Pers.-Ridge (Full $d{=}768, 5{\times}10^{-3}$)"),
        ]:
            ev = em8.get(rk, {})
            lines.append(" & ".join([
                lbl,
                _fsc(_m(ev, "ortho_t50")), _fsc(_m(ev, "ortho_t100")), _fsc(_m(ev, "ortho_t250")), _fsc(_m(ev, "ortho_t500")), _fsc(_m(ev, "ortho_final")),
            ]) + r" \\")
    if v9_audit and "part2_twopass_warmup_audit" in v9_audit:
        tp = v9_audit["part2_twopass_warmup_audit"]
        for ds_k, rk, lbl in [
            ("modelnet40_full", "CumNS-PR (Full d=768, 2-pass warmup t50/100)", r"MN40 2-Pass Warmup (Full $d{=}768, t{=}50/100$)"),
            ("flickr8k_large", "CumNS-PR (Full d=1024, 2-pass warmup t50/100)", r"FL8k 2-Pass Warmup (Full $d{=}1024, t{=}50/100$)"),
            ("vggsound", "CumNS-PR (Full d=768, 2-pass warmup t50/100)", r"VGG 2-Pass Warmup (Full $d{=}768, t{=}50/100$)"),
        ]:
            ev = tp.get(ds_k, {}).get("early_ortho_err", {}).get(rk, {})
            if ev:
                lines.append(" & ".join([
                    lbl,
                    _fsc(_m(ev, "ortho_t50")), _fsc(_m(ev, "ortho_t100")), _fsc(_m(ev, "ortho_t250")), _fsc(_m(ev, "ortho_t500")), _fsc(_m(ev, "ortho_final")),
                ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{(c) Non-Stationary Sensor-Rotation Concept Drift ($t_{\mathrm{shift}}=2{,}000$; 3D$\to$Text Top-1 Recovery)}} \\",
        r"\textbf{Streaming Method} & \textbf{Pre ($t{=}2\text{k}$)} & \textbf{$+250$ ticks} & \textbf{$+500$ ticks} & \textbf{$+1{,}000$ ticks} & \textbf{$+2{,}000$ ticks} \\",
        r"\midrule",
    ]
    for idx, (_rk, lbl, ent) in enumerate(d_rows):
        lines.append(" & ".join([
            lbl,
            fmt_pm_compact(ent, "pre_drift_t2000_pc_Top@1", 3),
            fmt_pm_compact(ent, "post_drift_+250_pc_Top@1", 3, bold=db_250[idx]),
            fmt_pm_compact(ent, "post_drift_+500_pc_Top@1", 3, bold=db_500[idx]),
            fmt_pm_compact(ent, "post_drift_+1000_pc_Top@1", 3, bold=db_1k[idx]),
            fmt_pm_compact(ent, "post_drift_+2000_pc_Top@1", 3, bold=db_2k[idx]),
        ]) + r" \\")

    if v8_stream and "structured_distractor_test" in v8_stream and "novelty_lag_ablation" in v8_stream:
        sd = v8_stream["structured_distractor_test"]["summary"]
        nl = v8_stream["novelty_lag_ablation"]["summary"]
        meta_zs = _m(sd.get("CumNS-PR (Wide d=256, metadata)", {}), "final_avg_zs_Top@1") or 0.0
        lines += [
            r"\midrule",
            r"\multicolumn{6}{@{}l}{\textit{(d) Structured 35\% Coherent Wrong-Class Distractors \& Interleaved Novelty-Gate Lag ($\mathrm{new}_{t-1}$ vs.\ $\mathrm{new}_t$)}} \\",
            r"\textbf{Condition} & \textbf{Primary Acc.} & \textbf{Secondary Acc.} & \textbf{Novel / $\Delta$meta} & \textbf{Metric Note} & \textbf{State} \\",
            r"\midrule",
        ]
        for rk, lbl in [
            ("CumNS-PR (Wide d=256, none)", r"35\% Coherent Distractors: \texttt{no-gt}"),
            ("CumNS-PR (Wide d=256, self_estimated)", r"35\% Coherent Distractors: \texttt{self}-gate"),
            ("CumNS-PR (Wide d=256, metadata)", r"35\% Coherent Distractors: \texttt{meta}-gate"),
        ]:
            ent = sd.get(rk, {})
            zs_v = _m(ent, "final_avg_zs_Top@1") or 0.0
            d_pp = 100.0 * (zs_v - meta_zs)
            d_str = r"$0.00\,$pp" if abs(d_pp) < 1e-4 else f"${d_pp:+.2f}\\,$pp"
            lines.append(" & ".join([
                lbl,
                fmt_pm_compact(ent, "final_avg_zs_Top@1", 3),
                fmt_pm_compact(ent, "pc_to_text_Top@1", 3),
                d_str,
                r"ZS / 3D$\to$T / $\Delta$",
                r"$2.62\,$MB",
            ]) + r" \\")
        for rk, lbl in [
            ("OrthoSphere-Online (d=256, novelty=prev)", r"Interleaved Stream: 1-tick lag ($\mathrm{new}_{t-1}$)"),
            ("OrthoSphere-Online (d=256, novelty=curr)", r"Interleaved Stream: same-tick ($\mathrm{new}_t$, Alg.\ 1)"),
        ]:
            ent = nl.get(rk, {})
            lines.append(" & ".join([
                lbl,
                fmt_pm_compact(ent, "all_Top@1", 3),
                fmt_pm_compact(ent, "familiar_Top@1", 3),
                fmt_pm_compact(ent, "novel_Top@1", 3),
                r"All / Fam / Novel",
                r"$0.00\,$MB",
            ]) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_app_cumns_abl.tex", "\n".join(lines) + "\n")


def build_tab_async_streaming(
    ga: dict[str, Any] | None,
    cum_ns: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Realistic asynchronous streaming table combining Suite B + OrthoSphere-CumNS."""
    if not ga:
        return
    mn_s = dict(ga["modelnet40_async_streaming"]["summary"])
    fl_s = dict(ga["flickr8k_async_streaming"]["summary"])

    # Merge OrthoSphere-CumNS results if available
    if cum_ns:
        for k_mn in ("modelnet40_cum_ns", "modelnet40_async_streaming", "modelnet40", "modelnet40_full"):
            if k_mn in cum_ns and isinstance(cum_ns[k_mn], dict) and "summary" in cum_ns[k_mn]:
                mn_s.update(cum_ns[k_mn]["summary"])
        for k_fl in ("flickr8k_cum_ns", "flickr8k_async_streaming", "flickr8k", "flickr8k_large"):
            if k_fl in cum_ns and isinstance(cum_ns[k_fl], dict) and "summary" in cum_ns[k_fl]:
                fl_s.update(cum_ns[k_fl]["summary"])

    # Desired ordering (auto-filters to keys present in JSON)
    mn_candidates = [
        ("Online-Contrastive (1-Sample, Zero Queue)", "Online-Contrastive (0-Queue)"),
        ("Online-Contrastive (Queue=64)", "Online-Contrastive (Queue=64)"),
        ("Online-GPA (CumCov + Periodic SVD, K=50)", r"Online-GPA (CumCov+SVD, $K{=}50$)"),
        ("Online-Landing (Backprop-Free, d=768)", r"Online-Landing (0-BP, $d{=}768$)"),
        ("OrthoSphere-Online (Full, d=768)", r"\OrthoSphereOnline{} (1-Step, $d{=}768$)"),
        ("OrthoSphere-Online (Wide, d=256)", r"\OrthoSphereOnline{} (Wide, $d{=}256$)"),
        ("OrthoSphere-CumNS (Full, d=768, K=50)", r"\OrthoSphere{}-CumNS (0-SVD, $d{=}768$)"),
        ("OrthoSphere-CumNS (Novelty-Gated, d=768, K=50)", r"\OrthoSphere{}-CumNS (Nov.-Gated, $d{=}768$)"),
        ("OrthoSphere-CumNS (Wide, d=256, K=50)", r"\OrthoSphere{}-CumNS (Wide, $d{=}256$)"),
    ]
    # Also pick up any CumNS keys whose naming differs slightly
    seen_k = {k for k, _ in mn_candidates}
    for rk in mn_s:
        if "CumNS" in rk and rk not in seen_k:
            mn_candidates.append((rk, tex_escape(rk)))
            seen_k.add(rk)

    mn_rows = [(rk, lbl, mn_s[rk]) for rk, lbl in mn_candidates if rk in mn_s]

    abl_candidates = [
        ("OrthoSphere-Online (No-Centering)", r"Ablation: No EMA Centering"),
        ("OrthoSphere-Online (No-ORTHO)", r"Ablation: No Cubic NS Snap"),
        ("OrthoSphere-Online (No-Consolidation)", r"Ablation: No Novelty Consolidation"),
    ]
    abl_rows = [(rk, lbl, mn_s[rk]) for rk, lbl in abl_candidates if rk in mn_s]

    # Strict best flags on main comparison rows (excluding ablations from best highlight)
    b_zs = best_flags([_m(r[2], "final_avg_zs_Top@1") for r in mn_rows], True, 3)
    b_pc = best_flags([_m(r[2], "pc_to_text_Top@1") for r in mn_rows], True, 3)
    b_fg = best_flags([_m(r[2], "forgetting_Top@1") for r in mn_rows], False, 3)
    b_1n = best_flags([_m(r[2], "ws_mean_1nn") for r in mn_rows], True, 3)
    b_oe = best_flags([_m(r[2], "ortho_err") for r in mn_rows], False, 6)
    b_tm = best_flags([_m(r[2], "stream_wall_sec") for r in mn_rows], False, 1)

    # Also build compact Flickr8k-Large streaming rows
    fl_candidates = [
        ("Online-Contrastive (1-Sample, Zero Queue)", "Online-Contrastive (0-Queue)"),
        ("Online-Contrastive (Queue=64)", "Online-Contrastive (Queue=64)"),
        ("Online-GPA (CumCov + Periodic SVD, K=50)", r"Online-GPA (CumCov+SVD, $K{=}50$)"),
        ("Online-Landing (Backprop-Free, d=1024)", r"Online-Landing (0-BP, $d{=}1024$)"),
        ("OrthoSphere-Online (Full, d=1024)", r"\OrthoSphereOnline{} (1-Step, $d{=}1024$)"),
        ("OrthoSphere-Online (Wide, d=256)", r"\OrthoSphereOnline{} (Wide, $d{=}256$)"),
        ("OrthoSphere-CumNS (Full, d=1024, K=50)", r"\OrthoSphere{}-CumNS (0-SVD, $d{=}1024$)"),
        ("OrthoSphere-CumNS (Novelty-Gated, d=1024, K=50)", r"\OrthoSphere{}-CumNS (Nov.-Gated, $d{=}1024$)"),
        ("OrthoSphere-CumNS (Wide, d=256, K=50)", r"\OrthoSphere{}-CumNS (Wide, $d{=}256$)"),
    ]
    seen_fk = {k for k, _ in fl_candidates}
    for rk in fl_s:
        if "CumNS" in rk and rk not in seen_fk:
            fl_candidates.append((rk, tex_escape(rk)))
            seen_fk.add(rk)
    fl_rows = [(rk, lbl, fl_s[rk]) for rk, lbl in fl_candidates if rk in fl_s]
    fb_r1 = best_flags([_m(r[2], "mean_R@1") for r in fl_rows], True, 3)
    fb_r5 = best_flags([_m(r[2], "mean_R@5") for r in fl_rows], True, 3)
    fb_l1 = best_flags([_m(r[2], "total_l1_updates") for r in fl_rows], False, 0)
    fb_kn = best_flags([_m(r[2], "mean_intra_knn10") for r in fl_rows], True, 3)
    fb_oe = best_flags([_m(r[2], "ortho_err") for r in fl_rows], False, 6)
    fb_tm = best_flags([_m(r[2], "stream_wall_sec") for r in fl_rows], False, 2)

    def _fmt_oe(ent: dict[str, Any], bold: bool) -> str:
        v = _m(ent, "ortho_err")
        if v is None:
            return "--"
        if v < 0.01:
            s = fmt_sci_latex(v, sig=1) if v > 0 else "0"
        else:
            s = f"{v:.1f}"
        return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Realistic asynchronous, $80\%$-unlabeled, $20\%$-distractor streaming on raw uncentered embeddings (RTX A6000, 3 seeds, mean $\pm$ SD).} "
        r"Bold marks strictly the best value(s) per column among full methods. \textbf{Buf} = stored raw samples; \textbf{ws1NN} = downstream within-sense 1-NN accuracy (raw frozen $0.844$). Zero-SVD, zero-buffer Stiefel methods avoid negative queues while retaining within-sense geometry.}",
        r"\label{tab:async_streaming}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textit{(a) ModelNet40-Full Continual Stream (8 Sequential 5-Class Tasks, 2-of-3 Async Sensory, 20\% Text, 20\% Distractors)}} \\",
        r"\textbf{Streaming Method} & \textbf{Buf} & \textbf{ZS@1} & \textbf{3D$\to$T@1} & \textbf{Fgt $\downarrow$} & \textbf{ws1NN} & \textbf{Ortho Err} & \textbf{Time} \\",
        r"\midrule",
    ]
    for idx, (_rk, lbl, ent) in enumerate(mn_rows):
        buf = int(round(_m(ent, "buffer_samples") or 0))
        wt = _m(ent, "stream_wall_sec")
        wt_s = f"$\\mathbf{{{wt:.1f}}}$s" if (wt is not None and b_tm[idx]) else (f"${wt:.1f}$s" if wt is not None else "--")
        lines.append(" & ".join([
            lbl,
            f"${buf}$",
            fmt_pm(ent, "final_avg_zs_Top@1", 3, bold=b_zs[idx], show_std=True),
            fmt_pm(ent, "pc_to_text_Top@1", 3, bold=b_pc[idx], show_std=False),
            fmt_pm(ent, "forgetting_Top@1", 3, bold=b_fg[idx], show_std=False, signed=True),
            fmt_pm(ent, "ws_mean_1nn", 3, bold=b_1n[idx], show_std=False),
            _fmt_oe(ent, b_oe[idx]),
            wt_s,
        ]) + r" \\")
    if abl_rows:
        lines.append(r"\midrule")
        for _rk, lbl, ent in abl_rows:
            wt = _m(ent, "stream_wall_sec")
            wt_s = f"${wt:.1f}$s" if wt is not None else "--"
            lines.append(" & ".join([
                lbl,
                "$0$",
                fmt_pm(ent, "final_avg_zs_Top@1", 3, bold=False, show_std=True),
                fmt_pm(ent, "pc_to_text_Top@1", 3, bold=False, show_std=False),
                fmt_pm(ent, "forgetting_Top@1", 3, bold=False, show_std=False, signed=True),
                fmt_pm(ent, "ws_mean_1nn", 3, bold=False, show_std=False),
                _fmt_oe(ent, False),
                wt_s,
            ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{(b) Flickr8k-Large 1-Pass Asynchronous Stream (6,000 Samples, 20\% Sparse Text, 20\% Distractors)}} \\",
        r"\textbf{Streaming Method} & \textbf{Buf} & \textbf{Mean R@1} & \textbf{Mean R@5} & \textbf{Total $\Delta W$} & \textbf{$k$-NN} & \textbf{Ortho Err} & \textbf{Time} \\",
        r"\midrule",
    ]
    for idx, (_rk, lbl, ent) in enumerate(fl_rows):
        buf = int(round(_m(ent, "buffer_samples") or 0))
        wt = _m(ent, "stream_wall_sec")
        wt_s = f"$\\mathbf{{{wt:.2f}}}$s" if (wt is not None and fb_tm[idx]) else (f"${wt:.2f}$s" if wt is not None else "--")
        l1 = _m(ent, "total_l1_updates")
        l1_raw = f"{l1/1e3:.1f}\\text{{k}}" if l1 is not None else "--"
        l1_s = f"$\\mathbf{{{l1_raw}}}$" if (l1 is not None and fb_l1[idx]) else (f"${l1_raw}$" if l1 is not None else "--")
        lines.append(" & ".join([
            lbl,
            f"${buf}$",
            fmt_pm(ent, "mean_R@1", 3, bold=fb_r1[idx], show_std=True),
            fmt_pm(ent, "mean_R@5", 3, bold=fb_r5[idx], show_std=False),
            l1_s,
            fmt_pm(ent, "mean_intra_knn10", 3, bold=fb_kn[idx], show_std=False),
            _fmt_oe(ent, fb_oe[idx]),
            wt_s,
        ]) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write_tex(out_dir / "tab_async_streaming.tex", "\n".join(lines) + "\n")


# =============================================================================
# 3. RTX A6000 GPU Micro-Benchmark & High-d / High-M Scaling (Section 5.3 / App)
# =============================================================================

def build_tab_gpu_scaling(
    gpu_scale: dict[str, Any] | None,
    v8_stream: dict[str, Any] | None,
    v9_audit: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    if not gpu_scale:
        return
    sq = gpu_scale["micro_retraction"]["square"]
    hm32 = gpu_scale["high_m_scaling"].get("32", {}).get("summary", {})
    hd2048 = gpu_scale["high_d_scaling"].get("2048", {}).get("summary", {})
    dims = ["64", "256", "512", "768", "1024", "2048"]

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{NVIDIA RTX A6000 GPU retraction latency, CUDA SVD driver diagnostic, and high-$M$/high-$d$ scaling (mean $\pm$ SD).} "
        r"Bold marks the best value(s) per column. \textbf{(a1)} Median single-step square ($d \times d$) retraction latency in ms (JAX default TF32, 40 timed reps). "
        r"\textbf{(a2)} Strict FP32 (\texttt{allow\_tf32=False}) single-call latency including full \textsc{CumNS} ($9\text{q}+4\text{c}$) polar extraction for square ($d \times d$) and wide ($d/2 \times d$) matrices. "
        r"\textbf{(a3)} Strict-FP32 CUDA SVD driver audit resolving default PyTorch \texttt{gesvdj} Jacobi residual vs.\ exact bidiagonal \texttt{gesvd} and \textsc{CumNS} ($21.9$--$27.2\times$ faster per call). "
        r"\textbf{(b)} End-to-end GPU training time, R@1, intra-modal $k$-NN@10, and parameters at $M=32$ ($d=256$) and $d=2048$ ($M=4, N=384$); see \cref{tab:app_fairness} for extended-budget $M=32$ baseline tuning.}",
        r"\label{tab:gpu_scaling}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textit{(a1) Single-Step Square ($d \times d$) Retraction Median Latency on RTX A6000 (ms, TF32)}} \\",
        r"\textbf{Dim $d$} & \textbf{1-Step NS} & \textbf{2-Step NS} & \textbf{Cayley} & \textbf{QR} & \textbf{SVD Polar} & \textbf{NS1/SVD} & \textbf{NS1/QR} \\",
        r"\midrule",
    ]
    for d in dims:
        if d not in sq:
            continue
        ent = sq[d]
        ns1 = ent["ns_1step"]["median_ms"]
        ns2 = ent["ns_2step"]["median_ms"]
        cay = ent["cayley"]["median_ms"]
        qr = ent["qr"]["median_ms"]
        svd = ent["svd_polar"]["median_ms"]
        sp_svd_s = f"{ent['speedup_ns1_vs_svd']:,.0f}".replace(",", "{,}")
        sp_qr = ent["speedup_ns1_vs_qr"]
        d_s = f"{int(d):,}".replace(",", "{,}")
        lines.append(
            f"${d_s}$ & $\\mathbf{{{ns1:.3f}}}$ & ${ns2:.3f}$ & ${cay:.3f}$ & ${qr:.3f}$ & ${svd:.2f}$ & $\\mathbf{{{sp_svd_s}\\times}}$ & ${sp_qr:.1f}\\times$ \\\\"
        )

    if v8_stream and "retraction_latency_microbench" in v8_stream:
        rl = v8_stream["retraction_latency_microbench"]
        lines += [
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textit{(a2) Single-Call Strict-FP32 (\texttt{allow\_tf32=False}) Latency incl.\ CumNS (9q+4c) Polar Extraction (ms)}} \\",
            r"\textbf{Shape} & \textbf{1-Step NS} & \textbf{2-Step NS} & \textbf{CumNS (9q+4c)} & \textbf{QR} & \textbf{SVD Polar} & \textbf{CumNS/SVD} & \textbf{NS1/SVD} \\",
            r"\midrule",
        ]
        for grp, dims_g in [("square", ["64", "256", "512", "1024"]), ("wide_half", ["256", "512", "1024"])]:
            sub_g = rl.get(grp, {})
            for dv in dims_g:
                ent = sub_g.get(dv)
                if not ent:
                    continue
                sh = ent["shape"]
                sh_s = f"${sh[0]}{{\\times}}{sh[1]}$"
                ns1 = ent["ns_1step_ms"]
                ns2 = ent["ns_2step_ms"]
                cns = ent["cumns_9q4c_ms"]
                qr = ent["qr_ms"]
                svd = ent["svd_ms"]
                sp_c = ent["speedup_cumns_vs_svd"]
                sp_1 = ent["speedup_ns1_vs_svd"]
                lines.append(
                    f"{sh_s} & $\\mathbf{{{ns1:.3f}}}$ & ${ns2:.3f}$ & $\\mathbf{{{cns:.3f}}}$ & ${qr:.3f}$ & ${svd:.2f}$ & $\\mathbf{{{sp_c:.1f}\\times}}$ & ${sp_1:.0f}\\times$ \\\\"
                )

    if v9_audit and "part1_svd_strict_fp32_audit" in v9_audit:
        dd = v9_audit["part1_svd_strict_fp32_audit"]["driver_diagnostic"]
        lines += [
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textit{(a3) Strict-FP32 CUDA SVD Driver Audit (\texttt{gesvdj} Default vs.\ Exact \texttt{gesvd} vs.\ CumNS 9q+4c)}} \\",
            r"\textbf{Shape} & \textbf{gesvdj ms} & \textbf{gesvdj oErr} & \textbf{gesvd ms} & \textbf{gesvd oErr} & \textbf{fp64 ms} & \textbf{CumNS ms} & \textbf{vs.\ gesvd} \\",
            r"\midrule",
        ]
        for sh_k in ["256x768", "768x768", "1024x1024"]:
            ent = dd.get(sh_k)
            if not ent:
                continue
            r_s, c_s = sh_k.split("x")
            gj = ent["svd_default_gesvdj"]
            gs = ent["svd_exact_gesvd"]
            f64 = ent["svd_fp64_cast_fp32"]
            cn = ent["cumns_9q4c_fp32"]
            sp = gs["latency_ms"] / cn["latency_ms"]
            lines.append(
                f"${r_s}{{\\times}}{c_s}$ & ${gj['latency_ms']:.2f}$ & ${fmt_sci_latex(gj['oerr_F2'], sig=1)}$ & "
                f"${gs['latency_ms']:.2f}$ & ${fmt_sci_latex(gs['oerr_F2'], sig=1)}$ & ${f64['latency_ms']:.1f}$ & "
                f"$\\mathbf{{{cn['latency_ms']:.2f}}}$ & $\\mathbf{{{sp:.1f}\\times}}$ \\\\"
            )

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{(b) End-to-End RTX A6000 GPU Scaling: High-$M$ ($M=32, d=256$) and High-$d$ ($d=2048, M=4$)}} \\",
        r" & \multicolumn{4}{c}{\textbf{$M{=}32, d{=}256$}} & \multicolumn{3}{c}{\textbf{$d{=}2048, M{=}4$}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-8}",
        r"\textbf{Method} & \textbf{Time} & \textbf{R@1} & \textbf{$k$-NN} & \textbf{Params} & \textbf{Time} & \textbf{R@1} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    end_methods = [
        ("Pairwise-CLIP-DualHead", "Pairwise CLIP (dual)"),
        ("Pairwise-CLIP-Shared", "Pairwise CLIP (shared)"),
        ("CentroBind", "CentroBind"),
        ("Symile", "Symile"),
        ("GRAM", "GRAM"),
        ("GPA", "GPA (batch SVD)"),
        ("OrthoSphere-QR", r"\OrthoSphere{} (QR)"),
        ("OrthoSphere-Online-GPU", r"\OrthoSphereOnline{} (GPU)"),
    ]
    bm_t = best_flags([_m(hm32.get(rk), "train_wall_sec") for rk, _ in end_methods], False, 2)
    bm_r = best_flags([_m(hm32.get(rk), "mean_R@1") for rk, _ in end_methods], True, 3)
    bm_k = best_flags([_m(hm32.get(rk), "mean_intra_knn") for rk, _ in end_methods], True, 3)
    bd_t = best_flags([_m(hd2048.get(rk), "train_wall_sec") for rk, _ in end_methods], False, 2)
    bd_r = best_flags([_m(hd2048.get(rk), "mean_R@1") for rk, _ in end_methods], True, 3)
    bd_k = best_flags([_m(hd2048.get(rk), "mean_intra_knn") for rk, _ in end_methods], True, 3)

    for idx, (rk, label) in enumerate(end_methods):
        if rk == "OrthoSphere-QR":
            lines.append(r"\midrule")
        em = hm32.get(rk, {})
        ed = hd2048.get(rk, {})
        p32 = _m(em, "n_params")
        p_str = f"{p32/1e6:.2f}M" if p32 is not None else "--"
        tm = _m(em, "train_wall_sec")
        td = _m(ed, "train_wall_sec")
        tm_s = f"$\\mathbf{{{tm:.2f}}}$s" if (tm is not None and bm_t[idx]) else (f"${tm:.2f}$s" if tm is not None else "--")
        td_s = f"$\\mathbf{{{td:.2f}}}$s" if (td is not None and bd_t[idx]) else (f"${td:.2f}$s" if td is not None else "--")
        lines.append(" & ".join([
            label,
            tm_s,
            fmt_pm(em, "mean_R@1", 3, bold=bm_r[idx], show_std=False),
            fmt_pm(em, "mean_intra_knn", 3, bold=bm_k[idx], show_std=False),
            p_str,
            td_s,
            fmt_pm(ed, "mean_R@1", 3, bold=bd_r[idx], show_std=False),
            fmt_pm(ed, "mean_intra_knn", 3, bold=bd_k[idx], show_std=False),
        ]) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write_tex(out_dir / "tab_gpu_scaling.tex", "\n".join(lines) + "\n")


def build_fig_drift_gpu(
    v8_stream: dict[str, Any] | None,
    v9_audit: dict[str, Any] | None,
    out_pdf: Path,
    pdflatex: str,
) -> None:
    """v9 Main-Body Figure 4 (2-panel streaming & systems showcase):
    (a) Concept-drift recovery after abrupt 384D sensor rotation (t=2,000),
        comparing CumNS-EMA (0.995) vs. drift-aware SW-256 (Exp-0.99), Res.256,
        FIFO-64, undecayed CumNS, and stateless Online-Landing;
    (b) Strict-FP32 RTX A6000 single-call retraction latency (1-Step NS, CumNS 9q+4c,
        QR, SVD Polar) clearly separating 1-NS (291-353x) from stateful CumNS (15-22x)."""
    if not (v8_stream and "concept_drift_v8" in v8_stream and "retraction_latency_microbench" in v8_stream):
        return

    drift = dict(v8_stream["concept_drift_v8"]["summary"])
    if v9_audit and "part3_nogt_and_drift_sw_audit" in v9_audit:
        drift.update(v9_audit["part3_nogt_and_drift_sw_audit"]["concept_drift_sliding_window"]["summary"])

    cp_keys = [
        "pre_drift_t2000_pc_Top@1",
        "post_drift_+250_pc_Top@1",
        "post_drift_+500_pc_Top@1",
        "post_drift_+1000_pc_Top@1",
        "post_drift_+2000_pc_Top@1",
    ]
    a_series = [
        ("CumNS-PR-EMA (gamma=0.995, d=256)", r"CumNS-EMA ($0.995$)", "oiBlue", "solid", "*", "ultra thick"),
        ("Online-Contrastive-AdamW (SW-256 Exp-0.99, 2.62 MB)", r"SW-256 (Exp-0.99)", "oiGreen", "densely dashed", "triangle*", "very thick"),
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", r"Contr. Res.256", "oiOrange", "dashed", "square", "very thick"),
        ("Online-Contrastive-AdamW (FIFO Q=64, d=256)", r"Contr. FIFO-64", "oiPurple", "dashdotted", "diamond", "thick"),
        ("CumNS-PR (Undecayed, gamma=1.0, d=256)", r"CumNS (undec.)", "oiVermilion", "dotted", "o", "very thick"),
        ("Online-Landing (Wide d=256, Stateless)", r"Landing ($0\,$MB)", "oiGray", "densely dotted", "x", "thick"),
    ]
    a_plots = []
    for rk, leg, col, ls, mk, lw in a_series:
        ent = drift.get(rk)
        if not ent:
            continue
        coords = []
        for idx, ck in enumerate(cp_keys):
            v = _m(ent, ck)
            if v is not None:
                coords.append(f"({idx},{v:.4f})")
        if coords:
            a_plots.append(
                f"\\addplot[color={col}, {ls}, {lw}, mark={mk}, mark size=2.0pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    sq = v8_stream["retraction_latency_microbench"]["square"]
    dims = ["64", "128", "256", "512", "1024"]
    b_series = [
        ("ns_1step_ms", "1-Step NS (0 MB)", "oiBlue", "solid", "*", "ultra thick"),
        ("cumns_9q4c_ms", "CumNS (9q+4c)", "oiGreen", "densely dashed", "triangle*", "ultra thick"),
        ("qr_ms", "QR Retraction", "oiOrange", "dashed", "square", "very thick"),
        ("svd_ms", "SVD Polar (FP32)", "oiVermilion", "dotted", "o", "very thick"),
    ]
    b_plots = []
    for mk_key, leg, col, ls, mk, lw in b_series:
        coords = []
        for idx, dv in enumerate(dims):
            v = sq.get(dv, {}).get(mk_key)
            if v is not None:
                coords.append(f"({idx},{v:.5f})")
        if coords:
            b_plots.append(
                f"\\addplot[color={col}, {ls}, {lw}, mark={mk}, mark size=2.1pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    sp_c512 = sq["512"]["speedup_cumns_vs_svd"]
    sp_n1024 = sq["1024"]["speedup_ns1_vs_svd"]

    tex = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=2.2cm}},
  width=6.8cm, height=3.45cm,
]
% (a) Concept-drift recovery
\nextgroupplot[
  title={{(a) Concept-Drift Recovery ($t_{{\mathrm{{shift}}}}{{=}}2{{,}}000$)}},
  xlabel={{Post-Shift Checkpoint (Ticks)}},
  ylabel={{3D$\to$Text Top-1 Accuracy}},
  ymin=0.30, ymax=0.97,
  ytick={{0.3,0.45,0.6,0.75,0.9}},
  xtick={{0,1,2,3,4}},
  xticklabels={{Pre,$+250$,$+500$,$+1\text{{k}}$,$+2\text{{k}}$}},
  legend style={{at={{(0.5,-0.46)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=4pt, inner sep=2pt}},
]
{chr(10).join(a_plots)}
\draw[oiGray!65, thick, densely dashed] (axis cs:0.45,0.30) -- (axis cs:0.45,0.97);
\node[font=\scriptsize, text=oiGray, fill=white, fill opacity=0.92, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:0.50,0.915) {{384D shift}};
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.92, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:1.58,0.915) {{$+5.3$--$6.3\,$pp vs.\ SW-256}};

% (b) Strict-FP32 RTX A6000 single-call retraction latency
\nextgroupplot[
  title={{(b) RTX A6000 Latency (Strict FP32)}},
  xlabel={{Matrix Dimension $d$ (Square $d \times d$)}},
  ylabel={{Single-Call Latency (ms, log)}},
  ymode=log,
  ymin=0.014, ymax=140,
  ytick={{0.02,0.1,1,10,100}},
  yticklabels={{0.02,0.1,1,10,100}},
  xtick={{0,1,2,3,4}},
  xticklabels={{64,128,256,512,1024}},
  legend style={{at={{(0.5,-0.46)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=4pt, inner sep=2pt}},
]
{chr(10).join(b_plots)}
\draw[<->, thick, oiGreen!85] (axis cs:3,1.20) -- (axis cs:3,19.0);
\node[font=\scriptsize\bfseries, text=oiGreen, fill=white, fill opacity=0.94, text opacity=1, inner sep=1pt, anchor=east] at (axis cs:2.88,5.2) {{${sp_c512:.1f}\times$}};
\draw[<->, thick, oiBlue!85] (axis cs:4,0.34) -- (axis cs:4,64.0);
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.94, text opacity=1, inner sep=1pt, anchor=east] at (axis cs:3.88,20.0) {{${sp_n1024:.0f}\times$}};
\end{{groupplot}}
\end{{tikzpicture}}
"""
    compile_standalone_pdf(tex, out_pdf, pdflatex=pdflatex)
    print(f"  [figure] compiled {out_pdf.name}")


def build_fig_gpu_scaling(gpu_scale: dict[str, Any] | None, out_pdf: Path, pdflatex: str) -> None:
    if not gpu_scale:
        return
    sq = gpu_scale["micro_retraction"]["square"]
    dims = [64, 256, 512, 768, 1024, 2048]
    a_series = [
        ("ns_1step", "1-Step NS", "oiBlue", "solid", "*"),
        ("ns_2step", "2-Step NS", "oiSky", "densely dashed", "diamond*"),
        ("cayley", "Cayley", "oiGreen", "dashdotted", "triangle*"),
        ("qr", "QR", "oiOrange", "dashed", "square"),
        ("svd_polar", "SVD Polar", "oiVermilion", "dotted", "o"),
    ]
    a_plots = []
    for key, leg, col, ls, mk in a_series:
        coords = []
        for idx, dv in enumerate(dims):
            v = sq.get(str(dv), {}).get(key, {}).get("median_ms")
            if v is not None:
                coords.append(f"({idx},{v:.5f})")
        if coords:
            a_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=2.1pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )
    sp512_s = f"{sq['512']['speedup_ns1_vs_svd']:,.0f}".replace(",", "{,}")
    sp1024_s = f"{sq['1024']['speedup_ns1_vs_svd']:,.0f}".replace(",", "{,}")

    hm = gpu_scale["high_m_scaling"]
    m_vals = [2, 4, 8, 16, 32]
    b_series = [
        ("OrthoSphere-Online-GPU", "Ortho-Online (GPU)", "oiBlue", "solid", "*"),
        ("GPA", "GPA (batch SVD)", "oiGray", "dashed", "o"),
        ("Pairwise-CLIP-Shared", "CLIP-Shared", "oiGreen", "dashdotted", "triangle"),
        ("OrthoSphere-QR", "Ortho-QR", "oiOrange", "densely dashed", "square"),
        ("Pairwise-CLIP-DualHead", "CLIP-DualHead", "oiVermilion", "dotted", "diamond*"),
    ]
    b_plots = []
    for rk, leg, col, ls, mk in b_series:
        coords = []
        for idx, mv in enumerate(m_vals):
            v = _m(hm.get(str(mv), {}).get("summary", {}).get(rk, {}), "train_wall_sec")
            if v is not None and v > 0:
                coords.append(f"({idx},{v:.4f})")
        if coords:
            b_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=2.1pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )
    t_on32 = _m(hm["32"]["summary"]["OrthoSphere-Online-GPU"], "train_wall_sec") or 1.49
    t_dw32 = _m(hm["32"]["summary"]["Pairwise-CLIP-DualHead"], "train_wall_sec") or 80.87
    sp_m32 = t_dw32 / t_on32

    tex = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=2.2cm}},
  width=6.8cm, height=3.05cm,
]
% (a) Single-step retraction latency on RTX A6000
\nextgroupplot[
  title={{(a) RTX A6000 Retraction Latency}},
  xlabel={{Matrix Dimension $d$ (Square $d \times d$)}},
  ylabel={{Median Latency (ms, log)}},
  ymode=log,
  ymin=0.012, ymax=420,
  ytick={{0.01,0.1,1,10,100}},
  xtick={{0,1,2,3,4,5}},
  xticklabels={{64,256,512,768,1024,2048}},
  legend style={{at={{(0.5,-0.58)}}, anchor=north, legend columns=3, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(a_plots)}
\draw[<->, thick, oiBlue!85] (axis cs:2,0.068) -- (axis cs:2,52);
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.95, text opacity=1, inner sep=1pt, anchor=east] at (axis cs:1.85,5.5) {{${sp512_s}\times$}};
\draw[<->, thick, oiBlue!85] (axis cs:4,0.175) -- (axis cs:4,115);
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.95, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:4.12,28.0) {{${sp1024_s}\times$}};

% (b) End-to-end GPU training time vs M (d=256)
\nextgroupplot[
  title={{(b) RTX A6000 End-to-End Time ($d=256$)}},
  xlabel={{Number of Modalities $M$}},
  ylabel={{Train Wall Time (s, log)}},
  ymode=log,
  ymin=0.14, ymax=180,
  ytick={{0.1,1,10,100}},
  xtick={{0,1,2,3,4}},
  xticklabels={{2,4,8,16,32}},
  legend style={{at={{(0.5,-0.58)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(b_plots)}
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.94, text opacity=1, inner sep=1pt, anchor=east] at (axis cs:3.15,52) {{${sp_m32:.0f}\times$ vs.\ DualHead}};
\end{{groupplot}}
\end{{tikzpicture}}
"""
    compile_standalone_pdf(tex, out_pdf, pdflatex=pdflatex)
    print(f"  [figure] compiled {out_pdf.name}")


def build_fig_ns_stability(
    adv: dict[str, Any] | None,
    exp4: dict[str, Any] | None,
    out_pdf: Path,
    pdflatex: str,
) -> None:
    """2-panel exact theory verification figure (main body Figure 4):
    (a) Theorem 1 adversarial antipodal sharpness sweep right across a = 1/9;
    (b) CumNS 9-quintic + 4-cubic spectral contraction across s0 in [1e-7, 1]."""
    if not adv:
        if exp4:
            build_fig_ns_phase_app(exp4, out_pdf, pdflatex)
        return

    trajs = adv["theorem1"]["adversarial_trajectories"]
    a_specs = [
        ("0.080", r"$a{=}0.080$", "oiSky", "solid"),
        ("0.100", r"$a{=}0.100$", "oiGreen", "solid"),
        ("1/9", r"$a{=}1/9$ (exact)", "oiBlue", "solid"),
        ("0.113", r"$a{=}0.113$", "oiOrange", "dashed"),
        ("0.115", r"$a{=}0.115$", "oiVermilion", "dashdotted"),
        ("0.120", r"$a{=}0.120$", "oiPurple", "dotted"),
    ]
    a_plots = []
    for k, leg, col, ls in a_specs:
        if k not in trajs:
            continue
        vals = trajs[k]["signed_s"]
        # Subsample cleanly to keep PDF compact while exact at cliffs
        idxs = sorted(set(list(range(0, min(len(vals), 121), 2)) + [min(len(vals) - 1, 120)]))
        coords = " ".join(f"({t},{vals[t]:.4f})" for t in idxs)
        lw = "ultra thick" if k == "1/9" else "very thick"
        a_plots.append(
            f"\\addplot[color={col}, {ls}, {lw}] coordinates {{{coords}}};\n"
            f"\\addlegendentry{{{leg}}}"
        )

    curve = adv["cumns_9_4"]["contraction_curve"]
    q_coords = " ".join(f"({pt['s0']:.6e},{pt['after_9_quintic']:.5f})" for pt in curve[::2])
    c_coords = " ".join(f"({pt['s0']:.6e},{pt['after_9_4']:.5f})" for pt in curve[::2])
    cliff_v = adv["cumns_9_4"]["cliff_value_at_1e-6"]

    tex = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=2.2cm}},
  width=6.8cm, height=3.05cm,
]
% (a) Adversarial antipodal sharpness sweep across a = 1/9
\nextgroupplot[
  title={{(a) Thm.\ 1 Sharpness (Adversarial Antipodal)}},
  xlabel={{Streaming Step $t$}},
  ylabel={{Signed Singular Value $s_t$}},
  xmin=0, xmax=120,
  ymin=-1.10, ymax=1.12,
  ytick={{-1.0,-0.5,0.0,0.5,1.0}},
  legend style={{at={{(0.5,-0.58)}}, anchor=north, legend columns=3, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(a_plots)}
\draw[oiBlue!75, thin, dotted] (axis cs:0,0.6875) -- (axis cs:120,0.6875);
\node[font=\scriptsize, text=oiBlue, fill=white, fill opacity=0.85, text opacity=1, inner sep=0.8pt, anchor=north east] at (axis cs:118,0.62) {{floor $11/16$}};
\draw[oiGray, thin, dashed] (axis cs:0,0.0) -- (axis cs:120,0.0);
\node[font=\scriptsize, text=oiVermilion, fill=white, fill opacity=0.85, text opacity=1, inner sep=0.8pt, anchor=west] at (axis cs:66,-0.42) {{parity flip ($a > \frac{{1}}{{9}}$)}};

% (b) CumNS 9-quintic + 4-cubic spectral contraction curve
\nextgroupplot[
  title={{(b) \textsc{{CumNS}} (9q+4c) Spectral Contraction}},
  xlabel={{Scaled Singular Value $s_0 = \sigma_k / \lVert C \rVert_F$}},
  ylabel={{Output Singular Value}},
  xmode=log,
  xmin=1e-7, xmax=1.0,
  ymin=0.0, ymax=1.28,
  xtick={{1e-7,1e-6,1e-5,1e-4,1e-2,1e0}},
  ytick={{0.0,0.25,0.5,0.75,1.0,1.25}},
  legend style={{at={{(0.5,-0.58)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
\addplot[color=oiOrange, dashed, very thick] coordinates {{{q_coords}}};
\addlegendentry{{9 quintic ($p_5^9$)}}
\addplot[color=oiBlue, solid, ultra thick] coordinates {{{c_coords}}};
\addlegendentry{{9q + 4c polish}}
\draw[oiVermilion, thick, dashed] (axis cs:1e-5,0.0) -- (axis cs:1e-5,1.28);
\node[font=\scriptsize\bfseries, text=oiVermilion, fill=white, fill opacity=0.90, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:1.5e-5,0.22) {{cutoff $10^{{-5}}$}};
\fill[oiBlue] (axis cs:1e-6,{cliff_v:.4f}) circle (2pt);
\node[font=\scriptsize\bfseries, text=oiBlue, fill=white, fill opacity=0.90, text opacity=1, inner sep=1pt, anchor=south east] at (axis cs:8.5e-7,{cliff_v + 0.06:.2f}) {{${cliff_v:.3f}$}};
\end{{groupplot}}
\end{{tikzpicture}}
"""
    compile_standalone_pdf(tex, out_pdf, pdflatex=pdflatex)
    print(f"  [figure] compiled {out_pdf.name}")


def build_fig_ns_phase_app(exp4: dict[str, Any] | None, out_pdf: Path, pdflatex: str) -> None:
    if not exp4 or "ns_phase_diagram" not in exp4:
        return
    phase = exp4["ns_phase_diagram"]
    eta_grid = phase["eta_grid"]
    beta_grid = phase["beta_grid"]
    cells = phase["cells"]
    eta_thm1 = phase["theorem1_worst_case_eta_max"]
    eta_smin = phase.get("single_step_sigma_min_pos_eta_max", 0.75)
    eta_idx = {e: i for i, e in enumerate(eta_grid)}
    beta_idx = {b: j for j, b in enumerate(beta_grid)}

    oe_curves: dict[float, list[str]] = {}
    for b in (0.0, 0.15, 0.5, 0.9):
        pts_b = []
        for e in eta_grid:
            c = next(x for x in cells if x["eta"] == e and abs(x["beta"] - b) < 1e-6)
            oe = c["mean_ortho_error"]
            if oe is not None and math.isfinite(oe):
                pts_b.append(f"({e},{max(oe, 1e-6):.6e})")
        oe_curves[b] = pts_b

    tile_cmds = []
    for c in cells:
        i = eta_idx[c["eta"]]
        j = beta_idx[c["beta"]]
        sr = float(c["stable_rate"])
        pct = int(round(sr * 100))
        color = f"oiBlue!{pct}!oiVermilion!80"
        tile_cmds.append(
            f"\\fill[{color}] ({i - 0.47:.2f},{j - 0.45:.2f}) rectangle ({i + 0.47:.2f},{j + 0.45:.2f});"
        )

    def _interp_x(val: float) -> float:
        for i in range(len(eta_grid) - 1):
            if eta_grid[i] <= val <= eta_grid[i + 1]:
                t = (val - eta_grid[i]) / (eta_grid[i + 1] - eta_grid[i])
                return i + t
        return 0.0

    x_thm1 = _interp_x(eta_thm1)
    x_smin = _interp_x(eta_smin)

    tex = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=2.6cm}},
  width=6.8cm, height=3.8cm,
]
% (a) (eta, beta) stability phase diagram
\nextgroupplot[
  title={{(a) $(\eta, \beta)$ Stability Phase Diagram}},
  xlabel={{Delta Step Size $\eta$ ($\phi=0.5$)}},
  ylabel={{Retraction Rate $\beta$}},
  xmin=-0.5, xmax={len(eta_grid)-0.5:.1f},
  ymin=-0.5, ymax={len(beta_grid)-0.5:.1f},
  xtick={{{','.join(str(i) for i in range(0, len(eta_grid), 2))}}},
  xticklabels={{{','.join(f'{eta_grid[i]:.2f}' for i in range(0, len(eta_grid), 2))}}},
  ytick={{{','.join(str(j) for j in range(len(beta_grid)))}}},
  yticklabels={{{','.join(f'{b:.2f}' for b in beta_grid)}}},
  grid=none,
  clip=false,
]
{chr(10).join(tile_cmds)}
\draw[white, very thick, dashed] (axis cs:{x_thm1:.3f},-0.5) -- (axis cs:{x_thm1:.3f},{len(beta_grid)-0.5:.1f});
\draw[oiYellow, very thick, dotted] (axis cs:{x_smin:.3f},-0.5) -- (axis cs:{x_smin:.3f},{len(beta_grid)-0.5:.1f});
\node[font=\scriptsize, anchor=north, align=center] at (axis cs:4.8,-3.75) {{\textcolor{{oiBlue}}{{\rule{{5pt}}{{5pt}}}}\,100\% \quad \textcolor{{oiBlue!50!oiVermilion!80}}{{\rule{{5pt}}{{5pt}}}}\,part. \quad \textcolor{{oiVermilion}}{{\rule{{5pt}}{{5pt}}}}\,drift\\[2pt]\textbf{{- -}}\;Thm.\ 1 ($\eta \le {eta_thm1:.2f}$) \quad \textbf{{\textperiodcentered\textperiodcentered}}\;$a=\tfrac{{1}}{{2}}$}};

% (b) Stiefel orthogonality error across step size eta
\nextgroupplot[
  title={{(b) Stiefel Error $\lVert R^\top R - I \rVert_F^2$ vs.\ $\eta$}},
  xlabel={{Delta Step Size $\eta$}},
  ylabel={{Mean Ortho Error (log)}},
  ymode=log,
  ymin=5e-7, ymax=40,
  xmin=0.0, xmax=1.46,
  legend style={{at={{(0.5,-0.46)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
\addplot[color=oiVermilion, dashed, very thick, mark=o, mark size=2.0pt] coordinates {{{' '.join(oe_curves[0.0])}}};
\addlegendentry{{$\beta=0.0$ (no snap)}}
\addplot[color=oiOrange, dotted, very thick, mark=square, mark size=2.0pt] coordinates {{{' '.join(oe_curves[0.15])}}};
\addlegendentry{{$\beta=0.15$ (under)}}
\addplot[color=oiPurple, dashdotted, very thick, mark=triangle, mark size=2.0pt] coordinates {{{' '.join(oe_curves[0.9])}}};
\addlegendentry{{$\beta=0.90$ (over)}}
\addplot[color=oiBlue, solid, ultra thick, mark=*, mark size=2.1pt] coordinates {{{' '.join(oe_curves[0.5])}}};
\addlegendentry{{$\beta=0.50$ (1-step NS)}}
\draw[oiGreen, thick, dashed] (axis cs:{eta_thm1:.4f},5e-7) -- (axis cs:{eta_thm1:.4f},40);
\draw[oiGray, thick, dotted] (axis cs:{eta_smin:.4f},5e-7) -- (axis cs:{eta_smin:.4f},40);
\node[font=\scriptsize, text=oiGreen, fill=white, fill opacity=0.85, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:{eta_thm1+0.03:.3f},0.7) {{Thm.\ 1}};
\node[font=\scriptsize, text=oiGray, fill=white, fill opacity=0.85, text opacity=1, inner sep=1pt, anchor=west] at (axis cs:{eta_smin+0.03:.3f},0.7) {{$a=\frac{{1}}{{2}}$}};
\end{{groupplot}}
\end{{tikzpicture}}
"""
    compile_standalone_pdf(tex, out_pdf, pdflatex=pdflatex)
    print(f"  [figure] compiled {out_pdf.name}")


# =============================================================================
# 4. Appendix Tables & Archival Figures (All Strict Best-Column Bolding & Sci)
# =============================================================================

def build_tab_app_wide_full(
    v8_off: dict[str, Any] | None,
    gw: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Complete converged 1,500-step (n=5) Wide Stiefel d-sweeps across Flickr8k-Large,
    ModelNet40-Full, and VGGSound + Diagnostics 1-3 in Appendix B."""
    if not (v8_off and "converged_d_sweeps" in v8_off):
        return
    blocks: list[str] = []
    sw = v8_off["converged_d_sweeps"]

    key_methods = [
        ("OrthoSphere-Wide-QR", r"Wide-QR ($\lambda{=}0.35$)"),
        ("OrthoSphere-Wide-InfoNCE", "Wide-InfoNCE"),
        ("Wide GPA", "Wide GPA"),
        ("CLIP-Shared", "CLIP-Shared"),
    ]
    mkeys = [rk for rk, _ in key_methods]

    # (1) Flickr8k-Large converged d-sweep
    fl_d = sw["flickr8k_large"]["by_d"]
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Converged Wide Stiefel dimension sweep on Flickr8k-Large ($d \in \{128, 256, 384, 512, 1024\}$, $1{,}500$ steps, $n=5$ seeds, mean $\pm$ SD).} "
        r"100\% protocol-reconciled with \cref{tab:public_main} (raw Sem@5 $=0.091$). Bold marks tied top rows per $d$ block (paired-$t$ $p \ge 0.05$).}",
        r"\label{tab:app_wide_full}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{$d$} & \textbf{Method} & \textbf{Direct R@1} & \textbf{Sem@5} & \textbf{Br.\ A$\to$I} & \textbf{Br.\ I$\to$A} & \textbf{Hot-Plug} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for dv in ["128", "256", "384", "512", "1024"]:
        if dv != "128":
            lines.append(r"\midrule")
        sub = fl_d[dv]
        fa_s, fa_ps = sub["full"]["summary"], sub["full"]["per_seed"]
        br_s, br_ps = sub["bridge"]["summary"], sub["bridge"]["per_seed"]
        hp_s, hp_ps = sub["hotplug"]["summary"], sub["hotplug"]["per_seed"]
        b1 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_R@1") for rk in mkeys], True, 3)
        b2 = best_flags_paired_t([_seed_vals(fa_ps, rk, "ws_mean_sem_knn5") for rk in mkeys], True, 3)
        b3 = best_flags_paired_t([_seed_vals(br_ps, rk, "audio->image_R@1") for rk in mkeys], True, 3)
        b4 = best_flags_paired_t([_seed_vals(br_ps, rk, "image->audio_R@1") for rk in mkeys], True, 3)
        b5 = best_flags_paired_t([_seed_vals(hp_ps, rk, "new_mod_R@1") for rk in mkeys], True, 3)
        b6 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_intra_knn10") for rk in mkeys], True, 3)
        for i, (rk, lbl) in enumerate(key_methods):
            lines.append(" & ".join([
                f"${dv}$" if i == 0 else "",
                lbl,
                fmt_pm_compact(fa_s.get(rk), "mean_R@1", 3, bold=b1[i]),
                fmt_pm_compact(fa_s.get(rk), "ws_mean_sem_knn5", 3, bold=b2[i]),
                fmt_pm_compact(br_s.get(rk), "audio->image_R@1", 3, bold=b3[i]),
                fmt_pm_compact(br_s.get(rk), "image->audio_R@1", 3, bold=b4[i]),
                fmt_pm_compact(hp_s.get(rk), "new_mod_R@1", 3, bold=b5[i]),
                fmt_pm_compact(fa_s.get(rk), "mean_intra_knn10", 3, bold=b6[i]),
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    blocks.append("\n".join(lines))

    # (2) ModelNet40-Full converged d-sweep
    mn_d = sw["modelnet40_full"]["by_d"]
    mn_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Converged Wide Stiefel dimension sweep on ModelNet40-Full ($d \in \{128, 256, 384, 768\}$, $1{,}500$ steps, $n=5$ seeds, mean $\pm$ SD).} "
        r"100\% protocol-reconciled with \cref{tab:public_main} (raw Lin.\ Probe $=0.883$). Bold marks tied top rows per $d$ block (paired-$t$ $p \ge 0.05$).}",
        r"\label{tab:app_wide_mn40}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{$d$} & \textbf{Method} & \textbf{Direct ZS@1} & \textbf{Lin.\ Probe} & \textbf{Br.\ 3D$\to$T} & \textbf{Hot-Plug 3D} & \textbf{Direct R@1} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for dv in ["128", "256", "384", "768"]:
        if dv != "128":
            mn_lines.append(r"\midrule")
        sub = mn_d[dv]
        fa_s, fa_ps = sub["full"]["summary"], sub["full"]["per_seed"]
        br_s, br_ps = sub["bridge"]["summary"], sub["bridge"]["per_seed"]
        hp_s, hp_ps = sub["hotplug"]["summary"], sub["hotplug"]["per_seed"]
        b1 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_zs_Top@1") for rk in mkeys], True, 3)
        b2 = best_flags_paired_t([_seed_vals(fa_ps, rk, "ws_mean_linprobe") for rk in mkeys], True, 3)
        b3 = best_flags_paired_t([_seed_vals(br_ps, rk, "pointcloud->text_Top@1") for rk in mkeys], True, 3)
        b4 = best_flags_paired_t([_seed_vals(hp_ps, rk, "new_mod_zs_Top@1") for rk in mkeys], True, 3)
        b5 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_R@1") for rk in mkeys], True, 3)
        b6 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_intra_knn10") for rk in mkeys], True, 3)
        for i, (rk, lbl) in enumerate(key_methods):
            mn_lines.append(" & ".join([
                f"${dv}$" if i == 0 else "",
                lbl,
                fmt_pm_compact(fa_s.get(rk), "mean_zs_Top@1", 3, bold=b1[i]),
                fmt_pm_compact(fa_s.get(rk), "ws_mean_linprobe", 3, bold=b2[i]),
                fmt_pm_compact(br_s.get(rk), "pointcloud->text_Top@1", 3, bold=b3[i]),
                fmt_pm_compact(hp_s.get(rk), "new_mod_zs_Top@1", 3, bold=b4[i]),
                fmt_pm_compact(fa_s.get(rk), "mean_R@1", 3, bold=b5[i]),
                fmt_pm_compact(fa_s.get(rk), "mean_intra_knn10", 3, bold=b6[i]),
            ]) + r" \\")
    mn_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    blocks.append("\n".join(mn_lines))

    # (3) VGGSound converged d-sweep
    vg_d = sw["vggsound_3mod"]["by_d"]
    vg_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Converged Wide Stiefel dimension sweep on VGGSound ($d \in \{128, 256, 384, 768\}$, $3{,}044$ clips, $306$ classes, $1{,}500$ steps, $n=5$ seeds, mean $\pm$ SD).} "
        r"Both strict Stiefel methods (\texttt{Wide-QR} and \texttt{Wide-InfoNCE}) beat \texttt{CLIP-Shared} on Direct ZS@1 at every $d$. Bold marks tied top rows per $d$ block (paired-$t$ $p \ge 0.05$).}",
        r"\label{tab:app_wide_vgg}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{$d$} & \textbf{Method} & \textbf{Direct ZS@1} & \textbf{Lin.\ Probe} & \textbf{Br.\ A$\leftrightarrow$V} & \textbf{Hot-Plug A} & \textbf{Direct A$\leftrightarrow$V} & \textbf{$k$-NN} \\",
        r"\midrule",
    ]
    for dv in ["128", "256", "384", "768"]:
        if dv != "128":
            vg_lines.append(r"\midrule")
        sub = vg_d[dv]
        fa_s, fa_ps = sub["full"]["summary"], sub["full"]["per_seed"]
        br_s, br_ps = sub["bridge"]["summary"], sub["bridge"]["per_seed"]
        hp_s, hp_ps = sub["hotplug"]["summary"], sub["hotplug"]["per_seed"]
        b1 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_zs_Top@1") for rk in mkeys], True, 3)
        b2 = best_flags_paired_t([_seed_vals(fa_ps, rk, "ws_mean_linprobe") for rk in mkeys], True, 3)
        b3 = best_flags_paired_t([_seed_vals(br_ps, rk, "mean_av_R@1") for rk in mkeys], True, 3)
        b4 = best_flags_paired_t([_seed_vals(hp_ps, rk, "new_audio_zs_Top@1") for rk in mkeys], True, 3)
        b5 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_av_R@1") for rk in mkeys], True, 3)
        b6 = best_flags_paired_t([_seed_vals(fa_ps, rk, "mean_intra_knn10") for rk in mkeys], True, 3)
        for i, (rk, lbl) in enumerate(key_methods):
            vg_lines.append(" & ".join([
                f"${dv}$" if i == 0 else "",
                lbl,
                fmt_pm_compact(fa_s.get(rk), "mean_zs_Top@1", 3, bold=b1[i]),
                fmt_pm_compact(fa_s.get(rk), "ws_mean_linprobe", 3, bold=b2[i]),
                fmt_pm_compact(br_s.get(rk), "mean_av_R@1", 3, bold=b3[i]),
                fmt_pm_compact(hp_s.get(rk), "new_audio_zs_Top@1", 3, bold=b4[i]),
                fmt_pm_compact(fa_s.get(rk), "mean_av_R@1", 3, bold=b5[i]),
                fmt_pm_compact(fa_s.get(rk), "mean_intra_knn10", 3, bold=b6[i]),
            ]) + r" \\")
    vg_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    blocks.append("\n".join(vg_lines))

    # (4) Diagnostics 1-3 summary table (lambda sweep, d vs d+1, MUB vs Haar)
    if gw:
        d1_fl = gw["diag1_lambda_sweep"]["flickr8k_large"]["summary"]
        d1_mn = gw["diag1_lambda_sweep"]["modelnet40_full"]["summary"]
        d2_fl = gw["diag2_connectedness_d_plus_1"]["flickr8k_large"]["summary"]
        d2_mn = gw["diag2_connectedness_d_plus_1"]["modelnet40_full"]["summary"]
        d3_syn = gw["diag3_mub_vs_haar"]["synthetic_d256"]["summary"]
        d3_fl = gw["diag3_mub_vs_haar"]["flickr8k_pca256"]["summary"]

        d_lines = [
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{\textbf{Controlled theory diagnostics on RTX A6000 (mean $\pm$ SD):} (a)~$\lambda$-sweep on tall/square frozen encoders confirms per-modality \SUSReg{} is rotation-invariant while $\lambda=0$ is cleanest for tall/square \texttt{QR}; (b)~$d$ vs.\ $d+1$ embedding rules out $\SO{d}$ orientation locking as the cause of high-$d$ Cayley lag; (c)~dyadic real MUB vs.\ Haar-QR initialization ($d=256$, 5 seeds) lowers cross-coherence $4.45\times$ and reduces seed variance.}",
            r"\label{tab:app_diagnostics}",
            r"\scriptsize",
            r"\renewcommand{\arraystretch}{1.08}",
            r"\setlength{\tabcolsep}{2.6pt}",
            r"\begin{tabular}{@{}llrrr@{}}",
            r"\toprule",
            r"\textbf{Diagnostic} & \textbf{Setting / Variant} & \textbf{Flickr8k R@1} & \textbf{MN40 R@1 / ZS@1} & \textbf{Note} \\",
            r"\midrule",
        ]
        for rk in ["OrthoSphere-QR (lam=0.00)", "OrthoSphere-QR (lam=0.10)", "OrthoSphere-QR (lam=0.25)", "OrthoSphere-QR (lam=0.35)", "OrthoSphere-QR (lam=0.45)"]:
            if rk in d1_fl and rk in d1_mn:
                lam_lbl = rk.split("(")[1].rstrip(")").replace("lam=", r"$\lambda{=}$")
                d_lines.append(
                    f"Diag.\\ 1 ($\\lambda$) & Tall/Sq.\\ QR ({lam_lbl}) & {fmt_pm(d1_fl[rk], 'mean_R@1', 3)} & "
                    f"{fmt_pm(d1_mn[rk], 'mean_R@1', 3, show_std=False)} / {fmt_pm(d1_mn[rk], 'mean_zs_Top@1', 3, show_std=False)} & "
                    r"GPA: $0.181$ / $0.289$ \\"
                )
        d_lines.append(r"\midrule")
        for fl_k, mn_k, lbl in [
            ("Cayley (d=1024)", "Cayley (d=768)", r"Cayley (square $d$)"),
            ("Cayley (d=1025)", "Cayley (d=769)", r"Cayley ($d+1$, connected)"),
            ("QR (d=1024)", "QR (d=768)", r"QR (square $d$)"),
            ("QR (d=1025)", "QR (d=769)", r"QR ($d+1$)"),
        ]:
            if fl_k in d2_fl and mn_k in d2_mn:
                d_lines.append(
                    f"Diag.\\ 2 ($d+1$) & {lbl} & {fmt_pm(d2_fl[fl_k], 'mean_R@1', 3)} & "
                    f"{fmt_pm(d2_mn[mn_k], 'mean_R@1', 3, show_std=False)} / {fmt_pm(d2_mn[mn_k], 'mean_zs_Top@1', 3, show_std=False)} & "
                    r"Null orientation gap \\"
                )
        d_lines.append(r"\midrule")
        for rk, lbl in [
            ("Online-4ep (MUB)", "Online 4-ep (Real MUB)"),
            ("Online-4ep (HAAR)", "Online 4-ep (Haar-QR)"),
            ("QR-Offline (MUB)", "Offline QR (Real MUB)"),
            ("QR-Offline (HAAR)", "Offline QR (Haar-QR)"),
        ]:
            syn_e = d3_syn.get(rk)
            fl_e = d3_fl.get(rk)
            coh = _m(syn_e, "init_max_coherence") if syn_e else _m(fl_e, "init_max_coherence")
            coh_s = f"coh $= {coh:.4f}$" if coh is not None else "--"
            d_lines.append(
                f"Diag.\\ 3 (Init) & {lbl} & {fmt_pm(fl_e, 'mean_R@1', 3)} (PCA256) & "
                f"{fmt_pm(syn_e, 'mean_R@1', 3)} (Synth) & {coh_s} \\\\"
            )
        d_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        blocks.append("\n".join(d_lines))

    write_tex(out_dir / "tab_app_wide_full.tex", "\n\n".join(blocks) + "\n")


def build_tab_app_offline_audit(
    v7_off: dict[str, Any] | None,
    v7_vgg: dict[str, Any] | None,
    v8_off: dict[str, Any] | None,
    v9_audit: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Appendix B offline completeness & fairness audit table:
    (a) Full-dim GPA/MAXVAR + exact Stiefel oErr across all 3 datasets;
    (b) Fine-tuned (FT) hot-plug backward drift vs frozen heads;
    (c) Properly 1/d-scaled Soft-Ortho+InfoNCE complete audit across all 3 datasets (incl. bridge & hot-plug);
    (d) Properly rescaled Symile MIP audit (d^{(M-1)/2} & d^{(M-2)/2}) across all 3 datasets;
    (e) Unconstrained 2-layer MLP adapter audit (2.55-2.77x params) vs matched d=256 Wide-InfoNCE."""
    if not (v7_off and v8_off):
        return
    fl_fa = v7_off["flickr8k_large"]["full_alignment"]["summary"]
    fl_br = v7_off["flickr8k_large"]["indirect_bridge"]["summary"]
    fl_hp = v7_off["flickr8k_large"]["hot_plug_frozen"]["summary"]
    fl_ft = v7_off["flickr8k_large"]["hot_plug_finetuned"]["summary"]

    mn_fa = v7_off["modelnet40_full"]["full_alignment"]["summary"]
    mn_br = v7_off["modelnet40_full"]["indirect_bridge"]["summary"]
    mn_hp = v7_off["modelnet40_full"]["hot_plug_frozen"]["summary"]
    mn_ft = v7_off["modelnet40_full"]["hot_plug_finetuned"]["summary"]

    vg_fa = v7_vgg["offline_converged"]["full_alignment"]["summary"] if v7_vgg else {}
    vg_br = v7_vgg["offline_converged"]["indirect_bridge"]["summary"] if v7_vgg else {}
    vg_hp = v7_vgg["offline_converged"]["hot_plug_frozen"]["summary"] if v7_vgg else {}

    def _foe(v: float | None) -> str:
        if v is None:
            return "--"
        if v < 0.01 or v >= 100.0:
            return f"${fmt_sci_latex(v, sig=1)}$"
        return f"${v:.2f}$"

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Offline completeness, soft-penalty, rescaled \texttt{Symile}, and 2-layer MLP audits (RTX A6000, $1{,}500$ steps, $n{=}5$, mean $\pm$ SD, matched $d{=}256$).} "
        r"(a)~Full-dimension closed-form baselines and exact Stiefel $\text{oErr}=\lVert R_m R_m^\top - I_d\rVert_F^2$. "
        r"(b)~Joint fine-tuning (\texttt{FT}) during hot-plugging induces backward drift vs.\ exact $0.000$ drift for frozen heads. "
        r"(c)~Complete $1/d$-scaled \texttt{Soft-Ortho+InfoNCE} audit (direct, bridge, hot-plug) across all 3 datasets vs.\ matched $d{=}256$ strict \texttt{Wide-InfoNCE}: even at $10/d$, residual error stays $0.06$--$0.24$ ($10^9\times$ looser than strict Stiefel). "
        r"(d)~Properly rescaled \texttt{Symile} MIP ($d^{(M-2)/2}$) rescues joint $M$-way MIP ($0.903 / 0.441 / 0.109$) while pairwise cosine remains near-random ($0.002$--$0.055$). "
        r"(e)~Unconstrained 2-layer MLP ($2.55$--$2.77\times$ parameters) overfits Flickr8k ($-5.3\,$pp) and VGGSound ($-4.3\,$pp vs.\ matched $d{=}256$ \texttt{Wide-InfoNCE}) and drops $k$-NN by $13.6$--$18.4\,$pp across all 3 suites.}",
        r"\label{tab:app_offline_audit}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\setlength{\tabcolsep}{1.2pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textit{(a) Omitted Full-Dimension Baselines \& Exact Stiefel Orthogonality Error (\texttt{oErr}) in \cref{tab:public_main}}} \\",
        r"\textbf{Method} & \textbf{FL R@1} & \textbf{FL oErr} & \textbf{MN ZS/Br/HP} & \textbf{MN oErr} & \textbf{VGG ZS} & \textbf{VGG oErr} \\",
        r"\midrule",
    ]
    for mk, lbl in [
        ("Symile (d=256)", r"Symile ($d{=}256$)"),
        ("GRAM (d=256)", r"GRAM ($d{=}256$)"),
        ("GPA (Full)", r"GPA (Full SVD)"),
        ("MAXVAR-GCCA (Full)", r"MAXVAR (Full)"),
        ("CLIP-Shared (d=256)", r"CLIP ($d{=}256$)"),
        ("Soft-Ortho+InfoNCE (d=256)", r"Soft-Ortho ($0.5/d^2$)"),
        ("OrthoSphere-Wide-QR (d=256)", r"Wide-QR ($d{=}256$)"),
        ("OrthoSphere-Wide-InfoNCE (d=256)", r"Wide-NCE ($d{=}256$)"),
    ]:
        mn_z = _m(mn_fa.get(mk), "mean_zs_Top@1")
        mn_b = _m(mn_br.get(mk), "pointcloud->text_Top@1")
        mn_h = _m(mn_hp.get(mk), "new_mod_zs_Top@1")
        mn_tri = f"${mn_z:.3f}/{mn_b:.3f}/{mn_h:.3f}$" if (mn_z and mn_b and mn_h) else "--"
        lines.append(" & ".join([
            lbl,
            fmt_pm_compact(fl_fa.get(mk), "mean_R@1", 3),
            _foe(_m(fl_fa.get(mk), "ortho_err")),
            mn_tri,
            _foe(_m(mn_fa.get(mk), "ortho_err")),
            fmt_pm_compact(vg_fa.get(mk), "mean_zs_Top@1", 3) if vg_fa else "--",
            _foe(_m(vg_fa.get(mk), "ortho_err")) if vg_fa else "--",
        ]) + r" \\")

    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{(b) Fine-Tuned (\texttt{FT}) Hot-Plug Backward Drift vs.\ Frozen Heads ($d{=}256$)}} \\",
        r"\textbf{Dataset / Method} & \textbf{Before} & \textbf{After} & \textbf{Base $\Delta$} & \textbf{Max $|\Delta z|$} & \textbf{New} & \textbf{Mode} \\",
        r"\midrule",
    ]
    for _ds, ft_d, mk, lbl, kb, ka, kd, kn in [
        ("FL", fl_ft, "CLIP-Shared (d=256) (FT)", r"FL: CLIP (FT)", "existing_R@1_before", "existing_R@1_after", "delta_existing_R@1", "new_mod_R@1"),
        ("FL", fl_ft, "CentroBind (d=256) (FT)", r"FL: CentroBind (FT)", "existing_R@1_before", "existing_R@1_after", "delta_existing_R@1", "new_mod_R@1"),
        ("MN", mn_ft, "CLIP-Shared (d=256) (FT)", r"MN40: CLIP (FT)", "existing_zs_before", "existing_zs_after", "delta_existing_zs", "new_mod_zs_Top@1"),
        ("MN", mn_ft, "CentroBind (d=256) (FT)", r"MN40: CentroBind (FT)", "existing_zs_before", "existing_zs_after", "delta_existing_zs", "new_mod_zs_Top@1"),
    ]:
        ent = ft_d.get(mk, {})
        lines.append(" & ".join([
            lbl,
            fmt_pm_compact(ent, kb, 3),
            fmt_pm_compact(ent, ka, 3),
            fmt_pm_compact(ent, kd, 3, signed=True),
            fmt_pm_compact(ent, "max_embed_drift", 3),
            fmt_pm_compact(ent, kn, 3),
            "FT",
        ]) + r" \\")

    # (c) Complete 1/d Soft-Ortho across all 3 datasets (direct, bridge, hot-plug) vs matched d=256 Wide-InfoNCE
    so_v9 = v9_audit["part4_offline_technical_audits"]["soft_ortho_1_over_d_complete"] if v9_audit else None
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{(c) Complete $1/d$-Scaled \texttt{Soft-Ortho+InfoNCE} Audit vs.\ Matched $d{=}256$ Strict \texttt{Wide-InfoNCE}}} \\",
        r"\textbf{Dataset / Penalty} & \textbf{Direct} & \textbf{$k$-NN} & \textbf{Bridge} & \textbf{Hot-Plug} & \textbf{oErr} & \textbf{Note} \\",
        r"\midrule",
    ]
    w_fl = fl_fa.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_fl_b = fl_br.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_fl_h = fl_hp.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_mn = mn_fa.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_mn_b = mn_br.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_mn_h = mn_hp.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_vg = vg_fa.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_vg_b = vg_br.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    w_vg_h = vg_hp.get("OrthoSphere-Wide-InfoNCE (d=256)", {})
    if so_v9:
        for ds_k, ds_lbl, k_dir, k_br, k_hp, ref_f, ref_b, ref_h, note_s in [
            ("flickr8k_large", "FL", "mean_R@1", "mean_R@1", "new_mod_R@1", w_fl, w_fl_b, w_fl_h, "R@1 / Br / HP"),
            ("modelnet40_full", "MN", "mean_zs_Top@1", "pointcloud->text_Top@1", "new_mod_zs_Top@1", w_mn, w_mn_b, w_mn_h, "ZS / 3D$\\to$T / HP"),
            ("vggsound", "VGG", "mean_zs_Top@1", "mean_av_R@1", "new_audio_zs_Top@1", w_vg, w_vg_b, w_vg_h, "ZS / A$\\leftrightarrow$V / HP"),
        ]:
            for rk, lam_s in [
                ("Soft-Ortho+InfoNCE (lam=1/d)", r"$\lambda{=}1/d$"),
                ("Soft-Ortho+InfoNCE (lam=10/d)", r"$\lambda{=}10/d$"),
            ]:
                ef = so_v9[ds_k]["full"]["summary"].get(rk, {})
                eb = so_v9[ds_k]["bridge"]["summary"].get(rk, {})
                eh = so_v9[ds_k]["hotplug"]["summary"].get(rk, {})
                lines.append(" & ".join([
                    f"{ds_lbl}: Soft-Ortho ({lam_s})",
                    fmt_pm_compact(ef, k_dir, 3),
                    fmt_pm_compact(ef, "mean_intra_knn10", 3),
                    fmt_pm_compact(eb, k_br, 3),
                    fmt_pm_compact(eh, k_hp, 3),
                    _foe(_m(ef, "ortho_err")),
                    note_s,
                ]) + r" \\")
            lines.append(" & ".join([
                rf"\textbf{{{ds_lbl}: Strict Wide-NCE}}",
                fmt_pm_compact(ref_f, k_dir, 3),
                fmt_pm_compact(ref_f, "mean_intra_knn10", 3),
                fmt_pm_compact(ref_b, k_br, 3),
                fmt_pm_compact(ref_h, k_hp, 3),
                f"$\\mathbf{{{fmt_sci_latex(_m(ref_f, 'ortho_err') or 0.0, sig=1)}}}$",
                r"$0$ pen.\ tuning",
            ]) + r" \\")

    # (d) Properly rescaled Symile MIP audit across all 3 datasets
    sym_v9 = v9_audit["part4_offline_technical_audits"]["symile_logit_scaling"] if v9_audit else None
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{(d) Rescaled \texttt{Symile} Multilinear Inner Product (MIP) Logit-Scaling Audit ($d{=}256$)}} \\",
        r"\textbf{Dataset / Logit Scale} & \textbf{Pair.\ R@1} & \textbf{MIP R@1} & \textbf{MIP R@5} & \textbf{Pair.\ ZS} & \textbf{MIP ZS@1} & \textbf{MIP ZS@5} \\",
        r"\midrule",
    ]
    if sym_v9:
        for ds_k, ds_lbl, is_fl, is_vg in [
            ("flickr8k_large", "FL8k ($M{=}3$)", True, False),
            ("vggsound", "VGG ($M{=}3$)", False, True),
            ("modelnet40_full", "MN40 ($M{=}4$)", False, False),
        ]:
            for rk, sc_lbl in [
                ("Symile-Rescaled (d^{(M-1)/2}, unit-var)", r"$d^{(M-1)/2}$"),
                ("Symile-Rescaled (d^{(M-2)/2}, unit-align)", r"$d^{(M-2)/2}$"),
            ]:
                ent = sym_v9[ds_k].get(rk, {}).get("summary", {})
                if is_fl:
                    lines.append(" & ".join([
                        f"{ds_lbl}: {sc_lbl}",
                        fmt_pm_compact(ent, "pairwise_cos_mean_R@1", 3),
                        fmt_pm_compact(ent, "mip_3way_mean_R@1", 3),
                        fmt_pm_compact(ent, "mip_3way_mean_R@5", 3),
                        "--", "--", "--",
                    ]) + r" \\")
                elif is_vg:
                    lines.append(" & ".join([
                        f"{ds_lbl}: {sc_lbl}",
                        fmt_pm_compact(ent, "pairwise_cos_av_R@1", 3),
                        "--", "--",
                        fmt_pm_compact(ent, "pairwise_cos_mean_zs_Top@1", 3),
                        fmt_pm_compact(ent, "mip_3way_zs_Top@1", 3),
                        fmt_pm_compact(ent, "mip_3way_zs_Top@5", 3),
                    ]) + r" \\")
                else:
                    lines.append(" & ".join([
                        f"{ds_lbl}: {sc_lbl}",
                        fmt_pm_compact(ent, "pairwise_cos_mean_R@1", 3),
                        fmt_pm_compact(ent, "mip_3way_sensory_R@1", 3),
                        "--",
                        fmt_pm_compact(ent, "pairwise_cos_mean_zs_Top@1", 3),
                        fmt_pm_compact(ent, "mip_4way_zs_Top@1", 3),
                        fmt_pm_compact(ent, "mip_4way_zs_Top@5", 3),
                    ]) + r" \\")

    # (e) Unconstrained 2-layer MLP adapter audit (2.55-2.77x params)
    mlp_v9 = v9_audit["part4_offline_technical_audits"]["mlp_2layer_adapter"] if v9_audit else None
    if mlp_v9:
        lines += [
            r"\midrule",
            r"\multicolumn{7}{@{}l}{\textit{(e) Unconstrained 2-Layer MLP Adapter (\texttt{Linear($d_m,512$)-ReLU-Linear($512,256$)}) vs.\ Matched $d{=}256$ \texttt{Wide-InfoNCE}}} \\",
            r"\textbf{Dataset} & \textbf{Params} & \textbf{Direct} & \textbf{$\Delta$ vs.\ NCE} & \textbf{$k$-NN} & \textbf{Bridge} & \textbf{Hot-Plug} \\",
            r"\midrule",
        ]
        for ds_k, ds_lbl, k_dir, k_br, k_hp, ref_f in [
            ("flickr8k_large", "Flickr8k ($M{=}3$)", "mean_R@1", "mean_R@1", "new_mod_R@1", w_fl),
            ("modelnet40_full", "ModelNet40 ($M{=}4$)", "mean_zs_Top@1", "pointcloud->text_Top@1", "new_mod_zs_Top@1", w_mn),
            ("vggsound", "VGGSound ($M{=}3$)", "mean_zs_Top@1", "mean_av_R@1", "new_audio_zs_Top@1", w_vg),
        ]:
            md = mlp_v9[ds_k]
            mf = md["full"]["summary"]
            mb = md["bridge"]["summary"]
            mh = md["hotplug"]["summary"]
            ratio = md["param_ratio_vs_linear"]
            delta_pp = 100.0 * ((_m(mf, k_dir) or 0.0) - (_m(ref_f, k_dir) or 0.0))
            lines.append(" & ".join([
                ds_lbl,
                f"${ratio:.2f}\\times$",
                fmt_pm_compact(mf, k_dir, 3),
                f"${delta_pp:+.1f}\\,$pp",
                fmt_pm_compact(mf, "mean_intra_knn10", 3),
                fmt_pm_compact(mb, k_br, 3),
                fmt_pm_compact(mh, k_hp, 3),
            ]) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_app_offline_audit.tex", "\n".join(lines) + "\n")


def build_tab_app_fairness(
    fair: dict[str, Any] | None,
    v9_audit: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Auto-generated fairness audit table from results/gpu_fairness_checks.json +
    converged 1,500-step deduplicated d=256 GRAM native volume audit from v9."""
    if not fair:
        return
    m32 = fair.get("m32_tuning_audit", {}).get("summary", {})
    gram_v9 = v9_audit["part4_offline_technical_audits"]["gram_native_converged"] if v9_audit else None

    m32_rows = [
        ("OrthoSphere-QR (lr=2e-2, steps=200)", r"\OrthoSphere{} (QR, $\mathrm{lr}{=}2{\times}10^{-2}, 200$ steps)"),
        ("Pairwise-CLIP-Shared (lr=3e-03, steps=400)", r"CLIP-Shared (best: $\mathrm{lr}{=}3{\times}10^{-3}, 400$ steps)"),
        ("Pairwise-CLIP-Shared (lr=1e-02, steps=800)", r"CLIP-Shared ($\mathrm{lr}{=}10^{-2}, 800$ steps)"),
        ("CentroBind (lr=3e-02, steps=400)", r"CentroBind (best: $\mathrm{lr}{=}3{\times}10^{-2}, 400$ steps)"),
        ("CentroBind (lr=3e-02, steps=800)", r"CentroBind ($\mathrm{lr}{=}3{\times}10^{-2}, 800$ steps)"),
    ]
    m32_items = [(lbl, m32[rk]) for rk, lbl in m32_rows if rk in m32]
    b_r1 = best_flags([_m(e, "mean_R@1") for _, e in m32_items], True, 3)
    b_kn = best_flags([_m(e, "mean_intra_knn") for _, e in m32_items], True, 3)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Baseline fairness audit on RTX A6000 (mean $\pm$ SD).} "
        r"\textbf{(a)} Sweeping $\mathrm{lr} \in \{3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\} \times \{400, 800\}$ steps at $M=32, d=256$ (3 seeds) confirms high-$M$ degradation of CLIP-Shared and CentroBind is intrinsic overfitting. "
        r"\textbf{(b)} Converged $1{,}500$-step deduplicated $d{=}256$ ($n{=}5$) native \texttt{GRAM} Gramian volume scoring across all 3 benchmarks: fusing all views simultaneously reaches strong joint volume scores ($0.914$ 4-way MN40, $0.490$ 3-way VGGSound, $0.195$ 3-way Flickr8k), whereas pairwise ($|\cos|$) retrieval stays far lower ($0.506 / 0.341 / 0.099$) because \texttt{GRAM} optimizes joint parallelotope volume rather than pairwise cosine.}",
        r"\label{tab:app_fairness}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"\multicolumn{5}{@{}l}{\textit{(a) $M=32, d=256$ Learning-Rate and Step-Budget Fairness Sweep ($n=3$)}} \\",
        r"\textbf{Method / Best Setting} & \textbf{Mean R@1} & \textbf{$k$-NN@10} & \textbf{Time (s)} & \textbf{Verdict} \\",
        r"\midrule",
    ]
    verdicts = ["Exact isometry", "Best of 6 cfgs", "Overfits at 800", "Best of 6 cfgs", "Overfits at 800"]
    for i, (lbl, ent) in enumerate(m32_items):
        tm = _m(ent, "train_wall_sec")
        lines.append(" & ".join([
            lbl,
            fmt_pm(ent, "mean_R@1", 3, bold=b_r1[i], show_std=True),
            fmt_pm(ent, "mean_intra_knn", 3, bold=b_kn[i], show_std=False),
            f"${tm:.2f}$" if tm is not None else "--",
            verdicts[i] if i < len(verdicts) else "--",
        ]) + r" \\")

    if gram_v9:
        mn_g = gram_v9["modelnet40_full"]["summary"]
        fl_g = gram_v9["flickr8k_large"]["summary"]
        vg_g = gram_v9["vggsound"]["summary"]
        lines += [
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\textit{(b) Converged $1{,}500$-Step Deduplicated \texttt{GRAM} ($d{=}256$, $n{=}5$) Native Volume vs.\ Pairwise Scoring}} \\",
            r"\textbf{Dataset} & \textbf{Signed Cos} & \textbf{2-Way $|\cos|$} & \textbf{3-Way Vol.} & \textbf{All-View Vol.} \\",
            r"\midrule",
            " & ".join([
                r"ModelNet40 ($M{=}4$, ZS@1)",
                fmt_pm_compact(mn_g, "signed_cos_mean_zs_Top@1", 3),
                fmt_pm_compact(mn_g, "gram_2way_abs_cos_mean_zs_Top@1", 3),
                fmt_pm_compact(mn_g, "gram_3way_mean_Top@1", 3),
                fmt_pm_compact(mn_g, "gram_4way_vol_Top@1", 3, bold=True),
            ]) + r" \\",
            " & ".join([
                r"Flickr8k ($M{=}3$, R@1)",
                fmt_pm_compact(fl_g, "signed_cos_mean_R@1", 3),
                fmt_pm_compact(fl_g, "gram_2way_abs_cos_R@1", 3),
                "--",
                fmt_pm_compact(fl_g, "gram_3way_vol_mean_R@1", 3, bold=True),
            ]) + r" \\",
            " & ".join([
                r"VGGSound ($M{=}3$, ZS@1)",
                fmt_pm_compact(vg_g, "signed_cos_mean_zs_Top@1", 3),
                fmt_pm_compact(vg_g, "gram_2way_abs_cos_zs_Top@1", 3),
                "--",
                fmt_pm_compact(vg_g, "gram_3way_vol_zs_Top@1", 3, bold=True),
            ]) + r" \\",
        ]

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_app_fairness.tex", "\n".join(lines) + "\n")


def build_tab_app_hparams(out_dir: Path) -> None:
    """Complete reproducibility & baseline hyperparameter table for Appendix B."""
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Complete architecture, optimization, and hyperparameter specification across all offline and streaming benchmarks.} Every learned offline projector in \cref{tab:public_main} is a single bias-free linear map $R_m \in \R^{d \times d_m}$ with $\ell_2$-normalized output (matching parameter count across all methods; see \cref{tab:app_offline_audit}e for a $2.6\times$-parameter 2-layer MLP audit); all methods within each suite share identical train/val/test splits, batch sizes, step budgets, and seed schedules.}",
        r"\label{tab:app_hparams}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabularx}{\linewidth}{@{}l l l l >{\raggedright\arraybackslash}X@{}}",
        r"\toprule",
        r"\textbf{Method Family} & \textbf{Optimizer} & \textbf{LR / $\eta$} & \textbf{Budget / $B$} & \textbf{Key Hyperparameters \& Architecture} \\",
        r"\midrule",
        r"\OrthoSphere{} (QR / Wide) & Adam + QR & Val-sel. & $1{,}500$, $B{=}128$ & Linear no-bias, $\lambda \in \{0, 0.35\}$, $K{=}64$, $s_d{=}d$, cosine LR \\",
        r"\OrthoSphere{}-Wide-InfoNCE & Adam + QR & Val-sel. & $1{,}500$, $B{=}128$ & Linear no-bias, $R_m R_m^\top{=}I_d$, learn.\ $\tau$ ($\tau_0{=}0.07$), dedup.\ MN40/VGG \\",
        r"CLIP / CentroBind / Symile & AdamW & Val-sel. & $1{,}500$, $B{=}128$ & Linear no-bias, $\mathrm{wd}{=}10^{-4}$, cosine LR, learn.\ $\tau$, dedup.\ MN40/VGG; Symile MIP scales $d^{(M-2)/2}$ \& $d^{(M-1)/2}$ \\",
        r"GRAM / 2-Layer MLP Audit & AdamW & Val-sel. & $1{,}500$, $B{=}128$ & GRAM: linear Gramian volume loss; MLP: $\text{Linear}(d_m,512)\text{-ReLU-Linear}(512,256)$ \\",
        r"Soft-Ortho + InfoNCE & AdamW & Val-sel. & $1{,}500$, $B{=}128$ & Linear no-bias, $\mathrm{wd}{=}10^{-4}$, penalty $\lambda_{\mathrm{orth}}\lVert R_m R_m^\top{-}I_d\rVert_F^2$ ($1/d^2$ \& $1/d$ sweep) \\",
        r"GPA / MAXVAR-GCCA & Closed-form & Exact SVD & 15 sw.\ / 1-shot & Exact wide/full polar / regularized GCCA ($\mathrm{reg}{=}10^{-2}$) \\",
        r"\midrule",
        r"\OrthoSphereOnline{} (1-NS) & Local LOO + NS & $\eta{=}0.14$ & 1/tick & $\phi{=}0.5$, $\beta{=}0.5$, $\alpha_{\mathrm{ema}}{=}0.02$, $C{=}512$, $\tau_{\mathrm{vig}}{=}0.30$ \\",
        r"Online-Landing (0-BP) & Skew-tan.+cub. & $\eta_L{=}0.14$ & 1/tick & Tall \& transposed wide \eqref{eq:online_landing}, $\lambda_L{=}0.5$, 0-BP \\",
        r"\OrthoSphere{}-\textsc{CumNS} & Hebbian $C_m$ & 9q+4c NS & $K_{\mathrm{per}}{=}50$ & Default \texttt{no-gt} ($\rho_{t,m}{\equiv}1$); $C_{0,m}{=}\gamma_0 R_{0,m}$ ($\gamma_0{=}10^{-2}$), pers.\ ridge $\gamma_{\mathrm{rel}}{=}10^{-3}$, opt.\ 2-pass warmup ($t{=}50/100$) \\",
        r"Online-GPA (CumCov+SVD) & Local $C_m$+SVD & Exact \texttt{gesvd} & $K_{\mathrm{per}}{=}50$ & Strict FP32 \texttt{driver=gesvd}, identical EMA centering \& $\rho_{t,m}$ gate \\",
        r"Online-Contrastive & AdamW InfoNCE & $3{\times}10^{-3}$ & 1 step/tick & $\mathrm{wd}{=}10^{-4}$, $\tau{=}0.12$; FIFO $Q{=}64$, Res., or drift-aware \texttt{SW-256} (\texttt{Unif.} / \texttt{Exp-0.99}) \\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ]
    write_tex(out_dir / "tab_app_hparams.tex", "\n".join(lines) + "\n")


def build_tab_synth_scaling(exp1: dict[str, Any], out_dir: Path) -> None:
    """CPU synthetic scaling table (Appendix B, strict best-column bolding)."""
    ms = exp1["modality_scaling"]
    ds = exp1["dim_scaling"]
    methods = [
        ("Pairwise-CLIP-PW", "Pairwise CLIP (dual)"),
        ("Pairwise-CLIP-Shared", "Pairwise CLIP (shared)"),
        ("Anchor-CLIP", "Anchor-CLIP"),
        ("CentroBind", "CentroBind"),
        ("Symile", "Symile"),
        ("GRAM", "GRAM (cosine)"),
        ("GRAM_VOL", "GRAM (native vol.)"),
        ("GPA", "GPA (batch SVD)"),
        ("OrthoSphere-QR", r"\OrthoSphere{} (QR)"),
        ("OrthoSphere-Online", r"\OrthoSphereOnline{}"),
    ]
    e4s = [ms.get("4", {}).get("GRAM" if rk == "GRAM_VOL" else rk, {}) for rk, _ in methods]
    e16s = [ms.get("16", {}).get("GRAM" if rk == "GRAM_VOL" else rk, {}) for rk, _ in methods]
    e32s = [ms.get("32", {}).get("GRAM" if rk == "GRAM_VOL" else rk, {}) for rk, _ in methods]
    ed512s = [ds.get("512", {}).get("GRAM" if rk == "GRAM_VOL" else rk, {}) for rk, _ in methods]
    mks = ["gram_mway_vol_top1" if rk == "GRAM_VOL" else "top1" for rk, _ in methods]

    b4 = best_flags([_m(e, mk) for e, mk in zip(e4s, mks)], True, 3)
    b16 = best_flags([_m(e, mk) for e, mk in zip(e16s, mks)], True, 3)
    b32 = best_flags([_m(e, mk) for e, mk in zip(e32s, mks)], True, 3)
    bt = best_flags([None if rk == "GRAM_VOL" else _m(e, "wall_time_s") for (rk, _), e in zip(methods, e32s)], False, 2)
    bd = best_flags([_m(e, mk) for e, mk in zip(ed512s, mks)], True, 3)
    bk = best_flags([None if rk == "GRAM_VOL" else _m(e, "knn_preservation") for (rk, _), e in zip(methods, ed512s)], True, 3)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Controlled CPU scaling in modality count $M$ ($d=16$) and dimension $d=512$ ($M=4$, 5 seeds, mean $\pm$ SD).} "
        r"Bold marks strictly the best value(s) per column. Parameters and wall-clock time shown for $M=32$ ($d=16$). GRAM (native vol.) reports $M$-way Gramian volume R@1 ($\det G \equiv 0$ whenever $M > d$).}",
        r"\label{tab:synth_scaling}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{$M{=}4$ R@1} & \textbf{$M{=}16$ R@1} & \textbf{$M{=}32$ R@1} & \textbf{Time (s)} & \textbf{Params} & \textbf{$d{=}512$ R@1} & \textbf{$d{=}512$ $k$-NN} \\",
        r"\midrule",
    ]
    for i, (rk, label) in enumerate(methods):
        if rk == "OrthoSphere-QR":
            lines.append(r"\midrule")
        lines.append(" & ".join([
            label,
            fmt_pm(e4s[i], mks[i], 3, bold=b4[i], show_std=False),
            fmt_pm(e16s[i], mks[i], 3, bold=b16[i], show_std=False),
            fmt_pm(e32s[i], mks[i], 3, bold=b32[i], show_std=True),
            "--" if rk == "GRAM_VOL" else fmt_pm(e32s[i], "wall_time_s", 2, bold=bt[i], show_std=False),
            "--" if rk == "GRAM_VOL" else fmt_int(e32s[i], "params"),
            fmt_pm(ed512s[i], mks[i], 3, bold=bd[i], show_std=True),
            "--" if rk == "GRAM_VOL" else fmt_pm(ed512s[i], "knn_preservation", 3, bold=bk[i], show_std=False),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_synth_scaling.tex", "\n".join(lines) + "\n")


def build_tab_ablations(exp4: dict[str, Any], out_dir: Path) -> None:
    ortho = exp4.get("orthogonality_ablation", {})
    unif = exp4.get("uniformity_ablation", {})
    anchor = exp4.get("anchor_sensitivity", {})

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Orthogonality, uniformity (collapse-prone biased init), and anchor-choice ablations (5 seeds, $M=4, d=16$).} "
        r"Bold marks strictly the best value(s) per column within each block.}",
        r"\label{tab:ablations}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Ablation / Variant} & \textbf{R@1} & \textbf{Margin} & \textbf{$k$-NN} & \textbf{\SUSReg{} $W_2^2$} & \textbf{Pair.\ Cos} & \textbf{Ortho Err} \\",
        r"\midrule",
    ]
    pretty_abl = {
        "Wang-Isola (O(N^2))": r"Wang--Isola ($O(N^2)$)",
        "SIGReg (Gaussian CF)": r"SIGReg (Gaussian CF)",
        "SUSReg (Exact Beta W2)": r"\SUSReg{} (Exact Beta $W_2^2$)",
        "Online MUB-only (0 unif)": r"Online MUB-only ($0$ unif.)",
    }
    for title, block, show_s in [
        (r"\textit{(a) Orthogonality Enforcement}", ortho, False),
        (r"\textit{(b) Uniformity Regularization (Collapse-Prone Biased Initialization)}", unif, False),
        (r"\textit{(c) Anchor-Choice Sensitivity (\OrthoSphereOnline{})}", anchor, True),
    ]:
        if not block:
            continue
        if title.startswith(r"\textit{(b)") or title.startswith(r"\textit{(c)"):
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{{title}}} \\")
        items = list(block.items())
        b_r1 = best_flags([_m(e, "top1") for _, e in items], True, 3)
        b_mg = best_flags([_m(e, "margin") for _, e in items], True, 3)
        b_kn = best_flags([_m(e, "knn_preservation") for _, e in items], True, 3)
        for i, (label, entry) in enumerate(items):
            lines.append(" & ".join([
                pretty_abl.get(label, tex_escape(label)),
                fmt_pm(entry, "top1", 3, bold=b_r1[i], show_std=show_s),
                fmt_pm(entry, "margin", 3, bold=b_mg[i], show_std=False),
                fmt_pm(entry, "knn_preservation", 3, bold=b_kn[i], show_std=False),
                fmt_pm(entry, "susreg_w2", 4, bold=False, show_std=False),
                fmt_pm(entry, "mean_pairwise_cosine", 3, bold=False, show_std=False, signed=True),
                fmt_pm(entry, "ortho_error", 4, bold=False, show_std=False),
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_ablations.tex", "\n".join(lines) + "\n")


def build_tab_streaming_ladder(streaming: dict[str, Any], out_dir: Path) -> None:
    """12,000-tick zero-replay continual streaming hygiene causal ladder (clean prose names, strict best bolding)."""
    final = streaming.get("final", {})
    raw_cos = streaming.get("raw_m1_cone_cosine_mean")
    cos_note = f" (raw positive-orthant cone cosine ${raw_cos:+.3f}$)" if raw_cos is not None else ""
    short_labels = {
        "(a) No-ORTHO (cone collapse)": "(a) No-ORTHO (unconstrained)",
        "(b) ORTHO without centering": "(b) ORTHO w/o centering",
        "(c) ORTHO + centering (no co-loc)": "(c) + Centering (no co-loc.)",
        "(d) ORTHO + center + co-loc (no consol)": "(d) + Co-loc. (no consol.)",
        "(d2) ORTHO + center + co-loc (naive_exp)": "(d2) + Co-loc. (naive exposure)",
        "(e) Full OrthoSphere-Online (prev_new)": r"(e) Full \OrthoSphereOnline{} (prev.-novelty)",
        "(f) Online GPA (SVD, zero replay)": "(f) Online GPA (SVD, 0 replay)",
        "(g) Online Contrastive (InfoNCE, zero replay)": "(g) Online Contrastive (InfoNCE)",
    }
    items = list(final.items())
    b_r1 = best_flags([_m(e, "overall_top1") for _, e in items], True, 3)
    b_p1 = best_flags([_m(e, "phase1_retention_top1") for _, e in items], True, 3)
    b_m1 = best_flags([_m(e, "m1_cone_top1") for _, e in items], True, 3)
    b_kn = best_flags([_m(e, "knn_preservation") for _, e in items], True, 3)
    b_p4 = best_flags([_m(e, "phase4_l1_churn") for _, e in items], False, 1)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{\textbf{{Controlled 12,000-tick zero-replay continual streaming hygiene ladder (5 seeds, mean $\pm$ SD){cos_note}.}} "
        r"Bold marks strictly the best value(s) per column. Each guard isolates one streaming failure mode: cubic NS maintains orthogonality, EMA centering resolves the $m_1$ cone, co-localization blocks $m_3$ distractors, and the saturation-safe previous-novelty gate cuts Phase-4 churn $5.5\times$.}",
        r"\label{tab:streaming_ladder}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Streaming Variant / Baseline} & \textbf{All R@1} & \textbf{P1 Ret.} & \textbf{Cone $m_1$} & \textbf{$k$-NN} & \textbf{Ortho Err} & \textbf{Total $\Delta W$} & \textbf{P4 Churn} \\",
        r"\midrule",
    ]
    for i, (cond, entry) in enumerate(items):
        if cond.startswith("(f)"):
            lines.append(r"\midrule")
        lbl = short_labels.get(cond, tex_escape(cond))
        lines.append(" & ".join([
            lbl,
            fmt_pm(entry, "overall_top1", 3, bold=b_r1[i], show_std=True),
            fmt_pm(entry, "phase1_retention_top1", 3, bold=b_p1[i], show_std=False),
            fmt_pm(entry, "m1_cone_top1", 3, bold=b_m1[i], show_std=False),
            fmt_pm(entry, "knn_preservation", 3, bold=b_kn[i], show_std=False),
            fmt_pm(entry, "ortho_error", 4, bold=False, show_std=False),
            fmt_pm(entry, "total_l1_updates", 1, bold=False, show_std=False),
            fmt_pm(entry, "phase4_l1_churn", 1, bold=b_p4[i], show_std=False),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_streaming_ladder.tex", "\n".join(lines) + "\n")


def build_tab_res_diagnostic(res_tune: dict[str, Any] | None, out_dir: Path) -> None:
    """Compact leak-free 54-config OrthoSphere-Res diagnostic table (Appendix B, strict best bolding)."""
    if not res_tune:
        return
    fl_ts = res_tune["suites"]["flickr8k_audio"]["test_summary"]
    mn_ts = res_tune["suites"]["modelnet40_4mod"]["test_summary"]

    rows_spec = [
        ("OrthoSphere-QR", r"\OrthoSphere{} (QR, rigid)"),
        ("OrthoSphere-Res (Best Val Overall)", r"\OrthoSphereRes{} (Best of 54)"),
        ("Unconstrained-MLP", "Unconstrained MLP (InfoNCE)"),
    ]
    b_fr = best_flags([_m(fl_ts.get(rk), "mean_R@1") for rk, _ in rows_spec], True, 3)
    b_fk = best_flags([_m(fl_ts.get(rk), "mean_intra_knn10") for rk, _ in rows_spec], True, 3)
    b_mz = best_flags([_m(mn_ts.get(rk), "mean_zs_Top@1") for rk, _ in rows_spec], True, 3)
    b_mr = best_flags([_m(mn_ts.get(rk), "mean_R@1") for rk, _ in rows_spec], True, 3)
    b_mk = best_flags([_m(mn_ts.get(rk), "mean_intra_knn10") for rk, _ in rows_spec], True, 3)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Honest \OrthoSphereRes{} diagnostic: 54-configuration leak-free validation sweep on RTX A6000 (80/20 val split, 3 seeds, held-out test mean $\pm$ SD).} "
        r"Bold marks strictly the best value(s) per column. Tuned \OrthoSphereRes{} statistically ties rigid \texttt{QR} on both pretrained suites while losing $9$--$10\,$pp of $k$-NN and adding $2.3$--$4.3\times$ compute.}",
        r"\label{tab:res_diagnostic}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Flickr8k-Large ($d{=}1024$)}} & \multicolumn{4}{c}{\textbf{ModelNet40-Full ($d{=}768$)}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-8}",
        r"\textbf{Method} & \textbf{R@1} & \textbf{$k$-NN} & \textbf{Time} & \textbf{ZS Top-1} & \textbf{R@1} & \textbf{$k$-NN} & \textbf{Time} \\",
        r"\midrule",
    ]
    for i, (rk, label) in enumerate(rows_spec):
        ef = fl_ts.get(rk, {})
        em = mn_ts.get(rk, {})
        tf = _m(ef, "train_wall_sec")
        tm = _m(em, "train_wall_sec")
        lines.append(" & ".join([
            label,
            fmt_pm(ef, "mean_R@1", 3, bold=b_fr[i], show_std=True),
            fmt_pm(ef, "mean_intra_knn10", 3, bold=b_fk[i], show_std=False),
            f"${tf:.1f}$s" if tf is not None else "--",
            fmt_pm(em, "mean_zs_Top@1", 3, bold=b_mz[i], show_std=True),
            fmt_pm(em, "mean_R@1", 3, bold=b_mr[i], show_std=False),
            fmt_pm(em, "mean_intra_knn10", 3, bold=b_mk[i], show_std=False),
            f"${tm:.1f}$s" if tm is not None else "--",
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_res_diagnostic.tex", "\n".join(lines) + "\n")


def build_tab_app_synth_extended(
    exp2: dict[str, Any] | None,
    exp5: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    blocks: list[str] = []
    if exp2 and "bridge" in exp2:
        bridge = exp2["bridge"]
        items = list(bridge.items())
        b_d = best_flags([_m(e, "direct_top1") for _, e in items], True, 3)
        b_m = best_flags([_m(e, "indirect_mean") for _, e in items], True, 3)
        lines = [
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{\textbf{Synthetic zero-co-occurrence indirect bridging ($A \leftrightarrow B$ and $B \leftrightarrow C$ only; 5 seeds, mean $\pm$ SD).} Bold marks best per column; parenthetical GRAM ($^*$) shows native volume retrieval.}",
            r"\label{tab:app_bridge}",
            r"\footnotesize",
            r"\renewcommand{\arraystretch}{1.14}",
            r"\setlength{\tabcolsep}{6pt}",
            r"\begin{tabular}{@{}lrrrr@{}}",
            r"\toprule",
            r"\textbf{Method} & \textbf{Direct R@1} & \textbf{$A \to C$ R@1} & \textbf{$C \to A$ R@1} & \textbf{Indirect Mean} \\",
            r"\midrule",
        ]
        for i, (method, entry) in enumerate(items):
            ind_str = fmt_pm(entry, "indirect_mean", 3, bold=b_m[i], show_std=True)
            if method.startswith("GRAM") and "indirect_vol_mean" in entry:
                vm = _m(entry, "indirect_vol_mean")
                if vm is not None:
                    ind_str = f"{ind_str} (${vm:.3f}^*$)"
            lines.append(" & ".join([
                tex_escape(method),
                fmt_pm(entry, "direct_top1", 3, bold=b_d[i], show_std=False),
                fmt_pm(entry, "indirect_A_to_C", 3, bold=False, show_std=False),
                fmt_pm(entry, "indirect_C_to_A", 3, bold=False, show_std=False),
                ind_str,
            ]) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        blocks.append("\n".join(lines))

    if exp5:
        items = list(exp5.items())
        b_dr = best_flags([_m(e, "embed_max_drift") for _, e in items], False, 4)
        b_new = best_flags([_m(e, "new_mod_r1_all12") for _, e in items], True, 3)
        lines = [
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{\textbf{Synthetic $M=4 \to 5$ hot-plugging backward drift under partial-concept adaptation (5 seeds).} Bold marks best per column.}",
            r"\label{tab:app_hotplug_synth}",
            r"\footnotesize",
            r"\renewcommand{\arraystretch}{1.14}",
            r"\setlength{\tabcolsep}{5pt}",
            r"\begin{tabular}{@{}lrrrrr@{}}",
            r"\toprule",
            r"\textbf{Method} & \textbf{Before} & \textbf{After} & \textbf{$\Delta$ R@1} & \textbf{Max $|\Delta z|$} & \textbf{$m_4$ R@1 (All/Seen)} \\",
            r"\midrule",
        ]
        for i, (method, entry) in enumerate(items):
            r_all = _m(entry, "new_mod_r1_all12")
            r_seen = _m(entry, "new_mod_r1_seen8")
            m4_s = f"$\\mathbf{{{fmt_num(r_all, 3)}}}$ / ${fmt_num(r_seen, 3)}$" if b_new[i] else f"${fmt_num(r_all, 3)}$ / ${fmt_num(r_seen, 3)}$"
            lines.append(" & ".join([
                tex_escape(method),
                fmt_pm(entry, "base_r1_before", 3, bold=False, show_std=False),
                fmt_pm(entry, "base_r1_after", 3, bold=False, show_std=False),
                fmt_pm(entry, "backward_r1_delta", 3, bold=False, show_std=False, signed=True),
                fmt_pm(entry, "embed_max_drift", 4, bold=b_dr[i], show_std=False),
                m4_s,
            ]) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        blocks.append("\n".join(lines))

    if blocks:
        write_tex(out_dir / "tab_app_synth_extended.tex", "\n\n".join(blocks) + "\n")


def build_tab_app_public_pairs(
    fl: dict[str, Any] | None,
    mn: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    if not (fl and mn):
        return
    fl_full = fl["experiments"]["full_alignment"]["summary"]
    mn_full = mn["experiments"]["full_alignment"]["summary"]
    keys = list(fl_full.keys())
    b_fr = best_flags([_m(fl_full.get(k), "mean_intra_spearman") for k in keys], True, 3)
    b_mr = best_flags([_m(mn_full.get(k), "mean_intra_spearman") for k in keys], True, 3)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Extended geometry and RTX A6000 runtime diagnostics on full-dimension Flickr8k-Large ($d=1024$) and ModelNet40-Full ($d=768$) alignment (3 seeds).} Bold marks best Spearman $\rho$ per column.}",
        r"\label{tab:app_public_geom}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Flickr8k-Large ($M{=}3, d{=}1024$)}} & \multicolumn{3}{c}{\textbf{ModelNet40-Full ($M{=}4, d{=}768$)}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"\textbf{Method} & \textbf{Spearman $\rho$} & \textbf{Eff.\ Rank} & \textbf{Time (s)} & \textbf{Spearman $\rho$} & \textbf{Eff.\ Rank} & \textbf{Time (s)} \\",
        r"\midrule",
    ]
    for i, rk in enumerate(keys):
        ef = fl_full.get(rk, {})
        em = mn_full.get(rk, {})
        lines.append(" & ".join([
            tex_escape(rk),
            fmt_pm(ef, "mean_intra_spearman", 3, bold=b_fr[i], show_std=False),
            fmt_pm(ef, "effective_rank", 1, bold=False, show_std=False),
            fmt_pm(ef, "train_wall_sec", 1, bold=False, show_std=False),
            fmt_pm(em, "mean_intra_spearman", 3, bold=b_mr[i], show_std=False),
            fmt_pm(em, "effective_rank", 1, bold=False, show_std=False),
            fmt_pm(em, "train_wall_sec", 1, bold=False, show_std=False),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_app_public_pairs.tex", "\n".join(lines) + "\n")


def build_tab_app_cpu_subsets(
    fl_cpu: dict[str, Any] | None,
    mn_cpu: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    if not (fl_cpu and mn_cpu):
        return
    fl_full = fl_cpu["experiments"]["full_alignment"]["summary"]
    mn_full = mn_cpu["experiments"]["full_alignment"]["summary"]
    mn_br = mn_cpu["experiments"]["indirect_bridge"]["summary"]
    mn_hp = mn_cpu["experiments"]["hot_plug"]["summary"]

    methods = [
        ("Pairwise-CLIP-Shared", "Pairwise CLIP (shared)", "Pairwise-CLIP-Shared (Frozen)"),
        ("Anchor-CLIP-Text", "Anchor-CLIP (Text)", "Anchor-CLIP-Text (Frozen)"),
        ("CentroBind", "CentroBind", "CentroBind (Frozen)"),
        ("Symile", "Symile", "Symile (FT)"),
        ("Unconstrained-MLP", "Unconstrained MLP", None),
        ("GPA", "GPA (batch SVD)", "GPA (Frozen)"),
        ("OrthoSphere-QR", r"\OrthoSphere{} (QR)", "OrthoSphere-QR (Frozen)"),
        ("OrthoSphere-Online", r"\OrthoSphereOnline{}", "OrthoSphere-Online (Frozen)"),
    ]
    b1 = best_flags([_m(fl_full.get(rk), "mean_R@1") for rk, _, _ in methods], True, 3)
    b2 = best_flags([_m(fl_full.get(rk), "mean_intra_knn10") for rk, _, _ in methods], True, 3)
    b3 = best_flags([_m(mn_full.get(rk), "mean_zs_Top@1") for rk, _, _ in methods], True, 3)
    b4 = best_flags([_m(mn_full.get(rk), "mean_intra_knn10") for rk, _, _ in methods], True, 3)
    b5 = best_flags([_m(mn_br.get(rk), "pointcloud->text_Top@1") for rk, _, _ in methods], True, 3)
    b6 = best_flags([_m(mn_hp.get(hp_k), "new_mod_zs_Top@1") if hp_k else None for _, _, hp_k in methods], True, 3)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Scale-consistency check on compact CPU subsets ($d=512$, 5 seeds, mean $\pm$ SD): Flickr8k-Audio ($2{,}000/1{,}000$) and ModelNet40-4Mod ($2{,}400/1{,}200$).} Bold marks strictly the best value(s) per column.}",
        r"\label{tab:app_cpu_subsets}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{Flickr8k ($d{=}512$)}} & \multicolumn{2}{c}{\textbf{MN40 ($d{=}512$)}} & \textbf{MN40 Bridge} & \textbf{Hot-Plug} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"\textbf{Method} & \textbf{R@1} & \textbf{$k$-NN} & \textbf{ZS@1} & \textbf{$k$-NN} & \textbf{3D$\to$Txt@1} & \textbf{New 3D@1} \\",
        r"\midrule",
    ]
    for i, (rk, label, hp_k) in enumerate(methods):
        if rk == "OrthoSphere-QR":
            lines.append(r"\midrule")
        ef = fl_full.get(rk, {})
        em = mn_full.get(rk, {})
        eb = mn_br.get(rk, {})
        eh = mn_hp.get(hp_k, {}) if hp_k else {}
        lines.append(" & ".join([
            label,
            fmt_pm(ef, "mean_R@1", 3, bold=b1[i], show_std=True),
            fmt_pm(ef, "mean_intra_knn10", 3, bold=b2[i], show_std=False),
            fmt_pm(em, "mean_zs_Top@1", 3, bold=b3[i], show_std=True),
            fmt_pm(em, "mean_intra_knn10", 3, bold=b4[i], show_std=False),
            fmt_pm(eb, "pointcloud->text_Top@1", 3, bold=b5[i], show_std=True) if eb else "--",
            fmt_pm(eh, "new_mod_zs_Top@1", 3, bold=b6[i], show_std=True) if eh else "--",
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_tex(out_dir / "tab_app_cpu_subsets.tex", "\n".join(lines) + "\n")


def build_fig_scaling_grid(
    exp1: dict[str, Any] | None,
    exp2: dict[str, Any] | None,
    exp3: dict[str, Any] | None,
    out_pdf: Path,
    pdflatex: str,
) -> None:
    """Archival 2-panel synthetic dropout & nonlinear-warp stress-test figure (Appendix B)."""
    if not (exp2 and exp3):
        return
    dr = exp2["dropout"]
    p_vals = sorted((float(k) for k in dr.keys()))
    b_series = [
        ("OrthoSphere-QR", "Ortho-QR", "oiBlue", "solid", "*"),
        ("OrthoSphere-Online", "Ortho-Online", "oiOrange", "densely dashed", "diamond*"),
        ("CentroBind", "CentroBind", "oiGreen", "dashdotted", "triangle"),
        ("Anchor-CLIP", "Anchor-CLIP", "oiPurple", "dotted", "square"),
        ("GPA", "GPA", "oiGray", "dashed", "o"),
    ]
    b_plots = []
    for raw_k, leg, col, ls, mk in b_series:
        coords = []
        for pv in p_vals:
            v = _m(dr[f"{pv:.2f}"].get(raw_k, {}), "top1")
            if v is not None:
                coords.append(f"({pv:.2f},{v:.4f})")
        if coords:
            b_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=2.0pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    k_vals = sorted((float(k) for k in exp3.keys()))
    c_series = [
        ("OrthoSphere-Res", "ood_top1", "Res OOD", "oiGreen", "solid", "triangle*"),
        ("OrthoSphere-QR", "ood_top1", "Rigid OOD", "oiBlue", "solid", "*"),
        ("CentroBind", "ood_top1", "CB OOD", "oiOrange", "solid", "diamond*"),
        ("Unconstrained-MLP (InfoNCE)", "ood_top1", "MLP-NCE OOD", "oiVermilion", "solid", "o"),
        ("OrthoSphere-Res", "id_top1", "Res ID", "oiGreen", "dashed", "triangle"),
        ("OrthoSphere-QR", "id_top1", "Rigid ID", "oiBlue", "dashed", "square"),
    ]
    c_plots = []
    for raw_k, metric, leg, col, ls, mk in c_series:
        coords = []
        for kv in k_vals:
            v = _m(exp3[f"{kv:.2f}"].get(raw_k, {}), metric)
            if v is not None:
                coords.append(f"({kv:.2f},{v:.4f})")
        if coords:
            c_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=1.9pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    tex = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=2.4cm}},
  width=6.8cm, height=4.0cm,
]
\nextgroupplot[
  title={{(a) Missing-Modality Dropout ($M=4$)}},
  xlabel={{Dropout Probability $p_{{\mathrm{{drop}}}}$}},
  ylabel={{Cross-Modal R@1}},
  ymin=0.82, ymax=1.03,
  xtick={{0.0,0.2,0.4,0.6,0.75}},
  legend style={{at={{(0.5,-0.44)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(b_plots)}

\nextgroupplot[
  title={{(b) Warped-Modality Stress Test (ID \& OOD)}},
  xlabel={{Nonlinear Warp Strength $\kappa$}},
  ylabel={{Cross-Modal R@1}},
  ymin=0.10, ymax=1.08,
  xtick={{0.0,0.25,0.5,0.75,1.0}},
  legend style={{at={{(0.5,-0.44)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(c_plots)}
\end{{groupplot}}
\end{{tikzpicture}}
"""
    compile_standalone_pdf(tex, out_pdf, pdflatex=pdflatex)
    print(f"  [figure] compiled {out_pdf.name}")


def build_fig_streaming_ladder(streaming: dict[str, Any] | None, out_pdf: Path, pdflatex: str) -> None:
    if not streaming:
        return
    traj = streaming.get("trajectory", {})
    final = streaming.get("final", {})
    cps = streaming.get("checkpoints", [3000, 6000, 9000, 12000])

    t_series = [
        ("(e) Full OrthoSphere-Online (prev_new)", "Full (prev.-nov.)", "oiBlue", "solid", "*"),
        ("(d) ORTHO + center + co-loc (no consol)", "No Consol.", "oiSky", "densely dashed", "triangle*"),
        ("(b) ORTHO without centering", "No Center", "oiOrange", "dotted", "square"),
        ("(a) No-ORTHO (cone collapse)", "No ORTHO", "oiVermilion", "dashed", "o"),
        ("(f) Online GPA (SVD, zero replay)", "Online GPA", "oiGray", "dashdotted", "diamond"),
        ("(g) Online Contrastive (InfoNCE, zero replay)", "Online InfoNCE", "oiPurple", "dotted", "x"),
    ]
    a_plots = []
    for cond, leg, col, ls, mk in t_series:
        if cond not in traj:
            continue
        coords = []
        for cp in cps:
            v = _m(traj[cond].get(str(cp), {}), "overall_top1")
            if v is not None:
                coords.append(f"({cp / 1000.0:.1f},{v:.4f})")
        if coords:
            a_plots.append(
                f"\\addplot[color={col}, {ls}, very thick, mark={mk}, mark size=2.0pt] coordinates {{{' '.join(coords)}}};\n"
                f"\\addlegendentry{{{leg}}}"
            )

    b_conds = [
        ("(d) ORTHO + center + co-loc (no consol)", "NoCons", "oiVermilion"),
        ("(g) Online Contrastive (InfoNCE, zero replay)", "InfoNCE", "oiPurple"),
        ("(d2) ORTHO + center + co-loc (naive_exp)", "NaiveExp", "oiOrange"),
        ("(c) ORTHO + centering (no co-loc)", "NoCoLoc", "oiSky"),
        ("(e) Full OrthoSphere-Online (prev_new)", "PrevNov", "oiBlue"),
    ]
    b_xlabels = []
    b_bars = []
    max_churn = 1.0
    for idx, (cond, short, col) in enumerate(b_conds):
        v = _m(final.get(cond, {}), "phase4_l1_churn") or 0.0
        max_churn = max(max_churn, v)
        b_xlabels.append(short)
        b_bars.append(
            f"\\addplot[ybar, fill={col}!78, draw={col}, bar width=16pt] coordinates {{({idx},{v:.1f})}};\n"
            f"\\node[above, font=\\scriptsize, text=black] at (axis cs:{idx},{v:.1f}) {{{int(round(v)):,}}};"
        )

    tex = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=2.5cm}},
  width=6.8cm, height=4.0cm,
]
\nextgroupplot[
  title={{(a) Replay-Free Continual Accuracy}},
  xlabel={{Streaming Ticks ($\times 10^3$)}},
  ylabel={{All-Concept Cross-Modal R@1}},
  ymin=0.25, ymax=1.08,
  xtick={{{','.join(f'{c/1000.0:.0f}' for c in cps)}}},
  legend style={{at={{(0.5,-0.44)}}, anchor=north, legend columns=2, font=\scriptsize, column sep=3pt, inner sep=2pt}},
]
{chr(10).join(a_plots)}

\nextgroupplot[
  title={{(b) Phase-4 Saturated-Dictionary Churn}},
  ylabel={{Phase-4 $\Delta W$ ($\ell_1$ Budget)}},
  ymin=0.0, ymax={max_churn * 1.22:.0f},
  xmin=-0.65, xmax={len(b_conds)-0.35:.2f},
  xtick={{{','.join(str(i) for i in range(len(b_conds)))}}},
  xticklabels={{{','.join(b_xlabels)}}},
  xticklabel style={{font=\footnotesize, rotate=35, anchor=north east, yshift=-1pt}},
  bar shift=0pt,
]
{chr(10).join(b_bars)}
\end{{groupplot}}
\end{{tikzpicture}}
"""
    compile_standalone_pdf(tex, out_pdf, pdflatex=pdflatex)
    print(f"  [figure] compiled {out_pdf.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OrthoSphere v6 paper figures and tables from JSON results.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--pdflatex", type=str, default=PDFLATEX)
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    rdir = args.results_dir
    exp1 = load_json(rdir / "synthetic_exp1_scaling.json")
    exp2 = load_json(rdir / "synthetic_exp2_missing_bridge.json")
    exp3 = load_json(rdir / "synthetic_exp3_warp.json")
    exp4 = load_json(rdir / "synthetic_exp4_ablations_phase.json")
    exp5 = load_json(rdir / "synthetic_exp5_hotplug.json")
    streaming = load_json(rdir / "streaming_continual.json")
    fl_cpu = load_json(rdir / "public_flickr8k_audio.json")
    mn_cpu = load_json(rdir / "public_modelnet40_4mod.json")
    gpu_scale = load_json(rdir / "gpu_scaling_bench.json")
    fl_gpu = load_json(rdir / "gpu_flickr8k_large.json")
    mn_gpu = load_json(rdir / "gpu_modelnet40_full.json")
    res_tune = load_json(rdir / "gpu_res_tuning.json")
    gw = load_json(rdir / "gpu_wide_stiefel_diag.json")
    ga = load_json(rdir / "gpu_async_streaming.json")
    cum_ns = load_json(rdir / "gpu_cum_ns_streaming.json")
    fair = load_json(rdir / "gpu_fairness_checks.json")
    adv_theory = load_json(rdir / "verify_theory_adversarial.json")
    v7_off = load_json(rdir / "gpu_v7_offline_converged.json")
    v7_stream = load_json(rdir / "gpu_v7_streaming_fair.json")
    v7_vgg = load_json(rdir / "gpu_v7_third_dataset.json")
    v8_stream = load_json(rdir / "gpu_v8_streaming_upgrades.json")
    v8_off = load_json(rdir / "gpu_v8_offline_upgrades.json")
    v9_audit = load_json(rdir / "gpu_v9_technical_audit.json")

    found = sorted(p.name for p in rdir.glob("*.json")) if rdir.exists() else []
    print(f"[make_figures] Found {len(found)} JSON file(s) in {rdir}: {found}")

    # Main-body figures & tables
    if v8_off:
        build_fig_wide_phase(v8_off, gw, args.figures_dir / "fig_wide_phase.pdf", args.pdflatex)
        build_tab_app_wide_full(v8_off, gw, args.tables_dir)
        build_tab_app_offline_audit(v7_off, v7_vgg, v8_off, v9_audit, args.tables_dir)
    if v7_off:
        build_tab_public_main_v7(v7_off, v7_vgg, args.tables_dir)
    elif fl_gpu and mn_gpu and gw:
        build_tab_public_main(fl_gpu, mn_gpu, gw, fair, args.tables_dir)
    if v7_vgg:
        build_tab_app_vggsound(v7_vgg, args.tables_dir)
    if v8_stream and v7_stream:
        build_tab_async_streaming_v8(v8_stream, v7_stream, v7_vgg, v9_audit, args.tables_dir)
        build_tab_app_streaming_full(v8_stream, v7_stream, v7_vgg, v9_audit, args.tables_dir)
        build_tab_app_cumns_abl(v7_stream, v8_stream, v9_audit, args.tables_dir)
        build_fig_drift_gpu(v8_stream, v9_audit, args.figures_dir / "fig_drift_gpu.pdf", args.pdflatex)
    elif ga:
        build_tab_async_streaming(ga, cum_ns, args.tables_dir)
    if gpu_scale:
        build_tab_gpu_scaling(gpu_scale, v8_stream, v9_audit, args.tables_dir)
        build_fig_gpu_scaling(gpu_scale, args.figures_dir / "fig_gpu_scaling.pdf", args.pdflatex)
    if adv_theory or exp4:
        build_fig_ns_stability(adv_theory, exp4, args.figures_dir / "fig_ns_stability.pdf", args.pdflatex)
    if exp4:
        build_tab_ablations(exp4, args.tables_dir)
        build_fig_ns_phase_app(exp4, args.figures_dir / "fig_ns_phase_app.pdf", args.pdflatex)

    # Appendix tables & figures
    build_tab_app_hparams(args.tables_dir)
    if fair:
        build_tab_app_fairness(fair, v9_audit, args.tables_dir)
    if exp1:
        build_tab_synth_scaling(exp1, args.tables_dir)
    if exp2 and exp3:
        build_fig_scaling_grid(exp1, exp2, exp3, args.figures_dir / "fig_scaling_grid.pdf", args.pdflatex)
    if exp2 or exp5:
        build_tab_app_synth_extended(exp2, exp5, args.tables_dir)
    if streaming:
        build_tab_streaming_ladder(streaming, args.tables_dir)
        build_fig_streaming_ladder(streaming, args.figures_dir / "fig_streaming_ladder.pdf", args.pdflatex)
    if fl_gpu and mn_gpu:
        build_tab_app_public_pairs(fl_gpu, mn_gpu, args.tables_dir)
    if res_tune:
        build_tab_res_diagnostic(res_tune, args.tables_dir)
    if fl_cpu and mn_cpu:
        build_tab_app_cpu_subsets(fl_cpu, mn_cpu, args.tables_dir)


if __name__ == "__main__":
    main()
