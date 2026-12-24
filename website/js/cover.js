// Portfolio illustration with a single reader-controlled parameter.
(() => {
  const range = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");
  const svg = (body, box = "0 0 400 300") =>
    `<svg viewBox="${box}" fill="none" aria-hidden="true" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round">${body}</svg>`;
  const path = (d, attrs = "") => `<path d="${d}" ${attrs}/>`;
  const dot = (x, y, r, c = "currentColor", attrs = "") =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="none" ${attrs}/>`;
  const highlight = "var(--accent)",
    paper = "var(--bg)",
    ink = "var(--ink)";

  const slider = document.querySelector(".scrub input");
  const value = document.querySelector(".scrub output");
  const drawing = document.querySelector(".drawing");

  function render() {
    const phase = slider.valueAsNumber;
    let out = "";
    // Orthographic graticules, with the same three anchors in both frames.
    const anchors = [
      [-55, -13],
      [16, -60],
      [59, 22],
    ];
    out += range(2, (i) => {
      const color = i ? highlight : ink;
      const radius = 102;
      const meridians = range(
        8,
        (j) => `<ellipse rx="${radius * Math.sin(((j + 1) * Math.PI) / 16)}" ry="${radius}"/>`,
      );
      const parallels = range(11, (j) => {
        const angle = ((j - 5) * Math.PI) / 12;
        return `<ellipse cy="${radius * 0.97 * Math.sin(angle)}" rx="${radius * Math.cos(angle)}" ry="${radius * 0.243 * Math.cos(angle)}"/>`;
      });
      const triangle =
        path("M" + anchors.join(" L") + "Z", 'stroke-width="1.7"') +
        anchors
          .map(([x, y]) => dot(x, y, 4.5, color, `style="stroke:${paper};stroke-width:1.2"`))
          .join("");
      return `<g transform="translate(${133 + 134 * i} 150) rotate(${i ? 28 - phase : -28})" stroke="${color}"><g opacity=".44" stroke-width=".7">${parallels}${meridians}</g><circle r="102" stroke-width="1.3"/>${triangle}</g>`;
    });
    drawing.innerHTML = svg(out);
    value.textContent = phase + "°";
    slider.setAttribute("aria-valuetext", phase + " degrees, " + (56 - phase) + " degrees to align");
  }
  slider.addEventListener("input", render);
  render();
})();
