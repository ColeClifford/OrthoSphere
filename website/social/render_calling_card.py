"""Render the two social previews from the paper's own opening.

Run with uv run --with playwright python social/render_calling_card.py
after installing Chromium for Playwright. FOLIO_CHROMIUM can point to a
local executable. The renderer reads local assets only.
"""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CARD_STYLE = """
  .mast { position: static; }
  .mast-row { height: 105px; }
  .brand { font-size: 34px; }
  .cover { min-height: 0; }
  .cover-main { height: calc(100vh - 105px); padding: 0; }
  .topic { font-size: 29px; }
  .cover h1 { font-size: 7.5vw; }
  .question { font-size: 35px; }
  .cover-art .drawing svg { max-height: 75vh; width: 100%; }
  .mast-row .serial { font-size: 18px; letter-spacing: .045em; }
  .address { font: 20px var(--font-mono); color: var(--ink-muted); margin-top: 38px; }
  .chapters, .summary, .cover-links, .scrub, figcaption, .colophon,
  .paper-footer, .essay-section { display: none; }
"""


def render():
    # Use just the cover. Demo modules, data fetching and analytics never run.
    source = (ROOT / "index.html").read_text()
    cover = source[source.index('<header class="mast">'):source.index('    <section class="essay-section"')]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("FOLIO_CHROMIUM"))
        page = browser.new_page(color_scheme="light", device_scale_factor=1)
        page.route("**/*", lambda route: route.abort())
        page.set_content('<!doctype html><meta charset="utf-8">' + cover + '</main>')
        page.add_style_tag(path=ROOT / "folio.css")
        page.add_style_tag(content=CARD_STYLE)
        page.add_script_tag(path=ROOT / "js" / "cover.js")
        page.locator(".drawing svg").wait_for()
        slug = page.locator("h1").inner_text().lower()
        address = source.split('<link rel="canonical" href="https://')[1].split('"')[0].rstrip("/")
        page.evaluate("""([logo, address]) => {
          const brand = document.querySelector('.brand');
          brand.querySelector('img').remove();
          brand.insertAdjacentHTML('afterbegin', logo);
          brand.querySelector('svg').style.width = '1.25em';
          document.querySelector('.mast-row').append(document.querySelector('.colophon > .serial'));
          const line = document.createElement('div');
          line.className = 'address';
          line.textContent = address;
          document.querySelector('.cover-copy').append(line);
        }""", [(ROOT / "favicon.svg").read_text(), address])
        for label, w, h in [('og_card', 1200, 630), ('github_preview', 1280, 640)]:
            page.set_viewport_size(dict(width=w, height=h))
            output = ROOT / "social" / f"{slug}_{label}.png"
            page.screenshot(path=output)
            print(output)
        browser.close()


if __name__ == "__main__":
    render()
