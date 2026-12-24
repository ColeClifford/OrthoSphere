// Mark the current chapter, including subsections between navigation targets.
(() => {
  const links = [...document.querySelectorAll(".chapters a")];
  const sections = links.map(link => document.querySelector(link.hash));
  const mast = document.querySelector(".mast");
  let active = -1;
  function updateChapter() {
    const edge = mast.offsetHeight + 42;
    let index = 0;
    sections.forEach((section, i) => {
      if (section.getBoundingClientRect().top <= edge) index = i;
    });
    if (window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2) {
      index = links.length - 1;
    }
    if (index === active) return;
    links[active]?.removeAttribute("aria-current");
    links[index].setAttribute("aria-current", "location");
    active = index;
  }
  addEventListener("scroll", updateChapter, { passive: true });
  addEventListener("resize", updateChapter);
  addEventListener("pageshow", updateChapter);
  updateChapter();
})();
