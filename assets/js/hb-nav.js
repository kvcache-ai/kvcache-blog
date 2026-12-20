// This file replaces the theme's navbar script in the Hugo Blox bundle.
(() => {
  const header = document.querySelector(".page-header");
  if (!header) return;

  // Keep anchored headings clear of the sticky header.
  new ResizeObserver(() => {
    const height = header.offsetHeight + "px";
    document.documentElement.style.scrollPaddingTop = height;
    document.documentElement.style.setProperty("--navbar-height", height);
  }).observe(header);

  const menu = header.querySelector("#nav-menu");
  const toggle = header.querySelector("#nav-toggle");
  if (!menu || !toggle) return;

  const isOpen = () => toggle.getAttribute("aria-expanded") === "true";
  const closeMenu = () => toggle.setAttribute("aria-expanded", "false");

  toggle.addEventListener("click", () => {
    toggle.setAttribute("aria-expanded", String(!isOpen()));
  });

  function dismiss(event) {
    if (!isOpen() || toggle.contains(event.target)) return;
    if (!menu.contains(event.target) || (event.type === "click" && event.target.closest("a"))) {
      closeMenu();
    }
  }
  document.addEventListener("focusin", dismiss);
  document.addEventListener("click", dismiss);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && isOpen()) {
      closeMenu();
      toggle.focus();
    }
  });
  matchMedia("(min-width: 1024px)").addEventListener("change", closeMenu);
})();
