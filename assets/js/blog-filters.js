(() => {
  const list = document.querySelector(".blog-list");
  const filters = list.querySelector(".blog-filters");
  const projects = [...filters.querySelectorAll("[data-tag]")];
  const topic = filters.querySelector(".blog-topic");
  const count = filters.querySelector("[role=status]");
  const cards = [...list.querySelectorAll(".blog-item-full")];
  const labels = new Map([...list.querySelectorAll(".blog-card-tag")].map(
    link => [link.dataset.tag, link.textContent]
  ));

  function render() {
    const requested = new URL(location.href).searchParams.get("tag");
    const tag = labels.has(requested) ? requested : "";
    const project = projects.find(link => link.dataset.tag === tag);
    for (const link of projects) {
      if (link === project) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    }

    // A topic outside the project row gets its own removable filter.
    topic.hidden = !!project;
    if (!project) {
      topic.querySelector("span").textContent = labels.get(tag);
      topic.setAttribute("aria-label", "Clear filter: " + labels.get(tag));
    }

    let total = 0;
    for (const card of cards) {
      card.hidden = !!tag && !card.querySelector('[data-tag="' + CSS.escape(tag) + '"]');
      if (!card.hidden) total++;
    }
    count.textContent = total + (total === 1 ? " article" : " articles");
    return project || topic;
  }

  // Only intercept ordinary clicks. New tabs use the same filtered blog URL.
  list.addEventListener("click", event => {
    const link = event.target.closest("a[data-tag], .blog-topic");
    if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();

    const url = new URL(location.href);
    const tag = link.dataset.tag;
    if (tag) url.searchParams.set("tag", tag);
    else url.searchParams.delete("tag");
    if (url.href !== location.href) history.pushState(null, "", url);

    const active = render();
    active.focus({ preventScroll: true });
    if (link.classList.contains("blog-card-tag")) window.scrollTo({ top: 0, behavior: "instant" });
  });

  window.addEventListener("popstate", render);
  render();
})();
