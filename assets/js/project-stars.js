(() => {
  const maxAge = 12 * 60 * 60 * 1000;

  async function refreshStars(link) {
    const repo = link.dataset.repo;
    const key = "project-stars:" + repo;
    let cached;
    try {
      cached = JSON.parse(localStorage.getItem(key));
    } catch {
      // Storage may be disabled, or contain an old entry.
    }

    function show(count, updatedAt) {
      link.querySelector("[data-star-count]").textContent = count.toLocaleString("en-US");
      link.title = "GitHub stars as of " + new Date(updatedAt).toISOString().slice(0, 10);
    }

    if (Number.isSafeInteger(cached?.count) && cached.count >= 0 &&
        Number.isSafeInteger(cached.time) && cached.time > 0 && cached.time <= Date.now()) {
      show(cached.count, cached.time);
      if (Date.now() - cached.time < maxAge) return;
    }

    try {
      const response = await fetch("https://api.github.com/repos/" + repo, {
        credentials: "omit",
        referrerPolicy: "no-referrer",
        signal: AbortSignal.timeout(5000),
      });
      if (!response.ok) return;
      const { stargazers_count: count } = await response.json();
      if (!Number.isSafeInteger(count) || count < 0) return;
      const time = Date.now();
      show(count, time);
      localStorage.setItem(key, JSON.stringify({ count, time }));
    } catch {
      // The static count or last successful update stays visible offline.
    }
  }

  document.querySelectorAll(".project-stars[data-repo]").forEach(refreshStars);
})();
